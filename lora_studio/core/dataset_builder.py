"""Guided Dataset Builder blueprints, per-photo quality analyzer, crop aligner, coverage tracker, and builders."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageOps, ImageStat

from lora_studio.core.dataset import SUPPORTED_IMAGE_EXTENSIONS, write_caption
from lora_studio.core.presets import Modality, ModelFamily, QualityPreset
from lora_studio.core.text_dataset import TextExample
from lora_studio.core.voice_dataset import write_transcript


def default_datasets_dir() -> Path:
    """Stable, CWD-independent folder for datasets built with the Guided Builder."""
    return Path.home() / "LoRA_Studio_Datasets"


@dataclass(frozen=True)
class ChecklistItem:
    title: str
    target_hint: str
    why_it_matters: str


@dataclass(frozen=True)
class ShotCategorySpec:
    key: str
    label: str
    target_count: int
    why_it_matters: str
    concrete_shots: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CaptionExample:
    good_caption: str
    good_why: str
    weak_caption: str
    weak_why: str


@dataclass(frozen=True)
class GoalBlueprint:
    id: str
    modality: Modality
    title: str
    badge: str
    summary: str
    ideal_count_label: str
    min_recommended: int
    ideal_recommended: int
    recommended_model: ModelFamily
    recommended_preset: QualityPreset
    checklist: Tuple[ChecklistItem, ...]
    dos: Tuple[str, ...]
    donts: Tuple[str, ...]
    default_class_word: str = ""
    shot_categories: Tuple[ShotCategorySpec, ...] = ()
    golden_rules: Tuple[str, ...] = ()
    caption_example: Optional[CaptionExample] = None
    caption_tag_groups: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    starter_prompts: Tuple[str, ...] = ()


@dataclass
class PhotoDraft:
    """Editable per-photo state inside Stage 3's Interactive Per-Photo Coach."""

    source_path: Path
    width: int
    height: int
    needs_exif_rotate: bool = False
    is_duplicate: bool = False
    blur_score: float = 100.0
    is_blurry: bool = False
    brightness: float = 128.0
    is_dark: bool = False
    is_low_res: bool = False
    is_tiny: bool = False
    is_tall_portrait: bool = False
    include: bool = True
    shot_category: str = ""
    crop_align: str = "center"  # "top" | "center" | "bottom"
    selected_tags: List[str] = field(default_factory=list)
    caption: str = ""
    caption_edited: bool = False

    @property
    def filename(self) -> str:
        return self.source_path.name

    @property
    def warnings(self) -> List[str]:
        notes: List[str] = []
        if self.is_duplicate:
            notes.append("Exact duplicate file (auto-excluded)")
        if self.is_tiny:
            notes.append(f"Too small ({self.width}×{self.height}px < 256px — auto-excluded)")
        elif self.is_low_res:
            notes.append(f"Low resolution ({self.width}×{self.height}px < 768px) — may look soft at 1024px")
        if self.is_blurry:
            notes.append(f"Looks blurry/soft (sharpness {self.blur_score:.0f}) — prefer sharper shots")
        if self.is_dark:
            notes.append(f"Very dark/underexposed (brightness {self.brightness:.0f}/255)")
        if self.is_tall_portrait:
            notes.append("Tall vertical photo — check square crop box (Top-weighted keeps head framed)")
        return notes


@dataclass
class CoverageCategoryProgress:
    key: str
    label: str
    current: int
    target: int

    @property
    def remaining(self) -> int:
        return max(0, self.target - self.current)


@dataclass
class PhotoPrepReport:
    output_dir: Path
    copied_count: int = 0
    skipped_unreadable: int = 0
    skipped_duplicates: int = 0
    skipped_tiny: int = 0
    skipped_excluded: int = 0
    rotated_exif_count: int = 0
    cropped_count: int = 0
    resized_count: int = 0
    captions_written: int = 0


GOAL_BLUEPRINTS: Dict[str, GoalBlueprint] = {
    # =========================================================================
    # IMAGE GOALS
    # =========================================================================
    "image_person": GoalBlueprint(
        id="image_person",
        modality=Modality.IMAGE,
        title="Person / Face / Character",
        badge="18–25 photos",
        summary="Teach the AI a specific person or character so you can place them in brand-new scenes, outfits, and lighting.",
        ideal_count_label="18–25 sharp, varied photos (8 close-ups, 6 waist-up, 4 full-body, 2 side profiles)",
        min_recommended=15,
        ideal_recommended=20,
        recommended_model=ModelFamily.SDXL,
        recommended_preset=QualityPreset.BEGINNER,
        default_class_word="person",
        shot_categories=(
            ShotCategorySpec(
                key="close_up",
                label="Close-up",
                target_count=8,
                why_it_matters="Locks in facial structure, eye spacing, and expressions from every angle.",
                concrete_shots=(
                    "1. Front-facing, neutral expression, soft window light",
                    "2. Front-facing, natural smile, bright outdoor daylight",
                    "3. 3/4 left angle, neutral expression, warm indoor lighting",
                    "4. 3/4 left angle, smiling, shaded outdoor light",
                    "5. 3/4 right angle, neutral expression, plain wall background",
                    "6. 3/4 right angle, laughing / relaxed grin, warm ambient light",
                    "7. Slight angle, looking off-camera, golden hour / evening light",
                    "8. Close head-and-shoulders, serious or calm expression, cool overcast daylight",
                ),
            ),
            ShotCategorySpec(
                key="medium",
                label="Waist-up / Medium",
                target_count=6,
                why_it_matters="Separates your face from one outfit and teaches shoulder/upper-body posture.",
                concrete_shots=(
                    "1. Waist-up in casual t-shirt, sunny outdoor park or yard",
                    "2. Waist-up in jacket or hoodie, city street or brick wall",
                    "3. Waist-up in button-up or sweater, cozy indoor room",
                    "4. Waist-up seated at a table/café, soft side window light",
                    "5. Waist-up 3/4 body turn looking at camera, contrasting shirt",
                    "6. Waist-up candid relaxed pose outdoors, overcast daylight",
                ),
            ),
            ShotCategorySpec(
                key="full_body",
                label="Full-body",
                target_count=4,
                why_it_matters="Teaches body proportions so full-body generated scenes look natural.",
                concrete_shots=(
                    "1. Full-body standing naturally outdoors, relaxed posture",
                    "2. Full-body sitting on a bench or chair, casual outfit",
                    "3. Full-body walking / mid-stride candid shot along a path or sidewalk",
                    "4. Full-body standing at 3/4 angle indoors or on a porch, different outfit",
                ),
            ),
            ShotCategorySpec(
                key="side_profile",
                label="Side Profile",
                target_count=2,
                why_it_matters="Teaches nose bridge, jawline, and ear profile so side-angle prompts look accurate.",
                concrete_shots=(
                    "1. True left side profile, soft natural lighting, clean background",
                    "2. True right side profile, gentle warm light, neutral expression",
                ),
            ),
        ),
        checklist=(
            ChecklistItem(
                "Close-ups (8 specific shots)",
                "Front neutral/smiling, 3/4 left & right neutral/smiling, looking off-camera",
                "Teaches facial geometry accurately across angles and expressions.",
            ),
            ChecklistItem(
                "Waist-up / medium shots (6 shots)",
                "Different shirts, jackets, rooms, and outdoor settings",
                "Prevents a single outfit from baking permanently onto your character.",
            ),
            ChecklistItem(
                "Full-body shots (4 shots) + Side profiles (2 shots)",
                "Standing, sitting, walking, and true left/right profiles",
                "Balances proportions and side-angle likeness.",
            ),
        ),
        golden_rules=(
            "Vary EVERYTHING except your face: change clothes, rooms, backgrounds, lighting, and expressions across every shot so the AI isolates only your face.",
            "Golden Caption Rule — DO describe changing details (clothing, pose, angle, lighting, background). DO NOT over-describe permanent facial traits (eye color, nose shape, natural hair/beard) so those features bind directly to your trigger word.",
            "Camera & Authenticity: Avoid close wide-angle front selfies (they distort noses/jaws) — use a 2× portrait lens or rear camera at arm's length+. Never reuse one face with AI-swapped backgrounds, fake portrait blur, or heavy beauty filters.",
            "Hair & Facial Hair Consistency: Keep your hairstyle and facial hair consistent across photos — or explicitly caption any difference (e.g., 'short beard', 'hair in a ponytail') on every photo where it changes.",
        ),
        caption_example=CaptionExample(
            good_caption="ohwx_person person, waist-up shot, 3/4 left angle, smiling, wearing a dark green hoodie, standing outdoors in a sunny park, soft natural daylight",
            good_why="Captures changing details (framing, angle, expression, clothing, background, lighting) so only your permanent face binds to 'ohwx_person'.",
            weak_caption="ohwx_person, man with brown eyes, straight nose, short brown hair, photo",
            weak_why="Over-describes permanent facial traits (splits them away from the trigger word) and ignores clothing/background (bakes them into future generations).",
        ),
        dos=(
            "Use a rear camera or 2× portrait lens with crisp focus on the eyes.",
            "Change shirts/jackets and shoot across at least 4–5 different locations & lighting types.",
            "Use Top-weighted square cropping on vertical phone photos so foreheads and hair aren't sliced off.",
        ),
        donts=(
            "Avoid sunglasses, hats covering the forehead, heavy beauty filters, or hands blocking the face.",
            "Avoid AI-swapped backgrounds on repeated photos, synthetic bokeh noise, or group photos with other faces.",
            "Don't take all 20 photos in the same room and shirt — the AI will memorize the room and shirt.",
        ),
        caption_tag_groups={
            "Framing": ("close-up portrait", "head and shoulders", "waist-up shot", "full body shot"),
            "Angle": ("front view", "3/4 left angle", "3/4 right angle", "side profile", "looking off-camera"),
            "Expression": ("neutral expression", "natural smile", "laughing", "serious expression"),
            "Outfit": ("wearing a casual t-shirt", "wearing a hoodie", "wearing a jacket", "wearing a button-up shirt", "wearing a sweater"),
            "Lighting": ("soft window light", "bright outdoor daylight", "warm indoor lighting", "golden hour light", "overcast daylight"),
            "Background": ("plain neutral wall", "sunny park background", "city street background", "cozy indoor room", "café interior"),
        },
    ),
    "image_pet": GoalBlueprint(
        id="image_pet",
        modality=Modality.IMAGE,
        title="Pet / Animal",
        badge="14–20 photos",
        summary="Capture your dog, cat, or animal's markings, fur texture, and personality cleanly.",
        ideal_count_label="14–20 sharp eye-level photos across poses and backgrounds",
        min_recommended=10,
        ideal_recommended=16,
        recommended_model=ModelFamily.SDXL,
        recommended_preset=QualityPreset.BEGINNER,
        default_class_word="dog",
        shot_categories=(
            ShotCategorySpec(
                key="close_up",
                label="Close-up Face",
                target_count=6,
                why_it_matters="Locks in eyes, nose, ears, and distinct facial fur markings.",
                concrete_shots=(
                    "1. Eye-level front close-up, soft natural light",
                    "2. 3/4 left face view showing ear & cheek markings",
                    "3. 3/4 right face view showing opposite markings",
                    "4. Happy / alert expression outdoors",
                    "5. Calm relaxed portrait indoors near window",
                    "6. Close-up head tilt looking directly at camera",
                ),
            ),
            ShotCategorySpec(
                key="medium",
                label="Sitting / Lying",
                target_count=5,
                why_it_matters="Teaches chest, paws, and relaxed body posture.",
                concrete_shots=(
                    "1. Sitting on grass, sunny outdoor light",
                    "2. Sitting indoors on hardwood or rug",
                    "3. Lying down relaxed, front-3/4 view",
                    "4. Lying on side showing coat pattern",
                    "5. Sitting on a porch or sidewalk",
                ),
            ),
            ShotCategorySpec(
                key="full_body",
                label="Full-body / Action",
                target_count=5,
                why_it_matters="Shows full proportions and helps generalize into playful scenes.",
                concrete_shots=(
                    "1. Full-body standing side view (left side markings)",
                    "2. Full-body standing side view (right side markings)",
                    "3. Walking or trotting outdoors (sharp, no motion blur)",
                    "4. Full-body on a trail, park, or beach",
                    "5. Full-body indoor shot with clean background",
                ),
            ),
        ),
        checklist=(
            ChecklistItem("Face & eyes close-ups (6 shots)", "Eye-level front, 3/4 left/right, alert & relaxed", "Locks in coat pattern, ear shape, and facial likeness."),
            ChecklistItem("Sitting & lying poses (5 shots)", "Indoor & outdoor varied surfaces", "Teaches body build without gluing one couch."),
            ChecklistItem("Full-body & action (5 shots)", "Both left and right sides showing fur markings", "Ensures accurate body proportions."),
        ),
        golden_rules=(
            "Shoot at your pet's eye level instead of standing above looking straight down.",
            "Caption the collar, harness, leash, toy, or couch explicitly so they don't get glued to your pet.",
            "Do NOT over-describe your pet's natural fur colors/spots — let your trigger word carry their exact markings.",
        ),
        caption_example=CaptionExample(
            good_caption="ohwx_baxter dog, eye-level close-up, wearing a red collar, sitting on green grass, bright afternoon sunlight",
            good_why="Separates the red collar, grass, and lighting so 'ohwx_baxter' learns your pet's exact face and coat.",
            weak_caption="ohwx_baxter, golden fur dog with floppy ears",
            weak_why="Omits the collar and background while unnecessarily describing permanent coat traits.",
        ),
        dos=(
            "Include clear photos of both left and right sides if coat markings are asymmetrical.",
            "Keep shutter speed fast enough that fur and eyes are tack-sharp.",
        ),
        donts=(
            "Avoid motion-blurred action snaps or dim grainy indoor rooms.",
            "Avoid photos where the pet is tiny in the far distance.",
        ),
        caption_tag_groups={
            "Framing": ("close-up portrait", "eye-level shot", "full body photo", "side view"),
            "Pose": ("sitting", "lying down", "standing", "looking at camera", "playing"),
            "Accessories": ("wearing a collar", "no collar", "wearing a harness", "holding a toy"),
            "Lighting": ("bright outdoor sunlight", "soft window light", "golden hour light", "overcast daylight"),
            "Background": ("on green grass", "on hardwood floor", "in a sunny park", "on a cozy sofa", "sidewalk background"),
        },
    ),
    "image_object": GoalBlueprint(
        id="image_object",
        modality=Modality.IMAGE,
        title="Product / Object / Prop",
        badge="12–18 photos",
        summary="Train a specific product, sneaker, mug, vehicle, or prop to render in any marketing or creative scene.",
        ideal_count_label="12–18 crisp multi-angle shots + detail close-ups",
        min_recommended=10,
        ideal_recommended=15,
        recommended_model=ModelFamily.SDXL,
        recommended_preset=QualityPreset.BALANCED,
        default_class_word="product",
        shot_categories=(
            ShotCategorySpec(
                key="close_up",
                label="Hero / Front & 3/4",
                target_count=6,
                why_it_matters="Teaches the primary silhouette and proportions cleanly.",
                concrete_shots=(
                    "1. Straight-on front hero shot, clean studio lighting",
                    "2. 45° left three-quarter view, neutral backdrop",
                    "3. 45° right three-quarter view, neutral backdrop",
                    "4. Slightly elevated front 3/4 view",
                    "5. Eye-level front view on wood or stone surface",
                    "6. Front view in natural window light",
                ),
            ),
            ShotCategorySpec(
                key="side_profile",
                label="Side / Back / Top",
                target_count=5,
                why_it_matters="Lets the AI render your object accurately from non-front angles.",
                concrete_shots=(
                    "1. True left side profile",
                    "2. True right side profile",
                    "3. Rear / back view",
                    "4. Top-down overhead view",
                    "5. Low-angle hero view",
                ),
            ),
            ShotCategorySpec(
                key="medium",
                label="Texture & Lifestyle",
                target_count=4,
                why_it_matters="Preserves surface material, logo details, and real-world scale.",
                concrete_shots=(
                    "1. Macro close-up of material / texture / finish",
                    "2. Close-up of logo, button, or signature detail",
                    "3. Lifestyle shot in real environment (table/desk/shelf)",
                    "4. Scale reference shot (e.g. held in hand or beside everyday prop)",
                ),
            ),
        ),
        checklist=(
            ChecklistItem("Hero front & 3/4 angles (6 shots)", "Front, 45° left/right, eye-level & elevated", "Establishes clean 3D shape."),
            ChecklistItem("Side, back & top views (5 shots)", "Complete 360° coverage", "Prevents hallucinated sides/backs."),
            ChecklistItem("Material close-ups & lifestyle (4 shots)", "Texture macro + varied tabletops", "Captures finish and real-world scale."),
        ),
        golden_rules=(
            "Keep Random Horizontal Flip OFF if your product has logos, text, or asymmetrical buttons.",
            "Always caption the surface, background, and lighting ('on an oak wooden desk, soft window light') so the product lifts cleanly into new scenes.",
            "Avoid harsh specular glare that washes out logos or textures.",
        ),
        caption_example=CaptionExample(
            good_caption="ohwx_mug ceramic mug, 3/4 right angle, sitting on a dark marble countertop, soft morning window light",
            good_why="Describes camera angle, tabletop, and lighting so only the mug's shape and finish bind to 'ohwx_mug'.",
            weak_caption="ohwx_mug, nice mug",
            weak_why="Gives the model zero clues about angle or tabletop, causing the countertop to bleed into new prompts.",
        ),
        dos=(
            "Use even, diffused lighting that shows true colors and material texture.",
            "Vary the tabletop/surface across at least 3–4 backgrounds.",
        ),
        donts=(
            "Avoid cluttered backgrounds with competing brand logos.",
            "Avoid blown-out reflections or cut-off edges.",
        ),
        caption_tag_groups={
            "Angle": ("front view", "3/4 left angle", "3/4 right angle", "side profile", "back view", "top-down view", "macro detail"),
            "Surface": ("on white studio sweep", "on wooden table", "on stone countertop", "held in hand", "on outdoor bench"),
            "Lighting": ("clean studio lighting", "soft window light", "dramatic rim light", "natural daylight"),
        },
    ),
    "image_style": GoalBlueprint(
        id="image_style",
        modality=Modality.IMAGE,
        title="Art Style / Aesthetic",
        badge="20–40 images",
        summary="Capture an illustration style, painting technique, color palette, or visual aesthetic.",
        ideal_count_label="20–40 diverse artworks in one cohesive style",
        min_recommended=18,
        ideal_recommended=30,
        recommended_model=ModelFamily.SDXL,
        recommended_preset=QualityPreset.BALANCED,
        default_class_word="style",
        shot_categories=(
            ShotCategorySpec(
                key="close_up",
                label="Characters / Portraits",
                target_count=8,
                why_it_matters="Teaches how the style renders faces, eyes, hair, and shading.",
                concrete_shots=(
                    "1–8. Portraits and characters in different poses, outfits, and moods (not the same character repeated!)",
                ),
            ),
            ShotCategorySpec(
                key="medium",
                label="Environments / Landscapes",
                target_count=8,
                why_it_matters="Teaches skies, foliage, architecture, and depth in your style.",
                concrete_shots=(
                    "1–8. Diverse scenes: forests, streets, interiors, coastlines, night & daytime skies.",
                ),
            ),
            ShotCategorySpec(
                key="full_body",
                label="Objects / Creatures / Misc",
                target_count=6,
                why_it_matters="Prevents the style from only working on portraits or landscapes.",
                concrete_shots=(
                    "1–6. Animals, vehicles, still lifes, food, or props rendered in the exact same style.",
                ),
            ),
        ),
        checklist=(
            ChecklistItem("Diverse subjects (20+ artworks)", "Portraits, landscapes, interiors, animals, objects", "CRITICAL: subject diversity teaches the *style* rather than memorizing one scene."),
            ChecklistItem("Cohesive visual DNA", "Consistent brushwork, line weight, shading, and palette", "Mixing unrelated styles produces muddy results."),
            ChecklistItem("Watermark-free high-res crops", "Crop out signatures, borders, and UI frames", "Prevents hallucinated fake signatures."),
        ),
        golden_rules=(
            "Caption *what* is drawn in rich detail ('a red lighthouse on a rocky cliff at sunset') + your style trigger word.",
            "Do NOT describe the style traits ('thick oil brushstrokes, pastel palette') in every caption — leave the style implicit so it binds straight to your trigger word!",
            "Include at least 3 distinct subject categories (people, places, objects) so the style transfers to anything you prompt.",
        ),
        caption_example=CaptionExample(
            good_caption="ohwx_style, a cozy wooden bookstore on a rainy cobblestone street at dusk, warm glowing windows, wide shot",
            good_why="Describes every concrete visual subject while letting the brushwork and color grading bind to 'ohwx_style'.",
            weak_caption="ohwx_style, painterly watercolor illustration with soft edges and teal shadows",
            weak_why="Describes the style instead of the scene — weakens the trigger word and fails to separate content from technique.",
        ),
        dos=(
            "Keep visual style consistent across all 20–40 pieces.",
            "Crop out white borders and corner signatures before training.",
        ),
        donts=(
            "Don't repeat the same character or composition over and over.",
            "Avoid low-res compressed screenshots with JPEG blocking.",
        ),
        caption_tag_groups={
            "Subject": ("character portrait", "landscape scene", "cozy interior", "city street", "animal", "still life"),
            "Mood": ("serene atmosphere", "dramatic lighting", "whimsical mood", "warm sunset", "rainy night"),
            "Composition": ("wide shot", "close-up composition", "centered subject", "cinematic framing"),
        },
    ),
    # =========================================================================
    # TEXT / LLM GOALS
    # =========================================================================
    "text_style": GoalBlueprint(
        id="text_style",
        modality=Modality.TEXT,
        title="Writing Voice & Tone",
        badge="50–150 examples",
        summary="Teach an LLM to write emails, stories, scripts, or explanations in your distinct voice.",
        ideal_count_label="50–150 Prompt → Ideal Response examples",
        min_recommended=25,
        ideal_recommended=80,
        recommended_model=ModelFamily.QWEN25_3B,
        recommended_preset=QualityPreset.BEGINNER,
        checklist=(
            ChecklistItem("Short & punchy replies (15–30 examples)", "1–3 sentence answers demonstrating your cadence", "Teaches concise phrasing without robotic filler."),
            ChecklistItem("Medium explanations & drafts (20–50 examples)", "Emails, blog intros, summaries, advice in your voice", "Builds natural paragraph flow and vocabulary."),
            ChecklistItem("Varied topics & user phrasings", "Different question styles — casual, formal, brief, detailed", "Prevents the LLM from only working on one narrow phrasing."),
        ),
        golden_rules=(
            "Write every answer in the exact voice you want the model to produce — remove robotic AI filler like 'Certainly! Here is...'.",
            "Keep your System Prompt consistent between training and chat inference.",
        ),
        dos=("Write responses the exact way you want the AI to reply.", "Keep your System Prompt consistent."),
        donts=("Don't mix contradictory tones in one dataset.", "Never save unanswered placeholder flashcards."),
        starter_prompts=(
            "Introduce yourself and explain what you help with in two sentences.",
            "Rewrite this stiff sentence to sound natural and friendly: 'Please be advised that your request is under review.'",
            "Give three practical tips for a complete beginner starting out in this topic.",
            "Summarize a complex idea in plain English without jargon.",
            "Write a short, encouraging follow-up message after a productive meeting.",
            "Explain the most common mistake beginners make and how to avoid it.",
            "Draft a clear step-by-step checklist for getting started quickly.",
            "Answer a skeptical question calmly with a concrete real-world example.",
        ),
    ),
    "text_qa": GoalBlueprint(
        id="text_qa",
        modality=Modality.TEXT,
        title="Domain Expert / Knowledge Q&A",
        badge="50–300 examples",
        summary="Specialize a language model on your hobby, business workflows, or technical domain.",
        ideal_count_label="50–300 accurate Q&A examples",
        min_recommended=30,
        ideal_recommended=120,
        recommended_model=ModelFamily.QWEN25_7B,
        recommended_preset=QualityPreset.BEGINNER,
        checklist=(
            ChecklistItem("Core concepts & definitions (15–40 examples)", "Clear answers to foundational domain questions", "Establishes accurate terminology and reasoning."),
            ChecklistItem("Step-by-step how-to guides (15–40 examples)", "Actionable procedures and best practices", "Teaches structured, practical answers."),
            ChecklistItem("Troubleshooting & edge cases (15–40 examples)", "'What if X goes wrong?' and honest 'I don't know' boundaries", "Reduces hallucinations when the model faces tricky questions."),
        ),
        golden_rules=(
            "Verify every factual claim — LoRA models trust your training examples completely.",
            "Include examples where the right answer asks a clarifying question or admits uncertainty.",
        ),
        dos=("Double-check every factual answer.", "Include edge cases and clarifying questions."),
        donts=("Don't use LoRA alone to memorize giant raw lookup tables (use RAG for live data).", "Avoid 4,000-token wall-of-text answers on 1024-token settings."),
        starter_prompts=(
            "What are the three most important fundamentals to understand about this subject?",
            "Walk me through the recommended workflow from start to finish.",
            "A user runs into the most common error — how should they diagnose and fix it?",
            "Compare the two main approaches and explain when to choose each one.",
            "What safety checks or prerequisites should be verified before starting?",
            "What information do you need from the user before giving a recommendation?",
            "Explain the key terminology a newcomer will encounter on day one.",
            "How do you verify that the final result is working properly?",
        ),
    ),
    "text_structured": GoalBlueprint(
        id="text_structured",
        modality=Modality.TEXT,
        title="Structured Format / Assistant",
        badge="40–150 examples",
        summary="Train an LLM to reliably transform messy notes into clean JSON, tables, tickets, or checklists.",
        ideal_count_label="40–150 exact input → formatted output pairs",
        min_recommended=25,
        ideal_recommended=75,
        recommended_model=ModelFamily.QWEN25_3B,
        recommended_preset=QualityPreset.BALANCED,
        checklist=(
            ChecklistItem("100% consistent output schema", "Exact same keys, field order, or Markdown headings every time", "Consistency is what makes structured LoRAs laser-accurate."),
            ChecklistItem("Messy & real-world inputs", "Typos, missing fields, rambling notes, bullet fragments", "Teaches the model to handle real human inputs cleanly."),
            ChecklistItem("Missing-data handling examples", "Show how to output null / 'Unknown' when info isn't present", "Prevents the model from inventing fake values."),
        ),
        golden_rules=(
            "Keep output formatting 100% identical across every row — no extra chat preamble if you want raw JSON.",
        ),
        dos=("Validate every JSON output before saving.", "Include messy inputs and missing optional fields."),
        donts=("Don't mix conversational chatter ('Sure! Here is your JSON:') if you want strict JSON.",),
        starter_prompts=(
            "Extract the task title, owner, and due date from: 'Remind Alex to ship the prototype by Friday afternoon.'",
            "Convert these rough notes into a clean 3-item action checklist: 'fix login bug, update readme, test on windows'",
            "Return JSON with keys {summary, priority, missing_info} for: 'Customer says checkout froze on step 2.'",
            "Classify this message as bug, feature, or question and explain in 1 line: 'Can I export to CSV?'",
            "Format this messy meeting note into Decisions and Next Steps sections.",
            "Handle missing info gracefully when no deadline or assignee is mentioned.",
        ),
    ),
    # =========================================================================
    # VOICE / AUDIO GOALS
    # =========================================================================
    "voice_asr": GoalBlueprint(
        id="voice_asr",
        modality=Modality.VOICE,
        title="Voice & Accent Recognition (Whisper)",
        badge="30–80 clips",
        summary="Adapt Whisper to transcribe your specific voice, accent, microphone, or specialized jargon accurately.",
        ideal_count_label="30–80 short clips (3–12s each, max 30s)",
        min_recommended=20,
        ideal_recommended=40,
        recommended_model=ModelFamily.WHISPER_SMALL,
        recommended_preset=QualityPreset.BEGINNER,
        checklist=(
            ChecklistItem("Short 3–12 second sentences", "One complete sentence or phrase per .wav clip (never >30s)", "Whisper trains cleanest on complete sentence-level clips."),
            ChecklistItem("Domain jargon & proper nouns included", "Read sentences containing names, acronyms, or technical terms", "Directly fixes the words Whisper normally mishears."),
            ChecklistItem("Exact verbatim transcripts", "Match every spoken word, capitalization, and punctuation", "Even small transcript typos teach Whisper wrong spellings."),
        ),
        golden_rules=(
            "Keep every clip under 30 seconds (3–12s is ideal) — Whisper ignores audio past 30s and overlong clips are skipped.",
            "Record on the exact microphone you actually dictate with, and match every spoken word verbatim.",
        ),
        dos=("Use your real everyday mic and speaking pace.", "Weave custom names/jargon into the script generator."),
        donts=("Never leave long 60-second unsplit recordings.", "Don't write words in the transcript that weren't spoken."),
    ),
    "voice_tts": GoalBlueprint(
        id="voice_tts",
        modality=Modality.VOICE,
        title="Custom Speaking Voice (SpeechT5 TTS)",
        badge="50–80 clips",
        summary="Build a clean studio dataset to fine-tune a reusable neural speaking voice.",
        ideal_count_label="50–80 studio clips (4–10s each, ~10–20 min total)",
        min_recommended=30,
        ideal_recommended=60,
        recommended_model=ModelFamily.SPEECHT5_TTS,
        recommended_preset=QualityPreset.BALANCED,
        checklist=(
            ChecklistItem("Quiet, echo-free recording room", "Turn off fans/AC, record near soft furnishings, zero music", "TTS models learn room echo and hiss just as eagerly as your voice."),
            ChecklistItem("Consistent mic distance & volume", "Keep 6–8 inches from mic across all clips", "Prevents sudden volume or tone jumps."),
            ChecklistItem("Phonetically diverse script (50–80 lines)", "Statements, questions, numbers, and natural pauses", "Covers all English sounds so the voice generalizes cleanly."),
        ),
        golden_rules=(
            "Audio cleanliness beats everything: eliminate fans, echo, music, and mouth clicks before recording.",
            "Install 'speechbrain' via Learn & Setup so SpeechT5 extracts your real speaker x-vector embedding.",
        ),
        dos=("Trim long silences (>0.5s) at the start and end of each clip.", "Save as 16 kHz mono 16-bit WAV whenever possible."),
        donts=("Never include background TV, music, coughs, or clipping.", "Never mix two different speakers in the same folder."),
    ),
}


# 80 phonetically rich, natural English recording sentences for Voice LoRAs
VOICE_SCRIPT_BANK: Tuple[str, ...] = (
    "The quick brown fox jumps calmly over the sleeping garden hound.",
    "Bright morning sunlight streamed through the tall kitchen windows.",
    "Could you double-check the schedule before Friday afternoon?",
    "Clear recordings without background noise make voice models sound remarkably natural.",
    "Twenty-four crisp apples sat neatly inside the wooden crate.",
    "She paused near the harbor, listening to distant waves and seabirds.",
    "Please remember to verify every number, name, and punctuation mark.",
    "A warm cup of coffee always helps start a productive Monday morning.",
    "When technology feels simple and approachable, anyone can build something creative.",
    "Rain tapped gently against the glass roof while thunder rolled far away.",
    "How many minutes does it usually take to drive across town at noon?",
    "Freshly baked sourdough bread filled the entire bakery with a rich aroma.",
    "Keep a steady pace and speak naturally, just as you would to a friend.",
    "Seven colorful kites soared high above the windy coastal meadow.",
    "Good lighting, clean audio, and thoughtful preparation always pay off.",
    "The telescope revealed faint silver rings circling the distant planet.",
    "Would you prefer a short summary first, or the full technical walkthrough?",
    "Quiet autumn leaves drifted slowly across the winding stone path.",
    "Every small improvement adds up when you test your work carefully.",
    "Golden sparks rose into the chilly evening sky above the campfire.",
    "Zero, one, two, three, four, five, six, seven, eight, and nine.",
    "January, April, July, October, and December each bring their own rhythm.",
    "Check the microphone level once before recording the next batch of lines.",
    "That unexpected solution saved the team nearly three hours of troubleshooting.",
    "Thank you for listening closely and speaking each phrase clearly.",
    "Soft jazz drifted from the corner café while cyclists rolled past.",
    "Can we compare the earlier version against the updated model today?",
    "Sharp details and balanced contrast make photographs stand out immediately.",
    "A curious orange cat watched the raindrops race down the windowpane.",
    "With a clean dataset ready to go, training becomes smooth and predictable.",
    "Early fog lifted over the quiet valley as hikers laced up their boots.",
    "Two silver trains glided smoothly past the crowded downtown platform.",
    "Always back up your project folder before testing an experimental change.",
    "Did you hear the owl hooting softly from the oak tree last night?",
    "Crisp mountain air made the steep climb feel surprisingly refreshing.",
    "Twelve handwritten postcards arrived safely from friends across Europe.",
    "Careful listening reveals subtle rhythms in everyday conversation.",
    "The brass compass needle swung steadily north against the glass dial.",
    "Should we schedule a quick check-in tomorrow morning at nine thirty?",
    "Warm cinnamon rolls cooled beside a pitcher of fresh orange juice.",
    "Small consistent habits beat sporadic bursts of frantic effort every time.",
    "Purple wildflowers swayed gently along the edge of the narrow dirt trail.",
    "He folded the blueprint carefully and placed it back inside the tube.",
    "How far is the nearest lighthouse from the sandy southern cove?",
    "Velvet curtains framed the stage just before the orchestra tuned up.",
    "Clear punctuation helps listeners follow complex ideas without stumbling.",
    "Three playful otters tumbled happily into the clear blue river.",
    "Please verify your spelling whenever you enter an unfamiliar technical term.",
    "Sunlight glittered across the ripples while sailboats drifted toward shore.",
    "A sturdy oak workbench makes woodworking both safer and more enjoyable.",
    "Could you repeat that final figure one more time, just a bit slower?",
    "Cool evening breezes carried the scent of pine needles through the cabin.",
    "Every photograph tells a slightly different story depending on the light.",
    "Forty-eight colorful marbles clinked together inside the heavy glass jar.",
    "Simple tools that explain themselves clearly save hours of frustration.",
    "The old stone bridge survived three centuries of winter floods.",
    "Where did you put the spare batteries for the wireless microphone?",
    "Fresh lemon zest brightened the pasta sauce with a clean citrus aroma.",
    "Patience and steady practice turn tricky techniques into second nature.",
    "Amber streetlights flickered on one by one along the wet boulevard.",
    "Would a shorter example make this concept easier for newcomers to grasp?",
    "Bright emerald moss covered the fallen log beside the rushing waterfall.",
    "Remember to pause naturally at commas so your cadence stays relaxed.",
    "Sixteen glossy photographs lay arranged neatly across the studio desk.",
    "Unexpected detours often lead to the most memorable discoveries of a trip.",
    "A gentle breeze rattled the wooden shutters on the second floor.",
    "Can we export the finished weights and test them right away?",
    "Dark roast espresso paired wonderfully with a crisp almond biscotti.",
    "Clean acoustic spaces keep echoes from coloring your natural voice.",
    "The silver wristwatch kept accurate time for more than forty years.",
    "What surprised you most when you tried training your very first model?",
    "Soft snowflakes settled quietly on the cedar fence posts at dusk.",
    "Honest feedback early in a project prevents expensive mistakes later on.",
    "Five red kayaks rested upside down along the sunny wooden dock.",
    "Keep your shoulders relaxed and breathe comfortably between sentences.",
    "A distant freight train echoed softly across the wide prairie midnight.",
    "Which color palette feels more inviting for the main dashboard view?",
    "Ripe peaches and sweet cherries filled the woven wicker basket.",
    "Thoughtful design removes guesswork so creators can focus on their craft.",
    "Press record whenever you feel ready, and enjoy hearing your custom model come to life.",
)


def get_blueprints_for_modality(modality: Modality) -> List[GoalBlueprint]:
    return [bp for bp in GOAL_BLUEPRINTS.values() if bp.modality == modality]


def get_blueprint(blueprint_id: str) -> GoalBlueprint:
    return GOAL_BLUEPRINTS[blueprint_id]


def suggest_trigger_word(subject_name: str, fallback_class: str = "subject") -> str:
    """Turn a plain human name like 'Baxter' or 'Watercolor' into a safe rare trigger token."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", subject_name.strip().lower()).strip("_")
    if not cleaned:
        cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", fallback_class.strip().lower()).strip("_") or "subject"
    if cleaned.startswith(("ohwx_", "sks_", "zwx_")):
        return cleaned
    return f"ohwx_{cleaned}"


def compose_guided_caption(
    trigger_word: str,
    class_word: str = "",
    tags: List[str] | None = None,
    custom_note: str = "",
) -> str:
    """Assemble a clean, well-structured image caption from plain-English beginner selections."""
    parts: List[str] = []
    tw = trigger_word.strip()
    cw = class_word.strip()
    if tw and cw and cw.lower() not in tw.lower():
        parts.append(f"{tw} {cw}")
    elif tw:
        parts.append(tw)
    elif cw:
        parts.append(cw)

    for tag in tags or []:
        t = tag.strip()
        if t and t.lower() not in {p.lower() for p in parts}:
            parts.append(t)

    if custom_note.strip():
        parts.append(custom_note.strip())

    return ", ".join(parts) if parts else "photo"


def compute_square_crop_box(width: int, height: int, align: str = "center") -> Tuple[int, int, int, int]:
    """Compute (left, top, right, bottom) square crop box with top/center/bottom alignment."""
    side = min(width, height)
    if height > width:
        # Vertical portrait: align controls vertical position (top protects head/forehead!)
        if align == "top":
            top = 0
        elif align == "bottom":
            top = height - side
        else:
            top = (height - side) // 2
        return (0, top, side, top + side)
    if width > height:
        # Horizontal landscape: align controls horizontal position (left/center/right)
        if align == "top":
            left = 0
        elif align == "bottom":
            left = width - side
        else:
            left = (width - side) // 2
        return (left, 0, left + side, side)
    return (0, 0, width, height)


def crop_image_aligned(im: Image.Image, align: str = "center") -> Image.Image:
    """Return a square-cropped copy of `im` using top/center/bottom alignment."""
    w, h = im.size
    box = compute_square_crop_box(w, h, align=align)
    if box == (0, 0, w, h):
        return im
    return im.crop(box)


def _compute_sharpness_and_brightness(im: Image.Image) -> Tuple[float, float]:
    """Fast edge-energy sharpness score + mean luma brightness on a 256px grayscale thumbnail."""
    thumb = im.convert("L")
    thumb.thumbnail((256, 256), Image.Resampling.BILINEAR)
    brightness = float(ImageStat.Stat(thumb).mean[0])

    # Lightweight 4-neighbor discrete Laplacian variance without numpy/opencv dependency
    w, h = thumb.size
    if w < 3 or h < 3:
        return 0.0, brightness
    px = list(thumb.get_flattened_data() if hasattr(thumb, "get_flattened_data") else thumb.getdata())
    acc = 0.0
    acc_sq = 0.0
    count = 0
    for y in range(1, h - 1, 2):
        row = y * w
        prev_row = (y - 1) * w
        next_row = (y + 1) * w
        for x in range(1, w - 1, 2):
            lap = (
                4 * px[row + x]
                - px[row + x - 1]
                - px[row + x + 1]
                - px[prev_row + x]
                - px[next_row + x]
            )
            acc += lap
            acc_sq += lap * lap
            count += 1
    if count == 0:
        return 0.0, brightness
    mean = acc / count
    var = max(0.0, (acc_sq / count) - (mean * mean))
    return round(var, 1), round(brightness, 1)


def analyze_photo_drafts(
    source_paths: List[Path],
    *,
    trigger_word: str = "",
    class_word: str = "",
    prefer_top_crop_for_portraits: bool = True,
    low_res_threshold: int = 768,
    min_short_edge: int = 256,
    blur_threshold: float = 35.0,
    dark_threshold: float = 45.0,
) -> List[PhotoDraft]:
    """Inspect raw photos into per-photo drafts with blur, dark, low-res, duplicate, and portrait checks."""
    candidates: List[Path] = []
    for p in source_paths:
        if p.is_dir():
            candidates.extend(
                sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS)
            )
        elif p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
            candidates.append(p)

    seen_hashes: set[str] = set()
    base_caption = compose_guided_caption(trigger_word, class_word=class_word)
    drafts: List[PhotoDraft] = []

    for src in candidates:
        try:
            raw_bytes = src.read_bytes()
            digest = hashlib.sha256(raw_bytes).hexdigest()
            is_dup = digest in seen_hashes
            seen_hashes.add(digest)

            with Image.open(src) as im:
                orientation = im.getexif().get(0x0112, 1)
                needs_rot = orientation != 1
                w, h = im.size
                if orientation in (5, 6, 7, 8):
                    w, h = h, w
                sharpness, brightness = _compute_sharpness_and_brightness(im)

            is_tiny = min(w, h) < min_short_edge
            is_low_res = min(w, h) < low_res_threshold
            is_tall = (h / float(max(1, w))) > 1.2
            is_blurry = sharpness < blur_threshold
            is_dark = brightness < dark_threshold

            default_align = "top" if (prefer_top_crop_for_portraits and is_tall) else "center"
            drafts.append(
                PhotoDraft(
                    source_path=src,
                    width=w,
                    height=h,
                    needs_exif_rotate=needs_rot,
                    is_duplicate=is_dup,
                    blur_score=sharpness,
                    is_blurry=is_blurry,
                    brightness=brightness,
                    is_dark=is_dark,
                    is_low_res=is_low_res,
                    is_tiny=is_tiny,
                    is_tall_portrait=is_tall,
                    include=(not is_dup and not is_tiny),
                    shot_category="",
                    crop_align=default_align,
                    selected_tags=[],
                    caption=base_caption,
                    caption_edited=False,
                )
            )
        except Exception:
            continue

    return drafts


def apply_base_caption_to_unedited(drafts: List[PhotoDraft], trigger_word: str, class_word: str = "") -> int:
    """Update only unedited photos with the base trigger + class word fallback. Returns count updated."""
    base_cap = compose_guided_caption(trigger_word, class_word=class_word)
    updated = 0
    for d in drafts:
        if not d.caption_edited:
            d.caption = base_cap
            updated += 1
    return updated


def compute_coverage_progress(
    blueprint: GoalBlueprint,
    drafts: List[PhotoDraft],
) -> List[CoverageCategoryProgress]:
    """Compute live per-category coverage progress for included photos."""
    included = [d for d in drafts if d.include]
    counts: Dict[str, int] = {}
    for d in included:
        if d.shot_category:
            counts[d.shot_category] = counts.get(d.shot_category, 0) + 1

    return [
        CoverageCategoryProgress(
            key=cat.key,
            label=cat.label,
            current=counts.get(cat.key, 0),
            target=cat.target_count,
        )
        for cat in blueprint.shot_categories
    ]


def prepare_image_dataset_from_drafts(
    drafts: List[PhotoDraft],
    output_dir: Path,
    *,
    trigger_word: str,
    class_word: str = "",
    apply_square_crop: bool = True,
    max_long_edge: int = 1536,
) -> PhotoPrepReport:
    """Export included PhotoDrafts with EXIF fix, per-photo crop alignment, resize, and unique captions."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report = PhotoPrepReport(output_dir=output_dir)
    fallback_caption = compose_guided_caption(trigger_word, class_word=class_word)
    safe_slug = re.sub(r"[^a-zA-Z0-9]+", "_", trigger_word.strip().lower()).strip("_") or "img"
    index = 1

    for draft in drafts:
        if not draft.include:
            if draft.is_duplicate:
                report.skipped_duplicates += 1
            elif draft.is_tiny:
                report.skipped_tiny += 1
            else:
                report.skipped_excluded += 1
            continue

        try:
            with Image.open(draft.source_path) as im:
                orig_orientation = im.getexif().get(0x0112, 1)
                fixed = ImageOps.exif_transpose(im).convert("RGB")
                if orig_orientation != 1:
                    report.rotated_exif_count += 1

                if apply_square_crop and fixed.size[0] != fixed.size[1]:
                    fixed = crop_image_aligned(fixed, align=draft.crop_align)
                    report.cropped_count += 1

                w, h = fixed.size
                if max_long_edge > 0 and max(w, h) > max_long_edge:
                    scale = max_long_edge / float(max(w, h))
                    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
                    fixed = fixed.resize(new_size, Image.Resampling.LANCZOS)
                    report.resized_count += 1

                dest_img = output_dir / f"{safe_slug}_{index:03d}.png"
                while dest_img.exists():
                    index += 1
                    dest_img = output_dir / f"{safe_slug}_{index:03d}.png"

                fixed.save(dest_img, format="PNG")
                final_caption = draft.caption.strip() or fallback_caption
                write_caption(dest_img, final_caption)
                report.copied_count += 1
                report.captions_written += 1
                index += 1
        except Exception:
            report.skipped_unreadable += 1

    return report


def prepare_image_dataset(
    source_paths: List[Path],
    output_dir: Path,
    *,
    trigger_word: str,
    class_word: str = "",
    default_tags: List[str] | None = None,
    max_long_edge: int = 1536,
    min_short_edge: int = 256,
    skip_duplicates: bool = True,
    apply_square_crop: bool = False,
) -> PhotoPrepReport:
    """Batch-prepare raw photos safely (backwards-compatible wrapper around draft pipeline)."""
    drafts = analyze_photo_drafts(
        source_paths,
        trigger_word=trigger_word,
        class_word=class_word,
        min_short_edge=min_short_edge,
    )
    if not skip_duplicates:
        for d in drafts:
            if d.is_duplicate and not d.is_tiny:
                d.include = True
    if default_tags:
        cap = compose_guided_caption(trigger_word, class_word=class_word, tags=default_tags)
        for d in drafts:
            d.caption = cap
    return prepare_image_dataset_from_drafts(
        drafts,
        output_dir,
        trigger_word=trigger_word,
        class_word=class_word,
        apply_square_crop=apply_square_crop,
        max_long_edge=max_long_edge,
    )


def build_text_scaffold(
    blueprint_id: str,
    persona_or_tone: str,
    topic_domain: str,
    extra_examples: List[TextExample] | None = None,
) -> List[TextExample]:
    """Generate starter Prompt -> Response examples customized to the user's goal & topic."""
    bp = get_blueprint(blueprint_id)
    tone = persona_or_tone.strip() or "clear, helpful, and natural"
    topic = topic_domain.strip() or "your subject"
    system_prompt = f"You are an expert on {topic}. Respond in a {tone} style."

    examples: List[TextExample] = []
    if extra_examples:
        for ex in extra_examples:
            if ex.prompt.strip() or ex.response.strip():
                examples.append(
                    TextExample(
                        system=ex.system.strip() or system_prompt,
                        prompt=ex.prompt.strip(),
                        response=ex.response.strip(),
                    )
                )

    if not examples:
        for prompt_tpl in bp.starter_prompts:
            prompt = prompt_tpl.replace("this topic", topic).replace("this subject", topic)
            examples.append(
                TextExample(
                    system=system_prompt,
                    prompt=prompt,
                    response="",
                )
            )
    return examples


def generate_voice_recording_script(
    num_lines: int = 30,
    custom_terms: List[str] | None = None,
) -> List[str]:
    """Generate up to 80 phonetically diverse recording lines incorporating optional custom vocabulary."""
    count = max(5, min(len(VOICE_SCRIPT_BANK), num_lines))
    lines: List[str] = []

    cleaned_terms = [t.strip() for t in (custom_terms or []) if t.strip()]
    if cleaned_terms:
        templates = (
            "Today we are testing accurate recognition for {term}.",
            "Please make sure {term} is spelled and pronounced clearly.",
            "In our latest project, {term} played a central role from start to finish.",
            "Could you double-check the settings for {term} before continuing?",
        )
        for idx, term in enumerate(cleaned_terms):
            lines.append(templates[idx % len(templates)].format(term=term))

    for sentence in VOICE_SCRIPT_BANK:
        if len(lines) >= count:
            break
        lines.append(sentence)

    return lines[:count]


def create_voice_workspace(
    output_dir: Path,
    script_lines: List[str],
    speaker_name: str = "custom_voice",
) -> Tuple[Path, int]:
    """Create a ready-to-record voice dataset folder with RECORDING_SCRIPT.txt and matching clip_XX.txt files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", speaker_name.strip().lower()).strip("_") or "clip"

    script_doc = [
        f"LoRA Studio Guided Recording Script — Speaker: {speaker_name}",
        "=" * 64,
        "Instructions:",
        "1. Record in a quiet room with consistent microphone distance (6-8 inches).",
        "2. Save each line as its matching .wav filename (e.g. " + f"{slug}_001.wav" + ") in this folder.",
        "3. Matching .txt transcripts are already created for you — no manual typing required!",
        "",
    ]

    for idx, line in enumerate(script_lines, start=1):
        clip_name = f"{slug}_{idx:03d}"
        write_transcript(output_dir / f"{clip_name}.wav", line)
        script_doc.append(f"[{idx:02d}] {clip_name}.wav")
        script_doc.append(f"     {line}")
        script_doc.append("")

    script_file = output_dir / "RECORDING_SCRIPT.txt"
    script_file.write_text("\n".join(script_doc), encoding="utf-8")
    meta_csv = output_dir / "metadata.csv"
    rows = ["file_name,transcription"]
    for idx, line in enumerate(script_lines, start=1):
        safe = line.replace('"', '""')
        rows.append(f'{slug}_{idx:03d}.wav,"{safe}"')
    meta_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return script_file, len(script_lines)
