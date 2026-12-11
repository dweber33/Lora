"""Guided Dataset Builder blueprints, photo prep pipeline, text scaffolds, and voice scripts."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageOps

from lora_studio.core.dataset import SUPPORTED_IMAGE_EXTENSIONS, write_caption
from lora_studio.core.presets import Modality, ModelFamily, QualityPreset
from lora_studio.core.text_dataset import TextExample, save_text_dataset
from lora_studio.core.voice_dataset import export_metadata_csv, write_transcript


def default_datasets_dir() -> Path:
    """Stable, CWD-independent folder for datasets built with the Guided Builder."""
    return Path.home() / "LoRA_Studio_Datasets"


@dataclass(frozen=True)
class ChecklistItem:
    title: str
    target_hint: str
    why_it_matters: str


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
    caption_tag_groups: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    starter_prompts: Tuple[str, ...] = ()


@dataclass
class PhotoPrepReport:
    output_dir: Path
    copied_count: int = 0
    skipped_unreadable: int = 0
    skipped_duplicates: int = 0
    skipped_tiny: int = 0
    rotated_exif_count: int = 0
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
        badge="15–25 photos",
        summary="Teach the AI a specific person or character so you can place them in brand-new scenes and outfits.",
        ideal_count_label="15–25 varied, sharp photos",
        min_recommended=12,
        ideal_recommended=20,
        recommended_model=ModelFamily.SDXL,
        recommended_preset=QualityPreset.BEGINNER,
        default_class_word="person",
        checklist=(
            ChecklistItem(
                "Close-up portraits (5–8 photos)",
                "Front, 3/4 left, 3/4 right, slight smile & neutral",
                "Teaches facial structure accurately from every camera angle.",
            ),
            ChecklistItem(
                "Waist-up / medium shots (5–6 photos)",
                "Different shirts, jackets, hairstyles if applicable",
                "Stops the AI from gluing one outfit onto your character forever.",
            ),
            ChecklistItem(
                "Full-body shots (3–5 photos)",
                "Standing, sitting, walking",
                "Teaches body proportions so full-body prompts look natural.",
            ),
            ChecklistItem(
                "Varied lighting & backgrounds (4+ scenes)",
                "Outdoor daylight, warm indoor, soft window light",
                "Prevents the background or lighting from baking into your trigger word.",
            ),
        ),
        dos=(
            "Use sharp, well-lit photos where the face is clearly visible.",
            "Vary outfits, facial expressions, and backgrounds across photos.",
            "Mention clothing and background in each caption so the AI separates them from the person.",
        ),
        donts=(
            "Avoid sunglasses, heavy beauty filters, or hands covering the face.",
            "Avoid group photos with other prominent people (crop them out first).",
            "Don't use 15 photos taken in the exact same room and shirt.",
        ),
        caption_tag_groups={
            "Framing": ("close-up portrait", "head and shoulders", "waist-up shot", "full body shot", "side profile"),
            "Expression": ("smiling", "neutral expression", "looking at camera", "looking away"),
            "Lighting": ("natural daylight", "warm indoor light", "soft window light", "golden hour light", "studio lighting"),
            "Setting": ("outdoors in a park", "city street background", "cozy indoor room", "plain neutral background"),
        },
    ),
    "image_pet": GoalBlueprint(
        id="image_pet",
        modality=Modality.IMAGE,
        title="Pet / Animal",
        badge="12–20 photos",
        summary="Capture your dog, cat, or animal's markings, fur texture, and personality cleanly.",
        ideal_count_label="12–20 sharp photos",
        min_recommended=10,
        ideal_recommended=16,
        recommended_model=ModelFamily.SDXL,
        recommended_preset=QualityPreset.BEGINNER,
        default_class_word="dog",
        checklist=(
            ChecklistItem(
                "Face & eyes close-ups (4–6 photos)",
                "Sharp focus on eyes, ears, and unique markings",
                "Locks in coat pattern, ear shape, and facial likeness.",
            ),
            ChecklistItem(
                "Sitting & lying poses (4–5 photos)",
                "Side view, front view, relaxed poses",
                "Teaches body build and fur colors accurately.",
            ),
            ChecklistItem(
                "Outdoor & action moments (4–5 photos)",
                "Grass, sidewalk, sunny park, playing",
                "Helps the pet generalize to new adventures and prompts.",
            ),
            ChecklistItem(
                "Indoor everyday shots (3–4 photos)",
                "Floor, rug, sofa — varied backgrounds",
                "Balances lighting and avoids baking in one couch or blanket.",
            ),
        ),
        dos=(
            "Shoot at your pet's eye level rather than always looking straight down.",
            "Include photos showing distinct fur markings from both left and right sides.",
            "Describe the collar, toy, or couch in the caption if you don't want it in every generation.",
        ),
        donts=(
            "Avoid motion-blurred action shots or dark grainy indoor snaps.",
            "Avoid photos where the pet is tiny in the far background.",
        ),
        caption_tag_groups={
            "Framing": ("close-up portrait", "full body photo", "eye-level shot", "side view"),
            "Pose": ("sitting", "lying down", "standing", "looking at camera", "playing"),
            "Lighting": ("bright outdoor sunlight", "soft indoor light", "golden hour", "cloudy daylight"),
            "Setting": ("on green grass", "on hardwood floor", "in a sunny park", "on a cozy sofa"),
        },
    ),
    "image_object": GoalBlueprint(
        id="image_object",
        modality=Modality.IMAGE,
        title="Product / Object / Prop",
        badge="12–20 photos",
        summary="Train a specific product, sneaker, mug, vehicle, or prop to render in any marketing or creative scene.",
        ideal_count_label="12–20 multi-angle photos",
        min_recommended=10,
        ideal_recommended=15,
        recommended_model=ModelFamily.SDXL,
        recommended_preset=QualityPreset.BALANCED,
        default_class_word="product",
        checklist=(
            ChecklistItem(
                "360° angles (6–8 photos)",
                "Front, 45° left, 45° right, side, back, slightly above",
                "Lets the AI render your object convincingly from any camera angle.",
            ),
            ChecklistItem(
                "Material & logo close-ups (3–4 photos)",
                "Macro details of texture, stitching, metallic finish, or shape",
                "Preserves crisp surface details instead of generic guesses.",
            ),
            ChecklistItem(
                "Different surfaces & contexts (4–6 photos)",
                "Wood table, stone counter, neutral backdrop, held in hand",
                "Teaches the object independently of a single tabletop.",
            ),
        ),
        dos=(
            "Keep the entire object sharp and unobstructed in most shots.",
            "Turn OFF Random Horizontal Flip if the object has text, logos, or asymmetrical buttons.",
            "Describe the tabletop/background clearly in each caption.",
        ),
        donts=(
            "Avoid harsh blown-out glare hiding logos or textures.",
            "Avoid cluttered backgrounds full of competing products.",
        ),
        caption_tag_groups={
            "Angle": ("front view", "three-quarter angle", "side view", "top-down view", "close-up detail"),
            "Surface": ("on a wooden table", "on white studio sweep", "on stone countertop", "held in hand"),
            "Lighting": ("clean studio lighting", "soft window light", "dramatic rim light", "natural daylight"),
        },
    ),
    "image_style": GoalBlueprint(
        id="image_style",
        modality=Modality.IMAGE,
        title="Art Style / Aesthetic",
        badge="20–40 images",
        summary="Capture an illustration style, painting technique, color palette, or visual aesthetic.",
        ideal_count_label="20–40 diverse artworks in one consistent style",
        min_recommended=18,
        ideal_recommended=30,
        recommended_model=ModelFamily.SDXL,
        recommended_preset=QualityPreset.BALANCED,
        default_class_word="style",
        checklist=(
            ChecklistItem(
                "Wide variety of subjects (20+ images)",
                "Portraits, landscapes, buildings, animals, objects",
                "CRITICAL: diverse subjects teach the AI the *style* instead of memorizing one character!",
            ),
            ChecklistItem(
                "Consistent visual DNA",
                "Same brushwork, line weight, shading, or color grading",
                "Mixing 3 unrelated styles produces muddy, inconsistent outputs.",
            ),
            ChecklistItem(
                "Clean, high-res crops (no watermarks)",
                "Crop out artist signatures, UI frames, or white borders",
                "Stops the AI from hallucinating fake signatures in every corner.",
            ),
        ),
        dos=(
            "Describe *what* is drawn in detail ('a lighthouse on a rocky cliff at sunset') + your style trigger word.",
            "Keep the style cohesive across all images.",
        ),
        donts=(
            "Do NOT describe the style itself in every caption (let your trigger word carry the style!).",
            "Avoid JPEG artifacts, screenshots with borders, or giant watermarks.",
        ),
        caption_tag_groups={
            "Subject": ("portrait", "landscape scene", "cozy interior", "fantasy creature", "city street", "still life"),
            "Mood": ("dramatic atmosphere", "whimsical mood", "serene evening", "vibrant daytime"),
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
            ChecklistItem(
                "Short & punchy replies (15–30 examples)",
                "1–3 sentence answers demonstrating your cadence",
                "Teaches concise phrasing without robotic filler.",
            ),
            ChecklistItem(
                "Medium explanations & drafts (20–50 examples)",
                "Emails, blog intros, summaries, advice in your voice",
                "Builds natural paragraph flow and vocabulary.",
            ),
            ChecklistItem(
                "Varied topics & user phrasings",
                "Different question styles — casual, formal, brief, detailed",
                "Prevents the LLM from only working on one narrow phrasing.",
            ),
        ),
        dos=(
            "Write responses the *exact* way you want the AI to reply — never include generic AI clichés you dislike.",
            "Keep your System Prompt consistent with how you'll chat later.",
        ),
        donts=(
            "Don't copy-paste contradictory tones into the same dataset.",
            "Don't leave robotic 'As an AI language model...' boilerplate inside responses.",
        ),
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
            ChecklistItem(
                "Core concepts & definitions (15–40 examples)",
                "Clear answers to foundational domain questions",
                "Establishes accurate terminology and reasoning.",
            ),
            ChecklistItem(
                "Step-by-step how-to guides (15–40 examples)",
                "Actionable procedures and best practices",
                "Teaches structured, practical answers.",
            ),
            ChecklistItem(
                "Troubleshooting & edge cases (15–40 examples)",
                "'What if X goes wrong?' and honest 'I don't know' boundaries",
                "Reduces hallucinations when the model faces tricky questions.",
            ),
        ),
        dos=(
            "Double-check every factual answer — the model will trust your dataset completely.",
            "Include a few examples where the right answer is asking a clarifying question.",
        ),
        donts=(
            "Don't rely on LoRA alone to memorize giant raw tables of dates/IDs (use RAG for live lookup data).",
            "Avoid 4,000-token wall-of-text answers unless you raise Max Sequence Length.",
        ),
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
            ChecklistItem(
                "100% consistent output schema",
                "Exact same keys, field order, or Markdown headings every time",
                "Consistency is what makes structured LoRAs laser-accurate.",
            ),
            ChecklistItem(
                "Messy & real-world inputs",
                "Typos, missing fields, rambling notes, bullet fragments",
                "Teaches the model to handle real human inputs cleanly.",
            ),
            ChecklistItem(
                "Missing-data handling examples",
                "Show how to output null / 'Unknown' when info isn't present",
                "Prevents the model from inventing fake values.",
            ),
        ),
        dos=(
            "Validate every JSON output before saving.",
            "Include edge cases (empty optional fields, multiple items, terse input).",
        ),
        donts=(
            "Don't mix extra conversational chatter ('Sure! Here is your JSON:') if you want raw structured output.",
        ),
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
        badge="30–100 clips",
        summary="Adapt Whisper to transcribe your specific voice, accent, microphone, or specialized jargon accurately.",
        ideal_count_label="30–100 short clips (3–12s each, ~5–15 min total)",
        min_recommended=20,
        ideal_recommended=50,
        recommended_model=ModelFamily.WHISPER_SMALL,
        recommended_preset=QualityPreset.BEGINNER,
        checklist=(
            ChecklistItem(
                "Short 3–12 second sentences",
                "One complete sentence or phrase per .wav clip",
                "Whisper trains fastest and cleanest on crisp sentence-level clips.",
            ),
            ChecklistItem(
                "Domain jargon & proper nouns included",
                "Read sentences containing names, acronyms, or technical terms you say often",
                "Directly fixes the words Whisper normally mishears.",
            ),
            ChecklistItem(
                "Exact verbatim transcripts",
                "Match every spoken word, capitalization, and punctuation",
                "Even small transcript typos teach Whisper wrong spellings.",
            ),
        ),
        dos=(
            "Record using the exact microphone and speaking style you normally dictate with.",
            "Include your custom names, brands, or technical vocabulary in the script generator below.",
        ),
        donts=(
            "Avoid long 60-second unsplit recordings — split into 3–12 second clips.",
            "Don't transcribe words you didn't actually say in the recording.",
        ),
    ),
    "voice_tts": GoalBlueprint(
        id="voice_tts",
        modality=Modality.VOICE,
        title="Custom Speaking Voice (SpeechT5 TTS)",
        badge="50–150 clips",
        summary="Build a clean studio dataset to fine-tune a reusable neural speaking voice.",
        ideal_count_label="50–150 studio clips (4–10s each, ~10–25 min total)",
        min_recommended=30,
        ideal_recommended=80,
        recommended_model=ModelFamily.SPEECHT5_TTS,
        recommended_preset=QualityPreset.BALANCED,
        checklist=(
            ChecklistItem(
                "Quiet, echo-free recording room",
                "Turn off fans/AC, record near soft furnishings, zero background music",
                "TTS models learn room echo and hiss just as eagerly as your voice!",
            ),
            ChecklistItem(
                "Consistent mic distance & volume",
                "Keep 6–8 inches from mic across all clips",
                "Prevents sudden volume or tone jumps in synthesized speech.",
            ),
            ChecklistItem(
                "Phonetically diverse script",
                "Statements, questions, numbers, and natural pauses",
                "Covers all English sounds so the voice can speak any new sentence cleanly.",
            ),
        ),
        dos=(
            "Trim long silences (>0.5s) at the start and end of each clip.",
            "Speak naturally at a steady pace with clear pronunciation.",
            "Save as 16 kHz mono 16-bit WAV whenever possible (LoRA Studio also auto-resamples).",
        ),
        donts=(
            "Never include clips with background TV, music, coughs, or clipping distortion.",
            "Avoid multiple speakers in the same training folder.",
        ),
    ),
}


# Phonetically rich, natural English recording sentences for Voice LoRAs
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
) -> PhotoPrepReport:
    """Safely copy, EXIF-fix, optionally resize, deduplicate, and starter-caption raw photos."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report = PhotoPrepReport(output_dir=output_dir)

    # Expand any folders passed in source_paths
    candidates: List[Path] = []
    for p in source_paths:
        if p.is_dir():
            candidates.extend(
                sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS)
            )
        elif p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
            candidates.append(p)

    seen_hashes: set[str] = set()
    starter_caption = compose_guided_caption(trigger_word, class_word=class_word, tags=default_tags or [])
    index = 1

    for src in candidates:
        try:
            raw_bytes = src.read_bytes()
            if skip_duplicates:
                digest = hashlib.sha256(raw_bytes).hexdigest()
                if digest in seen_hashes:
                    report.skipped_duplicates += 1
                    continue
                seen_hashes.add(digest)

            with Image.open(src) as im:
                orig_orientation = im.getexif().get(274, 1)
                fixed = ImageOps.exif_transpose(im).convert("RGB")
                if orig_orientation != 1:
                    report.rotated_exif_count += 1

                w, h = fixed.size
                if min(w, h) < min_short_edge:
                    report.skipped_tiny += 1
                    continue

                if max_long_edge > 0 and max(w, h) > max_long_edge:
                    scale = max_long_edge / float(max(w, h))
                    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
                    fixed = fixed.resize(new_size, Image.Resampling.LANCZOS)
                    report.resized_count += 1

                safe_slug = re.sub(r"[^a-zA-Z0-9]+", "_", trigger_word.strip().lower()).strip("_") or "img"
                dest_img = output_dir / f"{safe_slug}_{index:03d}.png"
                while dest_img.exists():
                    index += 1
                    dest_img = output_dir / f"{safe_slug}_{index:03d}.png"

                fixed.save(dest_img, format="PNG")
                write_caption(dest_img, starter_caption)
                report.copied_count += 1
                report.captions_written += 1
                index += 1
        except Exception:
            report.skipped_unreadable += 1

    return report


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
                    response="",  # Kept empty so unfilled cards are NEVER saved as training answers!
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
    # Also write metadata.csv template right away
    meta_csv = output_dir / "metadata.csv"
    rows = ["file_name,transcription"]
    for idx, line in enumerate(script_lines, start=1):
        safe = line.replace('"', '""')
        rows.append(f'{slug}_{idx:03d}.wav,"{safe}"')
    meta_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return script_file, len(script_lines)
