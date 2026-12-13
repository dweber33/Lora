"""Guided Dataset Builder blueprints, per-photo quality analyzer, crop aligner, voice recording DSP & coverage tracker."""

from __future__ import annotations

import array
import hashlib
import json
import math
import re
import statistics
import sys
import wave
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageFilter, ImageOps, ImageStat

from lora_studio.core.dataset import SUPPORTED_IMAGE_EXTENSIONS, write_caption
from lora_studio.core.phonetics import (
    LinePhoneticAnalysis,
    PhoneticCoverageSummary,
    PronunciationHint,
    analyze_line_phonetics,
    compute_phonetic_coverage,
    parse_custom_terms,
    strip_custom_term_hints,
)
from lora_studio.core.presets import Modality, ModelFamily, QualityPreset
from lora_studio.core.safe_io import atomic_write_json, atomic_write_wav_pcm16
from lora_studio.core.text_dataset import TextExample
from lora_studio.core.voice_dataset import INLINE_EXPRESSIVE_TAG_RE, has_inline_expressive_tags, write_transcript
from lora_studio.core.voice_script_easy import generate_easy_pack_raw_entries
from lora_studio.core.voice_script_packs import (
    BASE_CATEGORY_DELIVERY_CUES,
    SCRIPT_PACK_SPECS,
    TIER_SPECS,
    VOICE_CLIP_TARGET_PRESETS,
    VoiceClipTargetPreset,
    VoiceDatasetTier,
    VoiceScriptPack,
    VoiceScriptPackSpec,
    VoiceTierSpec,
    default_include_expressive_tags_for_model,
    generate_tier_raw_entries,
    get_voice_script_pack_spec,
    get_voice_tier_spec,
    list_voice_script_pack_specs,
    list_voice_tier_specs,
    tier_for_clip_target,
)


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
    set_median_blur: float = 0.0
    is_blurry: bool = False
    brightness: float = 128.0
    is_dark: bool = False
    is_low_res: bool = False
    is_tiny: bool = False
    is_tall_portrait: bool = False
    include: bool = True
    shot_category: str = ""
    crop_align: str = "center"  # "none" | "top" | "center" | "bottom"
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
            if self.set_median_blur > 0 and self.blur_score < 0.25 * self.set_median_blur:
                notes.append(
                    f"Noticeably softer than your other photos (sharpness {self.blur_score:.0f} vs set median {self.set_median_blur:.0f})"
                )
            else:
                notes.append(f"Looks blurry/soft (sharpness {self.blur_score:.0f}) — prefer sharper shots")
        if self.is_dark:
            notes.append(f"Very dark/underexposed (brightness {self.brightness:.0f}/255)")
        if self.is_tall_portrait and self.shot_category != "full_body" and self.crop_align != "none":
            notes.append("Tall vertical photo — check square crop box (Top-weighted keeps head framed; Full-body skips crop)")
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


@dataclass(frozen=True)
class VoiceScriptCategory:
    """Explicit phonetic & prosody category for built-in voice recording scripts."""

    key: str
    label: str
    short_label: str
    why_it_matters: str
    sentences: Tuple[str, ...]


@dataclass(frozen=True)
class VoiceScriptLine:
    index: int
    clip_filename: str
    category_key: str
    category_label: str
    text: str
    delivery_cue: str = ""


@dataclass
class VoiceRecordingMetrics:
    wav_path: Path
    duration_sec: float
    sample_rate: int
    channels: int
    raw_rms_dbfs: float
    raw_peak_dbfs: float
    final_rms_dbfs: float
    final_peak_dbfs: float
    clipped: bool = False
    too_quiet: bool = False
    too_long: bool = False
    too_short: bool = False
    cut_start: bool = False
    cut_end: bool = False
    updated_at: str = ""


@dataclass
class VoiceClipDraft:
    """Per-line voice recording state inside Stage 3's Built-In Recording Coach."""

    line: VoiceScriptLine
    wav_path: Path
    recorded: bool = False
    duration_sec: float = 0.0
    sample_rate: int = 16000
    raw_rms_dbfs: float = -96.0
    raw_peak_dbfs: float = -96.0
    peak_dbfs: float = -96.0
    rms_dbfs: float = -96.0
    clipped: bool = False
    too_quiet: bool = False
    too_long: bool = False
    too_short: bool = False
    cut_start: bool = False
    cut_end: bool = False
    updated_at: str = ""

    @property
    def warnings(self) -> List[str]:
        if not self.recorded:
            return []
        notes: List[str] = []
        if self.clipped:
            notes.append(f"Clipped audio (peak {self.raw_peak_dbfs:.1f} dBFS) — step slightly back or lower mic gain")
        if self.too_quiet:
            notes.append(f"Very quiet take (raw peak {self.raw_peak_dbfs:.1f} dBFS) — speak closer to mic")
        if self.too_long:
            notes.append(f"Over 15s ({self.duration_sec:.1f}s) — re-record a bit brisker for cleaner training")
        if self.too_short:
            notes.append(f"Very short ({self.duration_sec:.2f}s) — verify the full sentence was captured")
        if self.cut_start:
            notes.append("Rushed start — speech began right at 0.0s (wait for the green SPEAK cue)")
        if self.cut_end:
            notes.append("Ended too soon — speech was still active at Stop (pause a beat before stopping)")
        return notes


@dataclass
class VoiceProgressSummary:
    categories: List[CoverageCategoryProgress]
    recorded_count: int
    total_count: int
    total_duration_sec: float

    @property
    def total_minutes(self) -> float:
        return self.total_duration_sec / 60.0

    @property
    def formatted_duration(self) -> str:
        total_s = int(round(self.total_duration_sec))
        mins, secs = divmod(max(0, total_s), 60)
        return f"{mins}:{secs:02d}"


# 80 phonetically rich English recording sentences grouped into 5 explicit speech & prosody categories
VOICE_SCRIPT_CATEGORIES: Tuple[VoiceScriptCategory, ...] = (
    VoiceScriptCategory(
        key="phonetic_core",
        label="Phonetically Balanced Core",
        short_label="Phonetic Core",
        why_it_matters="Harvard-style sentences covering all 44 English phonemes, voiced/unvoiced pairs, fricatives (th/sh/zh), and crisp consonant clusters.",
        sentences=(
            "The quick brown fox jumps calmly over the sleeping garden hound.",
            "Bright morning sunlight streamed through the tall kitchen windows.",
            "The birch canoe slid smoothly across the glassy turquoise planks.",
            "Thick spring fog drifted silently past the twisted cypress branches.",
            "Freshly baked sourdough bread filled the quiet village bakery with warmth.",
            "Purple wildflowers swayed gently along the jagged southern ridge.",
            "A sharp splash of cold seawater stung the young sailor's cheeks.",
            "The brass compass needle swung steadily north beneath the crystal dial.",
            "Velvet theatre curtains shimmered softly as the brass orchestra tuned up.",
            "Crisp autumn leaves crunched underfoot along the cobbled church path.",
            "Golden sparks drifted upwards into the chilly midnight sky above camp.",
            "She judged the azure brooch carefully against the plush beige cloth.",
            "Strong gusts rattled the wooden shutters on the weathered lighthouse.",
            "Three playful otters plunged swiftly into the clear glacial river.",
            "A curious orange tabby watched raindrops zig-zag down the windowpane.",
            "The bronze wristwatch ticked faithfully through forty stormy winters.",
            "Early mist lifted above the quiet valley as hikers laced their boots.",
            "Two silver express trains glided smoothly past the crowded platform.",
            "Soft snowflakes settled quietly on the cedar fence posts at twilight.",
            "Fresh lemon zest brightened the simmering broth with crisp citrus notes.",
            "The old stone footbridge withstood three centuries of spring floods.",
            "Amber streetlights flickered awake along the rain-slicked boulevard.",
            "Bright emerald moss blanketed the fallen spruce beside the waterfall.",
            "Dark roast espresso paired smoothly with crunchy toasted almonds.",
            "A distant freight whistle echoed softly across the wide flat prairie.",
            "Ripe peaches and sweet dark cherries filled the woven wicker basket.",
            "The telescope revealed faint silver rings circling the distant planet.",
            "Clear acoustic spaces keep room echoes from blurring subtle consonants.",
        ),
    ),
    VoiceScriptCategory(
        key="questions",
        label="Questions & Rising Intonation",
        short_label="Questions",
        why_it_matters="Teaches natural rising pitch contours for yes/no questions and falling-rising inflection on wh-questions.",
        sentences=(
            "Could you double-check the rehearsal schedule before Friday afternoon?",
            "How many minutes does it usually take to drive across town at noon?",
            "Would you prefer a quick summary first, or the full technical walkthrough?",
            "Can we compare the earlier checkpoint against the updated model today?",
            "Did you hear the barred owl hooting softly from the oak tree last night?",
            "Should we schedule a brief check-in tomorrow morning at nine thirty?",
            "How far is the nearest coastal lighthouse from the sandy southern cove?",
            "Could you repeat that final measurement one more time, just a bit slower?",
            "Where did you leave the spare batteries for the wireless lapel microphone?",
            "Would a shorter real-world example make this idea easier to grasp?",
            "Can we export the finished weights and audition them right away?",
            "What surprised you most when you trained your very first custom model?",
            "Which color palette feels clearer and calmer for the main studio view?",
            "Have you ever noticed how quickly your ear catches tiny room echoes?",
        ),
    ),
    VoiceScriptCategory(
        key="pauses_cadence",
        label="Natural Pauses, Lists & Cadence",
        short_label="Pauses & Lists",
        why_it_matters="Builds natural breathing rhythm, comma pauses, em-dash breaks, and clear phrasing across multi-clause sentences.",
        sentences=(
            "Please remember to verify every number, proper name, and punctuation mark.",
            "Good lighting, clean audio, and thoughtful preparation — those always pay off.",
            "She paused near the harbor, listening closely to distant waves, gulls, and rigging.",
            "First, check your microphone level; next, take a relaxed breath; then press record.",
            "Rain tapped softly on the glass roof, while low thunder rolled far beyond the hills.",
            "Keep your shoulders loose, speak at an easy pace, and pause naturally at commas.",
            "On the workbench sat four essentials: sharp chisels, brass calipers, glue, and oak.",
            "Whether you write fiction, record tutorials, or build apps — clarity wins every time.",
            "He folded the paper blueprint neatly, slipped it into the tube, and sealed the cap.",
            "Clear punctuation — commas, colons, and dashes — helps listeners follow complex ideas.",
            "When tools feel calm, direct, and predictable, anyone can focus on creative work.",
            "Pack a warm jacket, spare wool socks, a headlamp, and plenty of drinking water.",
            "After a long winter, the first warm Saturday brings bicycles, kites, and picnics.",
            "Step back for a moment, listen carefully to the playback, and adjust only what helps.",
        ),
    ),
    VoiceScriptCategory(
        key="numbers_acronyms",
        label="Numbers, Dates, Prices & Acronyms",
        short_label="Numbers & Dates",
        why_it_matters="Prevents stumbling on digits, ordinals, clock times, currency, percentages, and technical acronyms.",
        sentences=(
            "Zero, one, two, three, four, five, six, seven, eight, and nine.",
            "On October 14th, 2026, our studio shipped version 2.4 at exactly 9:15 AM.",
            "The total came to $48.75 after a 15% discount and $3.20 local tax.",
            "Twenty-four crisp apples and sixteen pears fit neatly inside crate number 7.",
            "Plug the USB-C cable into port 2, then confirm the GPU shows 16 GB of VRAM.",
            "Flight 409 departs Gate B12 at 6:40 PM and lands around 10:05 PM.",
            "Export the final report as a PDF or CSV file via the REST API endpoint.",
            "Twelve handwritten postcards arrived from 380 miles away in under 48 hours.",
            "Our Wi-Fi router averages 650 Mbps over 5 GHz and 120 Mbps on 2.4 GHz.",
            "Between 1969 and 1972, NASA launched six crewed missions to the lunar surface.",
            "Forty-eight glass marbles weighed exactly 312 grams on the digital scale.",
            "Set the sample rate to 16,000 Hz, 16-bit mono PCM, and peak normalize to -3 dB.",
        ),
    ),
    VoiceScriptCategory(
        key="expressive_tone",
        label="Expressive & Conversational Tone",
        short_label="Expressive Tone",
        why_it_matters="Captures warm storytelling, genuine emphasis, calm reassurance, and conversational flow so your voice never sounds robotic.",
        sentences=(
            "A warm cup of coffee always makes an early Monday morning feel much friendlier.",
            "That clever fix just saved the whole team nearly three hours of headaches!",
            "Speak naturally, just as if you were explaining a favorite hobby to a good friend.",
            "Thank you for slowing down, listening closely, and giving every phrase real care.",
            "Honestly, unexpected detours often turn into the best stories of the entire trip.",
            "Small, steady habits beat frantic last-minute sprints every single time.",
            "Every tiny detail adds up — and you can genuinely hear the difference right away.",
            "Wait until you hear how crisp and lifelike a clean studio recording sounds!",
            "Take a slow breath, smile lightly, and let your voice settle into its natural range.",
            "Patience and steady practice turn tricky crafts into comfortable second nature.",
            "Simple tools that explain themselves clearly take all the guesswork out of creating.",
            "Press record whenever you feel ready, and enjoy hearing your custom voice come alive.",
        ),
    ),
)

VOICE_SCRIPT_CATEGORY_MAP: Dict[str, VoiceScriptCategory] = {c.key: c for c in VOICE_SCRIPT_CATEGORIES}

# Flattened 80-sentence bank preserved for backwards compatibility
VOICE_SCRIPT_BANK: Tuple[str, ...] = tuple(
    sentence for cat in VOICE_SCRIPT_CATEGORIES for sentence in cat.sentences
)


def _voice_shot_categories(targets: Dict[str, int]) -> Tuple[ShotCategorySpec, ...]:
    """Build Stage 2 ShotCategorySpec cards from the 5 phonetic & prosody script categories."""
    specs: List[ShotCategorySpec] = []
    for cat in VOICE_SCRIPT_CATEGORIES:
        target = targets.get(cat.key, 6)
        preview = tuple(f'Sample {i + 1}: "{s}"' for i, s in enumerate(cat.sentences[:3]))
        specs.append(
            ShotCategorySpec(
                key=cat.key,
                label=cat.label,
                target_count=target,
                why_it_matters=cat.why_it_matters,
                concrete_shots=preview,
            )
        )
    return tuple(specs)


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
        summary="Adapt Whisper to transcribe your specific voice, accent, microphone, or specialized jargon accurately using our built-in phonetic script and mic recorder.",
        ideal_count_label="30–80 short clips across 5 phonetic & prosody categories (3–12s each, max 30s)",
        min_recommended=20,
        ideal_recommended=30,
        recommended_model=ModelFamily.WHISPER_SMALL,
        recommended_preset=QualityPreset.BEGINNER,
        shot_categories=_voice_shot_categories(
            {
                "phonetic_core": 10,
                "questions": 5,
                "pauses_cadence": 5,
                "numbers_acronyms": 5,
                "expressive_tone": 5,
            }
        ),
        checklist=(
            ChecklistItem("Short 3–12 second sentences", "One complete sentence or phrase per .wav clip (never >30s)", "Whisper trains cleanest on complete sentence-level clips."),
            ChecklistItem("Domain jargon & proper nouns included", "Add custom names, acronyms, or technical terms in Stage 3", "Directly fixes the words Whisper normally mishears."),
            ChecklistItem("Exact verbatim transcripts", "Auto-saved matching .txt + metadata.csv for every recorded line", "Even small transcript typos teach Whisper wrong spellings."),
        ),
        golden_rules=(
            "A ready-to-read 80-line phonetically balanced script and 1-click microphone recorder are built right into Stage 3 — no Audacity required.",
            "Aim for the green meter zone (-18 to -6 dBFS) while speaking; avoid red clipping and quiet background fans/AC if the amber room-noise indicator lights up.",
            "Keep every clip under 15 seconds (max 30s for Whisper) and read each line verbatim so audio matches the auto-saved transcript 100%.",
            "Add your tricky names, acronyms, or technical jargon into Stage 3's Custom Words box so the script weaves them directly into your takes.",
        ),
        dos=(
            "Record directly in Stage 3 using your everyday dictation microphone (auto-saved at your mic's native sample rate).",
            "Keep auto-trim silence (>0.25s) and -18 dBFS RMS loudness leveling (-1 dBFS peak ceiling) enabled for consistent clips.",
        ),
        donts=(
            "Never leave long unsplit 60-second recordings — Whisper skips clips longer than 30s.",
            "Don't ad-lib extra words that aren't on the teleprompter line.",
        ),
    ),
    "voice_tts": GoalBlueprint(
        id="voice_tts",
        modality=Modality.VOICE,
        title="Custom Speaking Voice (VoxCPM2 / Orpheus 3B / SpeechT5)",
        badge="60–1,000 clips (300 recommended)",
        summary="Build a clean studio dataset to clone your lifelike speaking voice (48 kHz studio audio on VoxCPM2, 24 kHz on Orpheus 3B, or lightweight 16 kHz SpeechT5) using our built-in scripts, live meter, and 1-click recorder.",
        ideal_count_label="300 clips recommended (60 quick test up to 1,000 master archive, ~4–10s each)",
        min_recommended=60,
        ideal_recommended=300,
        recommended_model=ModelFamily.VOXCPM2,
        recommended_preset=QualityPreset.BALANCED,
        shot_categories=_voice_shot_categories(
            {
                "phonetic_core": 20,
                "questions": 10,
                "pauses_cadence": 10,
                "numbers_acronyms": 10,
                "expressive_tone": 10,
            }
        ),
        checklist=(
            ChecklistItem("Quiet, echo-free recording room", "Turn off fans/AC, record near soft furnishings, zero music", "TTS models learn room echo and hiss just as eagerly as your voice."),
            ChecklistItem("Consistent mic distance & green meter zone", "Keep 6–8 inches from mic aiming for -18 to -6 dBFS", "Prevents sudden volume or tone jumps across takes."),
            ChecklistItem("All 5 phonetic & prosody categories covered", "Core phonemes, questions, pauses/lists, numbers, expressive tone", "Covers all 44 English sounds and natural pitch contours."),
        ),
        golden_rules=(
            "Complete 1,000-line Everyday Easy & Studio Classic scripts and a built-in studio recorder are ready in Stage 3 — press Spacebar to record, play back, or re-record any line.",
            "Audio cleanliness beats everything: watch the live meter before recording and eliminate fans, AC hum, echo, and desk bumps.",
            "LoRA Studio automatically saves every take as mono 16-bit PCM WAV at your mic's native sample rate (zero lossy downsampling) with optional silence trimming (>0.25s) and -18 dBFS RMS loudness leveling (-1 dBFS peak ceiling).",
            "Train on VoxCPM2 for native 48 kHz studio cloning, Orpheus 3B for 24 kHz audio with inline expressive tags (<laugh>, <sigh>), or SpeechT5 on 6–8 GB GPUs.",
        ),
        dos=(
            "Use Stage 3's Play Back button on your first 2 takes to check for echo or mouth clicks.",
            "Re-record any line flagged with a yellow/red Clipping or Too Quiet warning.",
        ),
        donts=(
            "Never include background TV, music, coughs, chair creaks, or red clipping.",
            "Never mix two different speakers in the same voice dataset folder.",
        ),
    ),
}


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
    """Return a square-cropped copy of `im` using top/center/bottom alignment, or uncropped if align=='none'."""
    if align == "none":
        return im
    w, h = im.size
    box = compute_square_crop_box(w, h, align=align)
    if box == (0, 0, w, h):
        return im
    return im.crop(box)


def _compute_sharpness_and_brightness(im: Image.Image, max_eval_dim: int = 1024) -> Tuple[float, float]:
    """Fast JPEG-drafted sharpness score at ~training resolution (~1024px) + mean luma brightness."""
    # Use libjpeg DCT downscale when reading JPEGs (4x-8x faster than full decode)
    if getattr(im, "format", None) == "JPEG":
        try:
            im.draft("L", (max_eval_dim, max_eval_dim))
        except Exception:
            pass
    gray = im.convert("L")
    if max(gray.size) > max_eval_dim:
        gray.thumbnail((max_eval_dim, max_eval_dim), Image.Resampling.BILINEAR)

    brightness = float(ImageStat.Stat(gray).mean[0])
    w, h = gray.size
    if w < 3 or h < 3:
        return 0.0, round(brightness, 1)

    # C-accelerated Pillow 3x3 Laplacian variance measured at ~1024px (crop 1px unfiltered border first!)
    lap = gray.filter(ImageFilter.Kernel((3, 3), (0, -1, 0, -1, 4, -1, 0, -1, 0), scale=1, offset=128))
    lap_inner = lap.crop((1, 1, w - 1, h - 1))
    var = float(ImageStat.Stat(lap_inner).var[0])
    return round(var, 1), round(brightness, 1)


def analyze_photo_drafts(
    source_paths: List[Path],
    *,
    trigger_word: str = "",
    class_word: str = "",
    prefer_top_crop_for_portraits: bool = True,
    low_res_threshold: int = 768,
    min_short_edge: int = 256,
    blur_threshold: float = 25.0,
    relative_blur_ratio: float = 0.25,
    dark_threshold: float = 45.0,
) -> List[PhotoDraft]:
    """Inspect raw photos into per-photo drafts with fast JPEG draft, median-relative blur, dark, low-res & portrait checks."""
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
                # Read original header dimensions & EXIF BEFORE im.draft() mutates im.size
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

    # Compare each photo's sharpness against the set's median (catches moderate blur that beats a fixed floor)
    valid_scores = [d.blur_score for d in drafts if not d.is_duplicate and not d.is_tiny]
    if len(valid_scores) >= 3:
        median_sharp = round(float(statistics.median(valid_scores)), 1)
        for d in drafts:
            d.set_median_blur = median_sharp
            if median_sharp >= 30.0 and d.blur_score < (relative_blur_ratio * median_sharp):
                d.is_blurry = True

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

                should_crop = (
                    apply_square_crop
                    and fixed.size[0] != fixed.size[1]
                    and draft.crop_align != "none"
                    and draft.shot_category != "full_body"
                )
                if should_crop:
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


def _slugify_voice_prefix(speaker_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", speaker_name.strip().lower()).strip("_") or "clip"


def generate_categorized_voice_script(
    num_lines: int = 30,
    custom_terms: List[str] | None = None,
    filename_prefix: str = "clip",
) -> List[VoiceScriptLine]:
    """Generate up to 80 balanced recording lines across all 5 phonetic/prosody categories (+ optional jargon)."""
    count = max(5, min(len(VOICE_SCRIPT_BANK), num_lines))
    slug = _slugify_voice_prefix(filename_prefix)

    selected: List[Tuple[str, str, str]] = []  # (cat_key, cat_label, text)

    # Strip optional `Term = PRON-un-see-AY-shun` helper hints so saved transcripts stay pure
    cleaned_terms = strip_custom_term_hints(custom_terms)
    if cleaned_terms:
        templates = (
            "Today we are testing accurate recognition for {term}.",
            "Please make sure {term} is spelled and pronounced clearly.",
            "In our latest project, {term} played a central role from start to finish.",
            "Could you double-check the settings for {term} before continuing?",
        )
        for idx, term in enumerate(cleaned_terms[:count]):
            selected.append(
                (
                    "custom_terms",
                    "Custom Vocabulary",
                    templates[idx % len(templates)].format(term=term),
                )
            )

    remaining = count - len(selected)
    if remaining > 0:
        # Allocate proportionally: 2 parts phonetic_core, 1 part each for the 4 prosody/domain categories
        weights = (2, 1, 1, 1, 1)
        weight_sum = sum(weights)
        alloc = [0] * len(VOICE_SCRIPT_CATEGORIES)

        # Guarantee at least 1 line per category when remaining >= 5
        if remaining >= len(VOICE_SCRIPT_CATEGORIES):
            for i in range(len(VOICE_SCRIPT_CATEGORIES)):
                alloc[i] = min(len(VOICE_SCRIPT_CATEGORIES[i].sentences), max(1, (remaining * weights[i]) // weight_sum))
        else:
            for i in range(remaining):
                alloc[i] = 1

        # Trim or top-up to hit exact `remaining`
        while sum(alloc) > remaining:
            # Reduce from the largest allocation first
            idx_max = max(range(len(alloc)), key=lambda i: alloc[i])
            if alloc[idx_max] > 0:
                alloc[idx_max] -= 1
            else:
                break

        rr = 0
        while sum(alloc) < remaining:
            cat_idx = rr % len(VOICE_SCRIPT_CATEGORIES)
            if alloc[cat_idx] < len(VOICE_SCRIPT_CATEGORIES[cat_idx].sentences):
                alloc[cat_idx] += 1
            rr += 1
            if rr > len(VOICE_SCRIPT_BANK) * 2:
                break

        for cat, take_n in zip(VOICE_SCRIPT_CATEGORIES, alloc):
            for sentence in cat.sentences[:take_n]:
                selected.append((cat.key, cat.label, sentence))

    result: List[VoiceScriptLine] = []
    for idx, (cat_key, cat_label, text) in enumerate(selected[:count], start=1):
        result.append(
            VoiceScriptLine(
                index=idx,
                clip_filename=f"{slug}_{idx:03d}.wav",
                category_key=cat_key,
                category_label=cat_label,
                text=text,
                delivery_cue=BASE_CATEGORY_DELIVERY_CUES.get(cat_key, "Podcast Anchor — clear & natural"),
            )
        )
    return result


def pack_voice_filename_prefix(filename_prefix: str, script_pack_id: VoiceScriptPack | str) -> str:
    """Return pack-unique clip filename prefix so Everyday Easy and Studio Classic clips never collide.

    - Studio Classic: `<slug>` (e.g. `danielvoice` -> `danielvoice_001.wav`) — preserves all existing datasets untouched.
    - Everyday Easy: `<slug>_easy` (e.g. `danielvoice_easy` -> `danielvoice_easy_001.wav`).
    """
    pack = VoiceScriptPack(script_pack_id) if isinstance(script_pack_id, str) else script_pack_id
    slug = _slugify_voice_prefix(filename_prefix)
    if pack == VoiceScriptPack.EVERYDAY_EASY:
        return slug if slug.endswith("_easy") else f"{slug}_easy"
    return slug


def generate_tiered_voice_script(
    tier: VoiceDatasetTier | str = VoiceDatasetTier.BASE,
    *,
    num_lines: Optional[int] = None,
    custom_terms: Optional[List[str]] = None,
    filename_prefix: str = "clip",
    start_index: int = 1,
    exclude_texts: Optional[Sequence[str]] = None,
    script_pack_id: VoiceScriptPack | str = VoiceScriptPack.CLASSIC,
    include_expressive_tags: Optional[bool] = None,
) -> List[VoiceScriptLine]:
    """Generate a unique, delivery-cued recording script for Everyday Easy or Studio Classic packs.

    Defaults (`script_pack_id="classic"`, `include_expressive_tags=None`) preserve 100%
    byte-for-byte backwards compatibility with existing Studio Classic sessions and tests.
    """
    t_enum = VoiceDatasetTier(tier) if isinstance(tier, str) else tier
    pack_enum = VoiceScriptPack(script_pack_id) if isinstance(script_pack_id, str) else script_pack_id
    spec = get_voice_tier_spec(t_enum)
    target = int(num_lines) if num_lines is not None else spec.default_clips
    slug = pack_voice_filename_prefix(filename_prefix, pack_enum)

    # Default expressive tag flag: True for Classic legacy callers, False for Everyday Easy unless requested
    eff_include_tags = (
        bool(include_expressive_tags)
        if include_expressive_tags is not None
        else (pack_enum == VoiceScriptPack.CLASSIC)
    )

    # --- Brand-new Everyday Easy (5th-grade natural conversation) 1,000-line pack ---
    if pack_enum == VoiceScriptPack.EVERYDAY_EASY:
        cleaned_terms = strip_custom_term_hints(custom_terms)
        excl_list = list(exclude_texts or ())
        selected_easy: List[Tuple[str, str, str, str]] = []
        if cleaned_terms:
            easy_templates = (
                ("Today we are practicing clear, natural speech using the word {term}.", "Clear & Friendly — say the custom word naturally"),
                ("Did you hear how clearly {term} came through when we read that line?", "Curious Question — gentle rise at the end"),
                ("Everyone on our street kept talking about {term} all weekend long!", "Upbeat & Smiling — warm natural emphasis"),
                ("Honestly, once you say {term} out loud a few times, it flows smoothly.", "Friendly Chat — relaxed conversational tone"),
            )
            excl_set = {e.strip().lower() for e in excl_list}
            for idx_t, term in enumerate(cleaned_terms[: min(target, len(cleaned_terms))]):
                tpl, cue = easy_templates[idx_t % len(easy_templates)]
                line_txt = tpl.format(term=term)
                if line_txt.strip().lower() not in excl_set:
                    selected_easy.append(("custom_terms", "Custom Vocabulary", line_txt, cue))
                    excl_list.append(line_txt)
                    excl_set.add(line_txt.strip().lower())

        remaining = max(0, target - len(selected_easy))
        if remaining > 0:
            selected_easy.extend(
                generate_easy_pack_raw_entries(
                    num_lines=remaining,
                    include_expressive_tags=eff_include_tags,
                    exclude_texts=excl_list,
                )
            )
        return [
            VoiceScriptLine(
                index=start_index + offset,
                clip_filename=f"{slug}_{start_index + offset:03d}.wav",
                category_key=cat_key,
                category_label=cat_label,
                text=txt,
                delivery_cue=cue,
            )
            for offset, (cat_key, cat_label, txt, cue) in enumerate(selected_easy[:target])
        ]

    # --- Studio Classic (Original) — 100% preserved for existing sessions & tests ---
    if t_enum == VoiceDatasetTier.BASE and start_index == 1 and not exclude_texts and eff_include_tags:
        return generate_categorized_voice_script(
            num_lines=target,
            custom_terms=custom_terms,
            filename_prefix=filename_prefix,
        )

    if t_enum == VoiceDatasetTier.BASE:
        base_all = generate_categorized_voice_script(
            num_lines=len(VOICE_SCRIPT_BANK),
            custom_terms=custom_terms,
            filename_prefix=filename_prefix,
        )
        excl = {str(x).strip().lower() for x in (exclude_texts or ()) if str(x).strip()}
        filtered = [
            ln
            for ln in base_all
            if ln.text.strip().lower() not in excl
            and (eff_include_tags or not has_inline_expressive_tags(ln.text))
        ][:target]
        return [
            VoiceScriptLine(
                index=start_index + i,
                clip_filename=f"{slug}_{start_index + i:03d}.wav",
                category_key=ln.category_key,
                category_label=ln.category_label,
                text=ln.text,
                delivery_cue=ln.delivery_cue,
            )
            for i, ln in enumerate(filtered)
        ]

    # Medium (Expressive) and Pro (Ultimate Clone) Classic tiers
    # Strip optional `Term = PRON-un-see-AY-shun` helper hints so saved transcripts stay pure
    cleaned_terms = strip_custom_term_hints(custom_terms)
    excl_list = list(exclude_texts or ())
    selected: List[Tuple[str, str, str, str]] = []
    if cleaned_terms:
        templates = (
            ("Today we are testing clear pronunciation and natural delivery for {term}.", "Clear & Confident — pronounce custom term naturally"),
            ("Wait—did you hear how cleanly {term} came through on that last playback?", "Curious Question — emphasize custom term naturally"),
            ("In our latest studio project, {term} turned out to be the real game changer!", "Upbeat & Smiling — highlight custom term"),
            ("Honestly, once we dialed in {term}, the whole workflow felt effortless.", "Podcast Anchor — warm & conversational"),
        )
        for idx_t, term in enumerate(cleaned_terms[: min(target, len(cleaned_terms))]):
            tpl, cue = templates[idx_t % len(templates)]
            line_txt = tpl.format(term=term)
            if line_txt.strip().lower() not in {e.strip().lower() for e in excl_list}:
                selected.append(("custom_terms", "Custom Vocabulary", line_txt, cue))
                excl_list.append(line_txt)

    remaining = max(0, target - len(selected))
    if remaining > 0:
        raw_entries = generate_tier_raw_entries(
            t_enum,
            num_lines=remaining,
            exclude_texts=excl_list,
            include_expressive_tags=eff_include_tags,
        )
        selected.extend(raw_entries)

    out: List[VoiceScriptLine] = []
    for offset, (cat_key, cat_label, txt, cue) in enumerate(selected[:target]):
        seq_num = start_index + offset
        out.append(
            VoiceScriptLine(
                index=seq_num,
                clip_filename=f"{slug}_{seq_num:03d}.wav",
                category_key=cat_key,
                category_label=cat_label,
                text=txt,
                delivery_cue=cue,
            )
        )
    return out


def generate_voice_recording_script(
    num_lines: int = 30,
    custom_terms: List[str] | None = None,
) -> List[str]:
    """Generate up to 80 phonetically diverse recording lines incorporating optional custom vocabulary."""
    return [
        line.text
        for line in generate_categorized_voice_script(num_lines=num_lines, custom_terms=custom_terms)
    ]


# ---------------------------------------------------------------------------
# Pure-Python WAV Recording DSP, Metering, Silence Trim & Normalization
# ---------------------------------------------------------------------------

METER_IDEAL_MIN_DBFS = -18.0
METER_IDEAL_MAX_DBFS = -6.0
METER_CLIP_DBFS = -1.0
METER_ROOM_NOISE_WARN_DBFS = -40.0


def pcm_bytes_to_mono_floats(
    raw_bytes: bytes,
    sample_format: str = "int16",
    channels: int = 1,
) -> List[float]:
    """Decode little-endian raw PCM bytes (int16/int32/float32/uint8) into mono floats in [-1.0, 1.0]."""
    if not raw_bytes or channels <= 0:
        return []

    fmt = sample_format.lower().strip()
    if fmt in ("int16", "s16", "pcm16"):
        width = 2
        usable = (len(raw_bytes) // (width * channels)) * (width * channels)
        if usable == 0:
            return []
        arr = array.array("h")
        arr.frombytes(raw_bytes[:usable])
        if sys.byteorder != "little":
            arr.byteswap()
        scale = 1.0 / 32768.0
        if channels == 1:
            return [v * scale for v in arr]
        inv = scale / float(channels)
        return [sum(arr[i : i + channels]) * inv for i in range(0, len(arr), channels)]

    if fmt in ("float", "float32", "f32"):
        width = 4
        usable = (len(raw_bytes) // (width * channels)) * (width * channels)
        if usable == 0:
            return []
        arr_f = array.array("f")
        arr_f.frombytes(raw_bytes[:usable])
        if sys.byteorder != "little":
            arr_f.byteswap()
        if channels == 1:
            return [max(-1.0, min(1.0, float(v))) for v in arr_f]
        inv = 1.0 / float(channels)
        return [max(-1.0, min(1.0, sum(arr_f[i : i + channels]) * inv)) for i in range(0, len(arr_f), channels)]

    if fmt in ("int32", "s32"):
        width = 4
        usable = (len(raw_bytes) // (width * channels)) * (width * channels)
        if usable == 0:
            return []
        arr_i = array.array("i")
        arr_i.frombytes(raw_bytes[:usable])
        if sys.byteorder != "little":
            arr_i.byteswap()
        scale = 1.0 / 2147483648.0
        if channels == 1:
            return [v * scale for v in arr_i]
        inv = scale / float(channels)
        return [sum(arr_i[i : i + channels]) * inv for i in range(0, len(arr_i), channels)]

    if fmt in ("uint8", "u8"):
        usable = (len(raw_bytes) // channels) * channels
        if usable == 0:
            return []
        data = raw_bytes[:usable]
        if channels == 1:
            return [(b - 128) / 128.0 for b in data]
        inv = 1.0 / (128.0 * channels)
        return [(sum(data[i : i + channels]) - 128 * channels) * inv for i in range(0, len(data), channels)]

    raise ValueError(f"Unsupported PCM sample format: {sample_format}")


def mono_floats_to_pcm16_bytes(samples: Sequence[float]) -> bytes:
    """Quantize mono float samples in [-1.0, 1.0] into little-endian signed 16-bit PCM bytes."""
    arr = array.array(
        "h",
        (max(-32768, min(32767, int(round(s * 32767.0)))) for s in samples),
    )
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def resample_mono_floats(samples: Sequence[float], src_rate: int, dst_rate: int = 16000) -> List[float]:
    """Anti-aliased pure-Python mono resampling (fast integer decimation or windowed-sinc interpolation)."""
    n = len(samples)
    if n == 0 or src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate:
        return list(samples)

    # Fast anti-aliased path for exact integer downsampling (e.g. 48000 -> 16000, 32000 -> 16000)
    if src_rate > dst_rate and src_rate % dst_rate == 0:
        ratio = src_rate // dst_rate
        half = ratio
        # Symmetric Hann-like low-pass kernel of length (2*ratio + 1)
        weights = [0.5 * (1.0 - math.cos(2.0 * math.pi * (k + 1) / (2 * half + 2))) for k in range(2 * half + 1)]
        w_sum = sum(weights) or 1.0
        weights = [w / w_sum for w in weights]
        out: List[float] = []
        for center in range(0, n, ratio):
            acc = 0.0
            for k, w in enumerate(weights):
                idx = center + k - half
                if idx < 0:
                    idx = 0
                elif idx >= n:
                    idx = n - 1
                acc += samples[idx] * w
            out.append(acc)
        return out

    # General windowed-sinc resampling (cutoff at min(1, dst_rate/src_rate))
    out_len = max(1, int(round(n * (dst_rate / float(src_rate)))))
    ratio = src_rate / float(dst_rate)
    cutoff = min(1.0, dst_rate / float(src_rate))
    taps = 4 if cutoff < 1.0 else 2
    out = []
    for i in range(out_len):
        src_pos = i * ratio
        center = int(math.floor(src_pos))
        acc = 0.0
        w_total = 0.0
        for k in range(center - taps + 1, center + taps + 1):
            if 0 <= k < n:
                dx = src_pos - k
                if abs(dx) < 1e-9:
                    sinc = 1.0
                else:
                    x = math.pi * dx * cutoff
                    sinc = math.sin(x) / x
                # Hann window over [-taps, taps]
                win = 0.5 * (1.0 + math.cos(math.pi * dx / float(taps)))
                w = sinc * win
                acc += samples[k] * w
                w_total += w
        out.append(acc / w_total if abs(w_total) > 1e-9 else 0.0)
    return out


def compute_audio_levels_dbfs(samples: Sequence[float]) -> Tuple[float, float]:
    """Return (rms_dbfs, peak_dbfs) clamped to [-96.0, 0.0]."""
    if not samples:
        return (-96.0, -96.0)
    sum_sq = 0.0
    peak = 0.0
    for s in samples:
        a = abs(s)
        if a > peak:
            peak = a
        sum_sq += s * s
    rms = math.sqrt(sum_sq / float(len(samples)))
    rms_db = max(-96.0, min(0.0, 20.0 * math.log10(max(rms, 1e-5))))
    peak_db = max(-96.0, min(0.0, 20.0 * math.log10(max(peak, 1e-5))))
    return (round(rms_db, 1), round(peak_db, 1))


def classify_mic_meter_zone(
    rms_dbfs: float,
    peak_dbfs: float,
    is_recording: bool = False,
) -> Tuple[str, str]:
    """Classify live mic level into (zone_key, human_hint): clip / hot / ideal / noisy / quiet."""
    if peak_dbfs >= METER_CLIP_DBFS:
        return ("clip", "CLIPPING! Move back slightly or lower mic gain")
    if METER_IDEAL_MIN_DBFS <= peak_dbfs <= METER_IDEAL_MAX_DBFS:
        return ("ideal", "Ideal recording level (-18 to -6 dBFS)")
    if METER_IDEAL_MAX_DBFS < peak_dbfs < METER_CLIP_DBFS:
        return ("hot", "Slightly hot (-6 to -1 dBFS) — tiny step back avoids clipping")
    if not is_recording and rms_dbfs > METER_ROOM_NOISE_WARN_DBFS:
        return ("noisy", "Background room noise too loud — quiet fans, AC, or mic boost")
    if is_recording:
        return ("quiet", "Low level — speak clearly 6–8 inches from your mic")
    return ("quiet", "Quiet room — ready to record")


def trim_silence_mono(
    samples: Sequence[float],
    sample_rate: int = 16000,
    threshold_dbfs: float = -40.0,
    max_edge_silence_sec: float = 0.25,
    keep_pad_sec: float = 0.12,
) -> List[float]:
    """Trim leading/trailing silence exceeding max_edge_silence_sec (>0.25s), keeping natural speech padding."""
    n = len(samples)
    if n == 0 or sample_rate <= 0:
        return list(samples)

    frame_len = max(1, int(round(sample_rate * 0.02)))  # 20 ms analysis windows
    thresh = 10.0 ** (threshold_dbfs / 20.0)

    first_active = -1
    last_active = -1
    num_frames = (n + frame_len - 1) // frame_len

    for f_idx in range(num_frames):
        start = f_idx * frame_len
        end = min(n, start + frame_len)
        chunk_len = end - start
        if chunk_len <= 0:
            continue
        sq = 0.0
        for s in samples[start:end]:
            sq += s * s
        rms = math.sqrt(sq / float(chunk_len))
        if rms >= thresh:
            if first_active < 0:
                first_active = f_idx
            last_active = f_idx

    if first_active < 0:
        # Pure silence / ultra-quiet clip — never wipe out samples
        return list(samples)

    active_start_sample = first_active * frame_len
    active_end_sample = min(n, (last_active + 1) * frame_len)

    leading_sec = active_start_sample / float(sample_rate)
    trailing_sec = (n - active_end_sample) / float(sample_rate)
    pad_samples = int(round(keep_pad_sec * sample_rate))

    trim_start = max(0, active_start_sample - pad_samples) if leading_sec > max_edge_silence_sec else 0
    trim_end = min(n, active_end_sample + pad_samples) if trailing_sec > max_edge_silence_sec else n

    if trim_end <= trim_start:
        return list(samples)
    return list(samples[trim_start:trim_end])


def normalize_peak_dbfs(
    samples: Sequence[float],
    target_dbfs: float = -3.0,
    min_peak_dbfs: float = -55.0,
) -> List[float]:
    """Peak-normalize mono floats to target_dbfs (default -3.0 dBFS), skipping pure silence."""
    if not samples:
        return []
    peak = max(abs(s) for s in samples)
    if peak <= 0.0:
        return list(samples)
    peak_db = 20.0 * math.log10(peak)
    if peak_db < min_peak_dbfs:
        return list(samples)
    target_amp = 10.0 ** (target_dbfs / 20.0)
    gain = target_amp / peak
    return [max(-1.0, min(1.0, s * gain)) for s in samples]


def normalize_rms_loudness(
    samples: Sequence[float],
    target_rms_dbfs: float = -18.0,
    peak_ceiling_dbfs: float = -1.0,
    active_gate_dbfs: float = -45.0,
    min_rms_dbfs: float = -55.0,
    sample_rate: int = 16000,
) -> List[float]:
    """Normalize active-speech RMS average loudness to target_rms_dbfs with a peak ceiling limiter (ideal for TTS)."""
    n = len(samples)
    if n == 0:
        return []

    frame_len = max(1, int(round(max(8000, sample_rate) * 0.02)))
    gate_amp = 10.0 ** (active_gate_dbfs / 20.0)
    active_sq = 0.0
    active_cnt = 0
    total_sq = 0.0
    peak = 0.0

    for start in range(0, n, frame_len):
        end = min(n, start + frame_len)
        f_sq = 0.0
        for s in samples[start:end]:
            a = abs(s)
            if a > peak:
                peak = a
            f_sq += s * s
        total_sq += f_sq
        f_len = end - start
        if f_len > 0 and math.sqrt(f_sq / float(f_len)) >= gate_amp:
            active_sq += f_sq
            active_cnt += f_len

    if peak <= 0.0:
        return list(samples)

    eff_rms = math.sqrt(active_sq / float(active_cnt)) if active_cnt > 0 else math.sqrt(total_sq / float(n))
    if eff_rms <= 0.0:
        return list(samples)
    eff_rms_db = 20.0 * math.log10(eff_rms)
    if eff_rms_db < min_rms_dbfs:
        return list(samples)

    gain = 10.0 ** ((target_rms_dbfs - eff_rms_db) / 20.0)
    # Apply safe peak ceiling so sharp transients never hard-clip
    ceiling_amp = 10.0 ** (peak_ceiling_dbfs / 20.0)
    if peak * gain > ceiling_amp:
        gain = ceiling_amp / peak

    return [max(-1.0, min(1.0, s * gain)) for s in samples]


def detect_speech_edge_cuts(
    samples: Sequence[float],
    sample_rate: int = 16000,
    *,
    edge_window_sec: float = 0.04,
    active_dbfs: float = -34.0,
) -> Tuple[bool, bool]:
    """Detect if speech was already active right at 0.0s (rushed start) or still active at stop (cut-off end)."""
    n = len(samples)
    sr = max(8000, int(sample_rate or 16000))
    if n < int(sr * 0.25):
        return (False, False)

    win = max(1, min(n // 4, int(round(sr * edge_window_sec))))
    thresh = 10.0 ** (active_dbfs / 20.0)

    def _window_rms(chunk: Sequence[float]) -> float:
        if not chunk:
            return 0.0
        sq = sum(s * s for s in chunk)
        return math.sqrt(sq / float(len(chunk)))

    cut_start = _window_rms(samples[:win]) >= thresh
    cut_end = _window_rms(samples[-win:]) >= thresh
    return (cut_start, cut_end)


def apply_edge_fade_mono(
    samples: Sequence[float],
    sample_rate: int = 16000,
    fade_ms: float = 10.0,
) -> List[float]:
    """Apply a gentle micro fade-in and fade-out (default 10 ms) to prevent digital clicks at clip boundaries."""
    out = list(samples)
    n = len(out)
    if n < 8 or sample_rate <= 0 or fade_ms <= 0.0:
        return out
    fade_len = min(n // 4, max(1, int(round(sample_rate * (fade_ms / 1000.0)))))
    for i in range(fade_len):
        gain = i / float(fade_len)
        out[i] *= gain
        out[n - 1 - i] *= gain
    return out


def save_recorded_wav(
    samples: Sequence[float],
    src_sample_rate: int,
    dest_path: Path,
    *,
    target_sample_rate: Optional[int] = None,
    auto_trim_silence: bool = True,
    normalize_audio: bool = True,
    normalize_mode: str = "rms",
    target_rms_dbfs: float = -18.0,
    peak_ceiling_dbfs: float = -1.0,
    target_peak_dbfs: float = -3.0,
    max_duration_sec: float = 15.0,
) -> VoiceRecordingMetrics:
    """Save recorded mono samples as 16-bit PCM WAV at native mic rate (avoiding lossy downsampling) with trim & RMS loudness matching."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    raw_rms_db, raw_peak_db = compute_audio_levels_dbfs(samples)
    clipped = raw_peak_db >= -0.3
    too_quiet = len(samples) > 0 and raw_peak_db < -24.0
    cut_start, cut_end = detect_speech_edge_cuts(samples, src_sample_rate)

    save_sr = int(target_sample_rate) if (target_sample_rate and target_sample_rate > 0) else max(8000, int(src_sample_rate or 16000))
    if save_sr != src_sample_rate:
        processed = resample_mono_floats(samples, src_sample_rate, save_sr)
    else:
        processed = list(samples)

    if auto_trim_silence:
        processed = trim_silence_mono(processed, sample_rate=save_sr)
    if normalize_audio:
        if normalize_mode == "peak":
            processed = normalize_peak_dbfs(processed, target_dbfs=target_peak_dbfs)
        else:
            processed = normalize_rms_loudness(
                processed,
                target_rms_dbfs=target_rms_dbfs,
                peak_ceiling_dbfs=peak_ceiling_dbfs,
                sample_rate=save_sr,
            )
    processed = apply_edge_fade_mono(processed, sample_rate=save_sr, fade_ms=10.0)

    final_rms_db, final_peak_db = compute_audio_levels_dbfs(processed)
    pcm16 = mono_floats_to_pcm16_bytes(processed)

    atomic_write_wav_pcm16(dest_path, pcm16, channels=1, sample_rate=save_sr)

    duration_sec = round(len(processed) / float(save_sr), 2) if save_sr > 0 else 0.0
    return VoiceRecordingMetrics(
        wav_path=dest_path,
        duration_sec=duration_sec,
        sample_rate=save_sr,
        channels=1,
        raw_rms_dbfs=raw_rms_db,
        raw_peak_dbfs=raw_peak_db,
        final_rms_dbfs=final_rms_db,
        final_peak_dbfs=final_peak_db,
        clipped=clipped,
        too_quiet=too_quiet,
        too_long=duration_sec > max_duration_sec,
        too_short=0.0 < duration_sec < 1.0,
        cut_start=cut_start,
        cut_end=cut_end,
    )


def inspect_voice_clip_wav(wav_path: Path, max_duration_sec: float = 15.0) -> Optional[VoiceRecordingMetrics]:
    """Read an existing WAV file from disk and compute duration, levels, and recording warnings."""
    if not wav_path.exists() or not wav_path.is_file():
        return None
    try:
        with wave.open(str(wav_path), "rb") as wf:
            channels = wf.getnchannels() or 1
            sampwidth = wf.getsampwidth()
            rate = wf.getframerate() or 16000
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)
        fmt_map = {1: "uint8", 2: "int16", 4: "int32"}
        sample_fmt = fmt_map.get(sampwidth)
        duration = round(nframes / float(rate), 2) if rate > 0 else 0.0
        if sample_fmt:
            floats = pcm_bytes_to_mono_floats(raw, sample_format=sample_fmt, channels=channels)
            rms_db, peak_db = compute_audio_levels_dbfs(floats)
        else:
            rms_db, peak_db = (-96.0, -96.0)
        return VoiceRecordingMetrics(
            wav_path=wav_path,
            duration_sec=duration,
            sample_rate=rate,
            channels=channels,
            raw_rms_dbfs=rms_db,
            raw_peak_dbfs=peak_db,
            final_rms_dbfs=rms_db,
            final_peak_dbfs=peak_db,
            clipped=peak_db >= -0.3,
            too_quiet=(nframes > 0 and peak_db < -24.0),
            too_long=duration > max_duration_sec,
            too_short=(0.0 < duration < 1.0),
        )
    except Exception:
        return None


def build_voice_clip_drafts(
    output_dir: Path,
    categorized_lines: Sequence[VoiceScriptLine],
) -> List[VoiceClipDraft]:
    """Build per-line VoiceClipDraft objects pointing at their matching WAV paths inside output_dir."""
    return [
        VoiceClipDraft(line=line, wav_path=output_dir / line.clip_filename)
        for line in categorized_lines
    ]


def apply_metrics_to_voice_draft(
    draft: VoiceClipDraft,
    metrics: VoiceRecordingMetrics,
    *,
    timestamp: str | None = None,
) -> None:
    """Update a VoiceClipDraft in-place from recorded or disk-inspected WAV metrics."""
    draft.recorded = True
    draft.duration_sec = metrics.duration_sec
    draft.sample_rate = metrics.sample_rate
    draft.raw_rms_dbfs = metrics.raw_rms_dbfs
    draft.raw_peak_dbfs = metrics.raw_peak_dbfs
    draft.rms_dbfs = metrics.final_rms_dbfs
    draft.peak_dbfs = metrics.final_peak_dbfs
    draft.clipped = metrics.clipped
    draft.too_quiet = metrics.too_quiet
    draft.too_long = metrics.too_long
    draft.too_short = metrics.too_short
    draft.cut_start = metrics.cut_start
    draft.cut_end = metrics.cut_end
    draft.updated_at = timestamp if timestamp is not None else datetime.now().isoformat(timespec="seconds")


def scan_voice_drafts_from_disk(
    drafts: Sequence[VoiceClipDraft],
    max_duration_sec: float = 15.0,
) -> int:
    """Scan output folder for existing WAV files matching each draft line. Returns recorded clip count."""
    recorded_count = 0
    for draft in drafts:
        metrics = inspect_voice_clip_wav(draft.wav_path, max_duration_sec=max_duration_sec)
        if metrics is not None and metrics.duration_sec > 0:
            apply_metrics_to_voice_draft(draft, metrics)
            recorded_count += 1
        else:
            draft.recorded = False
            draft.duration_sec = 0.0
            draft.clipped = False
            draft.too_quiet = False
            draft.too_long = False
            draft.too_short = False
    return recorded_count


def compute_voice_progress(drafts: Sequence[VoiceClipDraft]) -> VoiceProgressSummary:
    """Compute per-category recorded progress (e.g. 'Phonetically Balanced Core: 12/20') and total duration."""
    cat_order: List[str] = []
    cat_labels: Dict[str, str] = {}
    cat_targets: Dict[str, int] = {}
    cat_done: Dict[str, int] = {}
    recorded_total = 0
    total_sec = 0.0

    for draft in drafts:
        key = draft.line.category_key
        if key not in cat_targets:
            cat_order.append(key)
            cat_labels[key] = draft.line.category_label
            cat_targets[key] = 0
            cat_done[key] = 0
        cat_targets[key] += 1
        if draft.recorded:
            cat_done[key] += 1
            recorded_total += 1
            total_sec += draft.duration_sec

    cats = [
        CoverageCategoryProgress(
            key=k,
            label=cat_labels[k],
            current=cat_done[k],
            target=cat_targets[k],
        )
        for k in cat_order
    ]
    return VoiceProgressSummary(
        categories=cats,
        recorded_count=recorded_total,
        total_count=len(drafts),
        total_duration_sec=round(total_sec, 2),
    )


def create_voice_workspace(
    output_dir: Path,
    script_lines: List[str],
    speaker_name: str = "custom_voice",
    categorized_lines: Sequence[VoiceScriptLine] | None = None,
    *,
    protect_recorded: bool = True,
) -> Tuple[Path, int]:
    """Create a ready-to-record voice dataset folder with RECORDING_SCRIPT.txt, metadata.csv, and clip .txt files.

    When `protect_recorded` is True (default), any clip whose `.wav` already exists on disk will NEVER have its
    existing `.txt` transcript overwritten — its existing transcript is preserved in `.txt`, `metadata.csv`,
    and `RECORDING_SCRIPT.txt` so recorded audio and text can never drift out of sync.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = _slugify_voice_prefix(speaker_name)

    lines_to_write: List[VoiceScriptLine]
    if categorized_lines is not None:
        lines_to_write = list(categorized_lines)
    else:
        lines_to_write = [
            VoiceScriptLine(
                index=idx,
                clip_filename=f"{slug}_{idx:03d}.wav",
                category_key="script",
                category_label="Recording Script",
                text=line,
            )
            for idx, line in enumerate(script_lines, start=1)
        ]

    sample_fname = lines_to_write[0].clip_filename if lines_to_write else f"{slug}_001.wav"
    script_doc = [
        f"LoRA Studio Guided Recording Script — Speaker: {speaker_name}",
        "=" * 64,
        "Instructions:",
        "1. Record directly inside LoRA Studio Stage 3, OR record in external software and save WAVs here.",
        f"2. Format: 16 kHz mono 16-bit PCM WAV saved as each matching filename (e.g. {sample_fname}).",
        "3. Matching .txt transcripts and metadata.csv are already created for you — no manual typing required!",
        "",
    ]

    last_cat = ""
    rows = ["file_name,transcription"]
    for item in lines_to_write:
        if item.category_label != last_cat:
            script_doc.append(f"--- {item.category_label} ---")
            last_cat = item.category_label
        wav_path = output_dir / item.clip_filename
        txt_path = wav_path.with_suffix(".txt")
        if protect_recorded and wav_path.is_file() and txt_path.is_file():
            existing_txt = txt_path.read_text(encoding="utf-8").strip()
            effective_text = existing_txt or item.text
        else:
            effective_text = item.text
            write_transcript(wav_path, effective_text)
        cue_part = f"  [{item.delivery_cue}]" if item.delivery_cue else ""
        script_doc.append(f"[{item.index:03d}] {item.clip_filename}{cue_part}")
        script_doc.append(f"     {effective_text}")
        script_doc.append("")
        safe = effective_text.replace('"', '""')
        rows.append(f'{item.clip_filename},"{safe}"')

    script_file = output_dir / "RECORDING_SCRIPT.txt"
    script_file.write_text("\n".join(script_doc), encoding="utf-8")
    meta_csv = output_dir / "metadata.csv"
    meta_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return script_file, len(lines_to_write)


# ---------------------------------------------------------------------------
# Resumable Dataset & Voice Recording Session Persistence
# ---------------------------------------------------------------------------

VOICE_SESSION_FILENAME = "voice_session.json"
BUILDER_SESSION_FILENAME = "builder_session.json"


@dataclass
class VoiceSessionData:
    session_path: Path
    dataset_dir: Path
    blueprint_id: str
    speaker_name: str
    custom_terms: List[str]
    current_index: int
    updated_at: str
    drafts: List[VoiceClipDraft]
    dataset_tier: str = VoiceDatasetTier.BASE.value
    script_pack_id: str = VoiceScriptPack.CLASSIC.value
    include_expressive_tags: bool = True


@dataclass
class ImageSessionData:
    session_path: Path
    dataset_dir: Path
    blueprint_id: str
    subject_name: str
    trigger_word: str
    class_word: str
    current_index: int
    updated_at: str
    drafts: List[PhotoDraft]


@dataclass
class TextSessionData:
    session_path: Path
    output_file: Path
    blueprint_id: str
    topic_domain: str
    persona_or_tone: str
    current_index: int
    updated_at: str
    cards: List[TextExample]


def find_next_unrecorded_index(drafts: Sequence[VoiceClipDraft], start_after: int = -1) -> Optional[int]:
    """Return index of the next unrecorded voice clip after start_after (wrapping around), or None if all recorded."""
    n = len(drafts)
    if n == 0:
        return None
    for offset in range(1, n + 1):
        cand = (start_after + offset) % n
        if not drafts[cand].recorded:
            return cand
    return None


def save_voice_session(
    output_dir: Path,
    *,
    blueprint_id: str,
    speaker_name: str,
    custom_terms: Sequence[str],
    drafts: Sequence[VoiceClipDraft],
    current_index: int = 0,
    dataset_tier: VoiceDatasetTier | str = VoiceDatasetTier.BASE,
    script_pack_id: VoiceScriptPack | str = VoiceScriptPack.CLASSIC,
    include_expressive_tags: Optional[bool] = None,
) -> Path:
    """Save voice recording progress to `<output_dir>/voice_session.json` so sessions can be resumed anytime."""
    output_dir.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now().isoformat(timespec="seconds")
    progress = compute_voice_progress(drafts)
    tier_val = dataset_tier.value if isinstance(dataset_tier, VoiceDatasetTier) else str(dataset_tier or "base")
    if tier_val not in {t.value for t in VoiceDatasetTier}:
        tier_val = VoiceDatasetTier.BASE.value
    pack_val = script_pack_id.value if isinstance(script_pack_id, VoiceScriptPack) else str(script_pack_id or "classic").strip().lower()
    if pack_val not in {p.value for p in VoiceScriptPack}:
        pack_val = VoiceScriptPack.CLASSIC.value
    eff_tags = bool(include_expressive_tags) if include_expressive_tags is not None else (pack_val == VoiceScriptPack.CLASSIC.value)

    serialized_lines: List[Dict[str, Any]] = []
    for d in drafts:
        serialized_lines.append(
            {
                "index": d.line.index,
                "clip_filename": d.line.clip_filename,
                "category_key": d.line.category_key,
                "category_label": d.line.category_label,
                "text": d.line.text,
                "delivery_cue": d.line.delivery_cue,
                "recorded": bool(d.recorded),
                "duration_sec": round(float(d.duration_sec), 2),
                "sample_rate": int(d.sample_rate or 16000),
                "raw_rms_dbfs": round(float(d.raw_rms_dbfs), 1),
                "raw_peak_dbfs": round(float(d.raw_peak_dbfs), 1),
                "rms_dbfs": round(float(d.rms_dbfs), 1),
                "peak_dbfs": round(float(d.peak_dbfs), 1),
                "clipped": bool(d.clipped),
                "too_quiet": bool(d.too_quiet),
                "too_long": bool(d.too_long),
                "too_short": bool(d.too_short),
                "warnings": list(d.warnings),
                "updated_at": d.updated_at,
            }
        )

    payload = {
        "schema_version": 1,
        "modality": Modality.VOICE.value,
        "blueprint_id": blueprint_id,
        "dataset_tier": tier_val,
        "script_pack_id": pack_val,
        "include_expressive_tags": eff_tags,
        "speaker_name": speaker_name,
        "custom_terms": [t.strip() for t in custom_terms if t.strip()],
        "current_index": max(0, min(len(drafts) - 1, int(current_index))) if drafts else 0,
        "updated_at": now_iso,
        "recorded_count": progress.recorded_count,
        "total_count": progress.total_count,
        "total_duration_sec": progress.total_duration_sec,
        "script_lines": serialized_lines,
    }
    session_file = output_dir / VOICE_SESSION_FILENAME
    atomic_write_json(session_file, payload, indent=2, keep_backup=True)
    return session_file


def load_voice_session(path_or_dir: Path, max_duration_sec: float = 15.0) -> Optional[VoiceSessionData]:
    """Load `<folder>/voice_session.json` and reconcile per-clip recorded state and transcripts with disk.

    Whenever both a clip's `.wav` and `.txt` exist on disk, the `.txt` file on disk is treated as the
    source of truth for that recorded clip's transcript so `voice_session.json` and `.txt` can never drift.
    """
    target = Path(path_or_dir)
    session_file = target / VOICE_SESSION_FILENAME if target.is_dir() else target
    if not session_file.is_file():
        return None
    try:
        raw = json.loads(session_file.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("script_lines"), list):
            return None
    except Exception:
        return None

    dataset_dir = session_file.parent
    drafts: List[VoiceClipDraft] = []
    for pos, entry in enumerate(raw["script_lines"], start=1):
        if not isinstance(entry, dict):
            continue
        clip_fname = str(entry.get("clip_filename") or f"clip_{pos:03d}.wav")
        cat_key = str(entry.get("category_key") or "phonetic_core")
        raw_cue = str(entry.get("delivery_cue") or "").strip()
        if not raw_cue:
            raw_cue = BASE_CATEGORY_DELIVERY_CUES.get(cat_key, "Podcast Anchor — warm & natural")
        wav_path = dataset_dir / clip_fname
        txt_path = wav_path.with_suffix(".txt")
        text_val = str(entry.get("text") or "")
        if wav_path.is_file() and txt_path.is_file():
            try:
                disk_txt = txt_path.read_text(encoding="utf-8").strip()
                if disk_txt:
                    text_val = disk_txt
            except Exception:
                pass
        line = VoiceScriptLine(
            index=int(entry.get("index", pos)),
            clip_filename=clip_fname,
            category_key=cat_key,
            category_label=str(entry.get("category_label") or "Phonetically Balanced Core"),
            text=text_val,
            delivery_cue=raw_cue,
        )
        draft = VoiceClipDraft(
            line=line,
            wav_path=wav_path,
            recorded=bool(entry.get("recorded", False)),
            duration_sec=float(entry.get("duration_sec", 0.0) or 0.0),
            sample_rate=int(entry.get("sample_rate", 16000) or 16000),
            raw_rms_dbfs=float(entry.get("raw_rms_dbfs", -96.0)),
            raw_peak_dbfs=float(entry.get("raw_peak_dbfs", -96.0)),
            rms_dbfs=float(entry.get("rms_dbfs", -96.0)),
            peak_dbfs=float(entry.get("peak_dbfs", -96.0)),
            clipped=bool(entry.get("clipped", False)),
            too_quiet=bool(entry.get("too_quiet", False)),
            too_long=bool(entry.get("too_long", False)),
            too_short=bool(entry.get("too_short", False)),
            updated_at=str(entry.get("updated_at") or ""),
        )

        # Reconcile with disk: detect externally dropped WAVs or missing/deleted WAVs
        if wav_path.is_file():
            if not draft.recorded or draft.duration_sec <= 0:
                metrics = inspect_voice_clip_wav(wav_path, max_duration_sec=max_duration_sec)
                if metrics is not None and metrics.duration_sec > 0:
                    apply_metrics_to_voice_draft(draft, metrics, timestamp=draft.updated_at or "")
        else:
            draft.recorded = False
            draft.duration_sec = 0.0
            draft.clipped = False
            draft.too_quiet = False
            draft.too_long = False
            draft.too_short = False

        drafts.append(draft)

    if not drafts:
        return None

    bp_id = str(raw.get("blueprint_id") or "voice_tts")
    if bp_id not in GOAL_BLUEPRINTS:
        bp_id = "voice_tts"
    cur_idx = max(0, min(len(drafts) - 1, int(raw.get("current_index", 0) or 0)))
    raw_tier = str(raw.get("dataset_tier") or VoiceDatasetTier.BASE.value).strip().lower()
    if raw_tier not in {t.value for t in VoiceDatasetTier}:
        raw_tier = VoiceDatasetTier.BASE.value
    # Legacy sessions without script_pack_id default safely to "classic" + include_expressive_tags=True
    raw_pack = str(raw.get("script_pack_id") or VoiceScriptPack.CLASSIC.value).strip().lower()
    if raw_pack not in {p.value for p in VoiceScriptPack}:
        raw_pack = VoiceScriptPack.CLASSIC.value
    raw_inc_tags = raw.get("include_expressive_tags")
    if isinstance(raw_inc_tags, bool):
        eff_inc_tags = raw_inc_tags
    else:
        eff_inc_tags = raw_pack == VoiceScriptPack.CLASSIC.value
    return VoiceSessionData(
        session_path=session_file,
        dataset_dir=dataset_dir,
        blueprint_id=bp_id,
        speaker_name=str(raw.get("speaker_name") or "clip"),
        custom_terms=[str(t) for t in raw.get("custom_terms", []) if str(t).strip()],
        current_index=cur_idx,
        updated_at=str(raw.get("updated_at") or ""),
        drafts=drafts,
        dataset_tier=raw_tier,
        script_pack_id=raw_pack,
        include_expressive_tags=eff_inc_tags,
    )


def trim_unrecorded_voice_drafts(
    drafts: Sequence[VoiceClipDraft],
    desired_total: int,
) -> Tuple[List[VoiceClipDraft], int]:
    """Non-destructively trim ONLY unrecorded lines beyond `desired_total` when stepping down to a smaller tier.

    Guarantees:
      - NEVER drops or hides any draft whose `.recorded` is True or whose `.wav` file exists on disk.
      - NEVER deletes any `.wav` or `.txt` file on disk.
      - Preserves exact ordering of all kept drafts.

    Returns (kept_drafts, hidden_unrecorded_count).
    """
    target = max(1, int(desired_total))
    if len(drafts) <= target:
        return (list(drafts), 0)

    kept: List[VoiceClipDraft] = []
    hidden = 0
    for idx, draft in enumerate(drafts):
        is_rec = bool(draft.recorded) or draft.wav_path.is_file()
        if idx < target or is_rec:
            kept.append(draft)
        else:
            hidden += 1
    return (kept, hidden)


def replace_unrecorded_tagged_voice_drafts(
    drafts: Sequence[VoiceClipDraft],
    *,
    tier: VoiceDatasetTier | str = VoiceDatasetTier.PRO,
    script_pack_id: VoiceScriptPack | str = VoiceScriptPack.CLASSIC,
    custom_terms: Optional[Sequence[str]] = None,
    filename_prefix: str = "clip",
    write_disk: bool = False,
) -> List[VoiceClipDraft]:
    """Replace inline `<tag>` lines on UNRECORDED drafts with clean tag-free lines when expressive tags are OFF.

    Guarantees:
      - NEVER alters any recorded clip (`d.recorded` or `d.wav_path.is_file()`).
      - Preserves each unrecorded draft's exact `index`, `clip_filename`, and `wav_path`.
      - When `write_disk=True`, updates the unrecorded `.txt` on disk to match (never touching recorded `.txt` files).
    """
    out = list(drafts)
    tagged_positions = [
        i
        for i, d in enumerate(out)
        if not d.recorded and not d.wav_path.is_file() and has_inline_expressive_tags(d.line.text)
    ]
    if not tagged_positions:
        return out

    excl_texts = [d.line.text for d in out if d.line.text.strip()]
    t_enum = VoiceDatasetTier(tier) if isinstance(tier, str) else tier
    # Use PRO pool if needed so replacements always find plenty of clean non-tagged lines
    gen_tier = VoiceDatasetTier.PRO if t_enum == VoiceDatasetTier.BASE else t_enum
    replacements = generate_tiered_voice_script(
        gen_tier,
        num_lines=len(tagged_positions),
        custom_terms=list(custom_terms) if custom_terms else None,
        filename_prefix=filename_prefix,
        exclude_texts=excl_texts,
        script_pack_id=script_pack_id,
        include_expressive_tags=False,
    )

    for rep_idx, pos in enumerate(tagged_positions):
        old_d = out[pos]
        if rep_idx < len(replacements) and not has_inline_expressive_tags(replacements[rep_idx].text):
            rep = replacements[rep_idx]
            new_line = VoiceScriptLine(
                index=old_d.line.index,
                clip_filename=old_d.line.clip_filename,
                category_key=rep.category_key,
                category_label=rep.category_label,
                text=rep.text,
                delivery_cue=rep.delivery_cue,
            )
        else:
            cleaned = re.sub(r"\s{2,}", " ", INLINE_EXPRESSIVE_TAG_RE.sub("", old_d.line.text)).strip()
            new_line = VoiceScriptLine(
                index=old_d.line.index,
                clip_filename=old_d.line.clip_filename,
                category_key=old_d.line.category_key,
                category_label=old_d.line.category_label,
                text=cleaned,
                delivery_cue=old_d.line.delivery_cue,
            )
        out[pos] = VoiceClipDraft(line=new_line, wav_path=old_d.wav_path)
        if write_disk and not old_d.wav_path.is_file():
            write_transcript(old_d.wav_path, new_line.text)
    return out


def upgrade_voice_workspace_tier(
    output_dir: Path,
    target_tier: VoiceDatasetTier | str,
    *,
    target_total_lines: Optional[int] = None,
    existing_drafts: Optional[Sequence[VoiceClipDraft]] = None,
    speaker_name: str = "clip",
    custom_terms: Optional[Sequence[str]] = None,
    blueprint_id: str = "voice_tts",
    script_pack_id: Optional[VoiceScriptPack | str] = None,
    include_expressive_tags: Optional[bool] = None,
) -> Tuple[List[VoiceClipDraft], int]:
    """Adjust an existing voice folder to Base, Medium, or Pro without ever deleting or overwriting recorded clips.

    - Stepping UP (e.g. Base -> Medium -> Pro): preserves all existing clips untouched and appends new tier lines
      (reusing existing on-disk `.txt` files for those clip numbers if they were created during an earlier build).
    - Stepping DOWN (e.g. Pro -> Medium or Base): non-destructively hides ONLY unrecorded lines beyond the lower
      tier's target, keeping 100% of recorded takes safe on disk and in the active list.

    Returns (combined_drafts, added_line_count).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    t_enum = VoiceDatasetTier(target_tier) if isinstance(target_tier, str) else target_tier
    spec = get_voice_tier_spec(t_enum)
    loaded_sess = load_voice_session(output_dir)
    eff_pack = (
        VoiceScriptPack(script_pack_id)
        if isinstance(script_pack_id, str)
        else (
            script_pack_id
            if script_pack_id is not None
            else VoiceScriptPack(loaded_sess.script_pack_id if loaded_sess is not None else VoiceScriptPack.CLASSIC.value)
        )
    )
    eff_tags = (
        bool(include_expressive_tags)
        if include_expressive_tags is not None
        else (loaded_sess.include_expressive_tags if loaded_sess is not None else (eff_pack == VoiceScriptPack.CLASSIC))
    )
    max_cap = 1000 if eff_pack == VoiceScriptPack.EVERYDAY_EASY else max(spec.max_clips, 1000)
    desired_total = int(target_total_lines) if target_total_lines is not None else spec.default_clips
    desired_total = max(1, min(max_cap, desired_total))

    base_drafts: List[VoiceClipDraft] = []
    detected_prefix = pack_voice_filename_prefix(speaker_name, eff_pack)
    if existing_drafts is not None and len(existing_drafts) > 0:
        base_drafts = list(existing_drafts)
    else:
        loaded = loaded_sess
        if loaded is not None:
            base_drafts = list(loaded.drafts)
            if not speaker_name or speaker_name == "clip":
                speaker_name = loaded.speaker_name
            detected_prefix = _slugify_voice_prefix(speaker_name)
        else:
            meta_csv = output_dir / "metadata.csv"
            discovered_entries: List[Tuple[str, str]] = []
            if meta_csv.is_file():
                import csv

                try:
                    with meta_csv.open("r", encoding="utf-8", newline="") as fh:
                        reader = csv.reader(fh)
                        for row_idx, row in enumerate(reader):
                            if not row:
                                continue
                            fname = row[0].strip()
                            if row_idx == 0 and fname.lower() in ("file_name", "filename", "audio"):
                                continue
                            tx = row[1].strip() if len(row) > 1 else ""
                            # Prefer existing .txt on disk if user edited it
                            txt_p = (output_dir / fname).with_suffix(".txt")
                            if txt_p.is_file():
                                tx = txt_p.read_text(encoding="utf-8").strip() or tx
                            discovered_entries.append((fname, tx))
                except Exception:
                    discovered_entries = []

            if not discovered_entries:
                for wf in sorted(output_dir.glob("*.wav")):
                    txt_p = wf.with_suffix(".txt")
                    tx = txt_p.read_text(encoding="utf-8").strip() if txt_p.is_file() else ""
                    discovered_entries.append((wf.name, tx))

            for idx, (fname, tx) in enumerate(discovered_entries, start=1):
                wf = output_dir / fname
                m_idx = re.search(r"(\d+)$", wf.stem)
                clip_idx = int(m_idx.group(1)) if m_idx else idx
                line = VoiceScriptLine(
                    index=clip_idx,
                    clip_filename=fname,
                    category_key="existing",
                    category_label="Existing Clips",
                    text=tx,
                    delivery_cue="Existing recorded clip",
                )
                d = VoiceClipDraft(line=line, wav_path=wf)
                if wf.is_file():
                    metrics = inspect_voice_clip_wav(wf)
                    if metrics is not None and metrics.duration_sec > 0:
                        apply_metrics_to_voice_draft(d, metrics)
                base_drafts.append(d)

    # Non-destructive step-down: trim ONLY unrecorded lines beyond desired_total (never dropping recorded clips!)
    if desired_total < len(base_drafts):
        base_drafts, _hidden_unrec = trim_unrecorded_voice_drafts(base_drafts, desired_total)

    if base_drafts:
        m_pre = re.match(r"^(.+?)_\d+\.wav$", base_drafts[0].line.clip_filename, re.IGNORECASE)
        if m_pre:
            detected_prefix = m_pre.group(1)

    # If expressive tags are OFF, clean any UNRECORDED base drafts that still carry <gasp>/<laugh>/<sigh> tags
    if not eff_tags and base_drafts:
        base_drafts = replace_unrecorded_tagged_voice_drafts(
            base_drafts,
            tier=t_enum,
            script_pack_id=eff_pack,
            custom_terms=custom_terms,
            filename_prefix=detected_prefix,
            write_disk=True,
        )

    existing_indices: List[int] = [d.line.index for d in base_drafts]
    for d in base_drafts:
        m_num = re.search(r"(\d+)\.wav$", d.line.clip_filename, re.IGNORECASE)
        if m_num:
            existing_indices.append(int(m_num.group(1)))
    start_index = (max(existing_indices) + 1) if existing_indices else 1

    existing_texts = [d.line.text for d in base_drafts if d.line.text.strip()]
    existing_texts_lower = {t.strip().lower() for t in existing_texts}
    existing_fnames = {d.line.clip_filename.lower() for d in base_drafts}
    needed = max(0, desired_total - len(base_drafts))

    new_lines: List[VoiceScriptLine] = []
    if needed > 0:
        cand_lines = generate_tiered_voice_script(
            t_enum,
            num_lines=needed,
            custom_terms=list(custom_terms) if custom_terms else None,
            filename_prefix=detected_prefix,
            start_index=start_index,
            exclude_texts=existing_texts,
            script_pack_id=eff_pack,
            include_expressive_tags=eff_tags,
        )
        next_idx = start_index
        for ln in cand_lines:
            fname = ln.clip_filename
            while fname.lower() in existing_fnames or (output_dir / fname).exists():
                next_idx += 1
                fname = f"{detected_prefix}_{next_idx:03d}.wav"
            existing_fnames.add(fname.lower())

            # If an earlier higher-tier build already created this unrecorded .txt on disk,
            # reuse its exact text so switching Pro -> Base -> Pro is 100% lossless and consistent —
            # EXCEPT when expressive tags are OFF and that unrecorded .txt contains an inline <tag>!
            eff_text = ln.text
            txt_path = (output_dir / fname).with_suffix(".txt")
            if txt_path.is_file():
                try:
                    disk_txt = txt_path.read_text(encoding="utf-8").strip()
                    if (
                        disk_txt
                        and disk_txt.lower() not in existing_texts_lower
                        and (eff_tags or not has_inline_expressive_tags(disk_txt))
                    ):
                        eff_text = disk_txt
                except Exception:
                    pass
            existing_texts_lower.add(eff_text.strip().lower())

            new_lines.append(
                VoiceScriptLine(
                    index=next_idx,
                    clip_filename=fname,
                    category_key=ln.category_key,
                    category_label=ln.category_label,
                    text=eff_text,
                    delivery_cue=ln.delivery_cue,
                )
            )
            next_idx += 1

    new_drafts: List[VoiceClipDraft] = []
    for ln in new_lines:
        wav_p = output_dir / ln.clip_filename
        txt_path = wav_p.with_suffix(".txt")
        if not txt_path.exists():
            write_transcript(wav_p, ln.text)
        elif not wav_p.is_file():
            # Keep unrecorded .txt synced if we had to pick a non-duplicate line
            if txt_path.read_text(encoding="utf-8").strip() != ln.text:
                write_transcript(wav_p, ln.text)
        new_drafts.append(VoiceClipDraft(line=ln, wav_path=wav_p))

    combined = base_drafts + new_drafts

    all_lines = [d.line for d in combined]
    script_doc = [
        f"LoRA Studio Guided Recording Script — Speaker: {speaker_name} ({spec.title})",
        "=" * 72,
        f"Total lines: {len(all_lines)} | Tier: {spec.title} | Multi-session auto-save enabled",
        "",
    ]
    rows = ["file_name,transcription"]
    last_cat = ""
    for item in all_lines:
        if item.category_label != last_cat:
            script_doc.append(f"--- {item.category_label} ---")
            last_cat = item.category_label
        cue_part = f"  [{item.delivery_cue}]" if item.delivery_cue else ""
        script_doc.append(f"[{item.index:03d}] {item.clip_filename}{cue_part}")
        script_doc.append(f"     {item.text}")
        script_doc.append("")
        safe = item.text.replace('"', '""')
        rows.append(f'{item.clip_filename},"{safe}"')

    (output_dir / "RECORDING_SCRIPT.txt").write_text("\n".join(script_doc), encoding="utf-8")
    (output_dir / "metadata.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    first_new_idx = len(base_drafts) if new_drafts else (find_next_unrecorded_index(combined) or 0)
    save_voice_session(
        output_dir,
        blueprint_id=blueprint_id,
        speaker_name=speaker_name,
        custom_terms=custom_terms or [],
        drafts=combined,
        current_index=first_new_idx,
        dataset_tier=t_enum,
        script_pack_id=eff_pack,
        include_expressive_tags=eff_tags,
    )
    return combined, len(new_drafts)


def detect_voice_folder_pack(folder: Path) -> Optional[VoiceScriptPack]:
    """Detect which script pack a voice folder belongs to from `voice_session.json` or recorded clip filenames.

    Returns None when the folder does not exist or has neither a session file nor any `.wav` clips.
    """
    if not folder or not folder.is_dir():
        return None
    sess = load_voice_session(folder)
    if sess is not None:
        try:
            return VoiceScriptPack(sess.script_pack_id)
        except Exception:
            return VoiceScriptPack.CLASSIC
    wavs = sorted(folder.glob("*.wav"))
    if not wavs:
        return None
    if all("_easy_" in w.name.lower() for w in wavs):
        return VoiceScriptPack.EVERYDAY_EASY
    if folder.name.lower().endswith("_easy"):
        return VoiceScriptPack.EVERYDAY_EASY
    return VoiceScriptPack.CLASSIC


def suggest_voice_dataset_dir(
    base_name: str,
    script_pack_id: VoiceScriptPack | str,
    current_dir: Optional[Path] = None,
) -> Path:
    """Suggest a clean dataset folder path for a chosen script pack without clobbering existing recordings.

    Rules:
      1. If `current_dir` already exists and belongs to `script_pack_id`, keep `current_dir`.
      2. If the base folder (`<parent>/<base_slug>`) already belongs to `script_pack_id`, return it (allows
         switching Classic -> Easy -> Classic to return cleanly to the original Classic folder!).
      3. If the pack sibling (`<parent>/<base_slug>_<suffix>`) already belongs to `script_pack_id`, return it.
      4. If the base folder (or `current_dir`) has recorded `.wav` clips from a DIFFERENT pack, return the
         clean sibling folder (`<base_slug>_easy` or `<base_slug>_classic`) so existing takes stay untouched.
      5. Otherwise (no conflicting recordings yet), return the clean base folder `<parent>/<base_slug>`.
    """
    pack = VoiceScriptPack(script_pack_id) if isinstance(script_pack_id, str) else script_pack_id
    spec = get_voice_script_pack_spec(pack)

    # Prefer deriving base_slug from current_dir's folder name so custom folder names stay symmetric across switches
    raw_name = (current_dir.name if (current_dir is not None and current_dir.name) else "") or base_name or "MyVoice"
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_name.strip()).strip("_") or "MyVoice"
    base_slug = re.sub(r"_(?:easy|classic)$", "", slug, flags=re.IGNORECASE) or slug
    parent = current_dir.parent if current_dir is not None and current_dir.parent else default_datasets_dir()

    plain_dir = parent / base_slug
    sibling_dir = parent / f"{base_slug}_{spec.folder_suffix}"

    # 1. Current folder already matches this pack
    if current_dir is not None and detect_voice_folder_pack(current_dir) == pack:
        return current_dir

    # 2. Base folder already belongs to this pack -> switch cleanly back to it!
    plain_pack = detect_voice_folder_pack(plain_dir)
    if plain_pack == pack:
        return plain_dir

    # 3. Sibling folder already belongs to this pack -> resume it!
    if detect_voice_folder_pack(sibling_dir) == pack:
        return sibling_dir

    # 4. Protect existing recorded clips from a DIFFERENT pack by using sibling folder
    if plain_pack is not None and plain_pack != pack:
        return sibling_dir
    if current_dir is not None:
        cur_pack = detect_voice_folder_pack(current_dir)
        if cur_pack is not None and cur_pack != pack:
            return sibling_dir

    # 5. Brand-new unused folders -> clean base path
    return plain_dir


_ABBREV_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|Inc|Ltd|No|Fig|a\.m|p\.m|U\.S)\.$", re.IGNORECASE)


def split_custom_script_into_lines(
    raw_text: str,
    *,
    min_words: int = 10,
    max_words: int = 18,
) -> List[str]:
    """Split any article, story, or public-domain book excerpt into clean 10-18 word teleprompter lines.

    - Merges soft line wraps within paragraphs while respecting blank-line paragraph breaks.
    - Splits into natural sentences (preserving abbreviations like Mr., Dr., a.m., p.m.).
    - Combines tiny consecutive sentences (< min_words) when they fit comfortably under max_words.
    - Splits long sentences (> max_words) at natural clause boundaries (semicolons, em-dashes, commas)
      before falling back to balanced word-boundary splits.
    """
    if not raw_text or not raw_text.strip():
        return []

    cleaned = (
        raw_text.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u2013", "—")
    )

    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n+", cleaned) if p.strip()]

    def _split_sentences(para: str) -> List[str]:
        tokens = para.split(" ")
        sents: List[str] = []
        buf: List[str] = []
        for tok in tokens:
            if not tok:
                continue
            buf.append(tok)
            stripped = tok.rstrip('"\')]}')
            if stripped and stripped[-1] in ".!?" and not _ABBREV_RE.search(stripped):
                sents.append(" ".join(buf).strip())
                buf = []
        if buf:
            sents.append(" ".join(buf).strip())
        return sents

    def _split_long_sentence(sent: str) -> List[str]:
        words = sent.split()
        if len(words) <= max_words:
            return [sent]

        # Try splitting cleanly along clause punctuation (; — : ,) first
        clauses = [c.strip() for c in re.split(r"(?<=[;—:,])\s+", sent) if c.strip()]
        chunks: List[str] = []
        cur: List[str] = []
        cur_wc = 0
        for clause in clauses:
            c_words = clause.split()
            if len(c_words) > max_words:
                if cur:
                    chunks.append(" ".join(cur).strip())
                    cur, cur_wc = [], 0
                # Balanced word-boundary split for an unpunctuated long clause
                n_parts = max(2, (len(c_words) + max_words - 1) // max_words)
                part_len = (len(c_words) + n_parts - 1) // n_parts
                for i in range(0, len(c_words), part_len):
                    chunks.append(" ".join(c_words[i : i + part_len]).strip())
                continue
            if cur and cur_wc + len(c_words) > max_words:
                chunks.append(" ".join(cur).strip())
                cur = [clause]
                cur_wc = len(c_words)
            else:
                cur.append(clause)
                cur_wc += len(c_words)
        if cur:
            chunks.append(" ".join(cur).strip())

        # Rebalance a tiny trailing orphan (< 6 words) with the previous chunk when safe
        if len(chunks) >= 2 and len(chunks[-1].split()) < 6:
            merged_words = (chunks[-2] + " " + chunks[-1]).split()
            if len(merged_words) <= max_words + 2:
                chunks[-2] = " ".join(merged_words)
                chunks.pop()
            else:
                mid = len(merged_words) // 2
                chunks[-2] = " ".join(merged_words[:mid])
                chunks[-1] = " ".join(merged_words[mid:])
        return chunks

    raw_lines: List[str] = []
    for para in paragraphs:
        sents = _split_sentences(para)
        merged_buf = ""
        for sent in sents:
            wc = len(sent.split())
            if wc > max_words:
                if merged_buf:
                    raw_lines.append(merged_buf)
                    merged_buf = ""
                raw_lines.extend(_split_long_sentence(sent))
                continue
            if merged_buf:
                comb_wc = len(merged_buf.split()) + wc
                if len(merged_buf.split()) < min_words and comb_wc <= max_words:
                    merged_buf = f"{merged_buf} {sent}"
                else:
                    raw_lines.append(merged_buf)
                    merged_buf = sent
            else:
                merged_buf = sent
        if merged_buf:
            raw_lines.append(merged_buf)

    out: List[str] = []
    seen: set[str] = set()
    for line in raw_lines:
        clean_line = re.sub(r"\s+", " ", line).strip()
        if len(clean_line.split()) < 4:
            continue
        key = clean_line.lower()
        if key not in seen:
            seen.add(key)
            out.append(clean_line)
    return out


def _write_voice_workspace_index_files(
    output_dir: Path,
    drafts: Sequence[VoiceClipDraft],
    *,
    speaker_name: str,
    tier_title: str,
) -> None:
    """Write RECORDING_SCRIPT.txt and metadata.csv for `drafts` without modifying any existing `.wav` files."""
    all_lines = [d.line for d in drafts]
    script_doc = [
        f"LoRA Studio Guided Recording Script — Speaker: {speaker_name} ({tier_title})",
        "=" * 72,
        f"Total lines: {len(all_lines)} | Tier: {tier_title} | Multi-session auto-save enabled",
        "",
    ]
    rows = ["file_name,transcription"]
    last_cat = ""
    for item in all_lines:
        if item.category_label != last_cat:
            script_doc.append(f"--- {item.category_label} ---")
            last_cat = item.category_label
        cue_part = f"  [{item.delivery_cue}]" if item.delivery_cue else ""
        script_doc.append(f"[{item.index:03d}] {item.clip_filename}{cue_part}")
        script_doc.append(f"     {item.text}")
        script_doc.append("")
        safe = item.text.replace('"', '""')
        rows.append(f'{item.clip_filename},"{safe}"')

    (output_dir / "RECORDING_SCRIPT.txt").write_text("\n".join(script_doc), encoding="utf-8")
    (output_dir / "metadata.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def append_custom_script_lines(
    output_dir: Path,
    custom_lines: Sequence[str],
    *,
    speaker_name: str = "clip",
    custom_terms: Optional[Sequence[str]] = None,
    blueprint_id: str = "voice_tts",
    dataset_tier: VoiceDatasetTier | str = VoiceDatasetTier.PRO,
) -> Tuple[List[VoiceClipDraft], int]:
    """Append custom teleprompter lines after all existing clips without ever modifying existing recordings.

    Returns (combined_drafts, added_count).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    t_enum = VoiceDatasetTier(dataset_tier) if isinstance(dataset_tier, str) else dataset_tier
    spec = get_voice_tier_spec(t_enum)

    loaded = load_voice_session(output_dir)
    base_drafts: List[VoiceClipDraft] = list(loaded.drafts) if loaded is not None else []
    if loaded is not None and (not speaker_name or speaker_name == "clip"):
        speaker_name = loaded.speaker_name

    detected_prefix = _slugify_voice_prefix(speaker_name)
    if base_drafts:
        m_pre = re.match(r"^(.+?)_\d+\.wav$", base_drafts[0].line.clip_filename, re.IGNORECASE)
        if m_pre:
            detected_prefix = m_pre.group(1)

    existing_indices = [d.line.index for d in base_drafts]
    for d in base_drafts:
        m_num = re.search(r"(\d+)\.wav$", d.line.clip_filename, re.IGNORECASE)
        if m_num:
            existing_indices.append(int(m_num.group(1)))
    next_idx = (max(existing_indices) + 1) if existing_indices else 1

    existing_texts_lower = {d.line.text.strip().lower() for d in base_drafts if d.line.text.strip()}
    existing_fnames = {d.line.clip_filename.lower() for d in base_drafts}

    new_drafts: List[VoiceClipDraft] = []
    for raw_line in custom_lines:
        txt = re.sub(r"\s+", " ", str(raw_line)).strip()
        if not txt or txt.lower() in existing_texts_lower:
            continue
        existing_texts_lower.add(txt.lower())
        fname = f"{detected_prefix}_{next_idx:03d}.wav"
        while fname.lower() in existing_fnames or (output_dir / fname).exists():
            next_idx += 1
            fname = f"{detected_prefix}_{next_idx:03d}.wav"
        existing_fnames.add(fname.lower())

        wav_p = output_dir / fname
        write_transcript(wav_p, txt)
        ln = VoiceScriptLine(
            index=next_idx,
            clip_filename=fname,
            category_key="custom_script",
            category_label="Imported Custom Script",
            text=txt,
            delivery_cue="Natural Storytelling — smooth & conversational",
        )
        new_drafts.append(VoiceClipDraft(line=ln, wav_path=wav_p))
        next_idx += 1

    combined = base_drafts + new_drafts
    _write_voice_workspace_index_files(
        output_dir,
        combined,
        speaker_name=speaker_name,
        tier_title=spec.title,
    )
    jump_idx = len(base_drafts) if new_drafts else (find_next_unrecorded_index(combined) or 0)
    save_voice_session(
        output_dir,
        blueprint_id=blueprint_id,
        speaker_name=speaker_name,
        custom_terms=custom_terms if custom_terms is not None else (loaded.custom_terms if loaded else []),
        drafts=combined,
        current_index=jump_idx,
        dataset_tier=t_enum,
    )
    return combined, len(new_drafts)


def refresh_unrecorded_voice_lines(
    output_dir: Path,
    target_total_lines: int = 1000,
    *,
    dataset_tier: VoiceDatasetTier | str = VoiceDatasetTier.PRO,
    speaker_name: str = "clip",
    custom_terms: Optional[Sequence[str]] = None,
    blueprint_id: str = "voice_tts",
) -> Tuple[List[VoiceClipDraft], int, int]:
    """Replace ONLY unrecorded lines after recorded clips with fresh, natural tier lines — NEVER altering recorded takes.

    Guarantees:
      - Every clip whose `.wav` exists on disk is kept 100% byte-for-byte untouched (both `.wav` and `.txt`).
      - Only unrecorded slots (no `.wav` on disk) are replaced/extended up to `target_total_lines`.
      - Returns `(combined_drafts, preserved_recorded_count, refreshed_unrecorded_count)`.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    t_enum = VoiceDatasetTier(dataset_tier) if isinstance(dataset_tier, str) else dataset_tier
    spec = get_voice_tier_spec(t_enum)
    desired_total = max(1, min(spec.max_clips, int(target_total_lines)))

    loaded = load_voice_session(output_dir)
    if loaded is not None:
        if not speaker_name or speaker_name == "clip":
            speaker_name = loaded.speaker_name
        recorded_drafts = [d for d in loaded.drafts if d.wav_path.is_file()]
    else:
        recorded_drafts = []
        for idx, wf in enumerate(sorted(output_dir.glob("*.wav")), start=1):
            txt_p = wf.with_suffix(".txt")
            tx = txt_p.read_text(encoding="utf-8").strip() if txt_p.is_file() else ""
            m_idx = re.search(r"(\d+)$", wf.stem)
            clip_idx = int(m_idx.group(1)) if m_idx else idx
            d = VoiceClipDraft(
                line=VoiceScriptLine(
                    index=clip_idx,
                    clip_filename=wf.name,
                    category_key="existing",
                    category_label="Existing Clips",
                    text=tx,
                    delivery_cue="Existing recorded clip",
                ),
                wav_path=wf,
            )
            metrics = inspect_voice_clip_wav(wf)
            if metrics is not None and metrics.duration_sec > 0:
                apply_metrics_to_voice_draft(d, metrics)
            recorded_drafts.append(d)

    detected_prefix = _slugify_voice_prefix(speaker_name)
    if recorded_drafts:
        m_pre = re.match(r"^(.+?)_\d+\.wav$", recorded_drafts[0].line.clip_filename, re.IGNORECASE)
        if m_pre:
            detected_prefix = m_pre.group(1)

    rec_indices = [d.line.index for d in recorded_drafts]
    for d in recorded_drafts:
        m_num = re.search(r"(\d+)\.wav$", d.line.clip_filename, re.IGNORECASE)
        if m_num:
            rec_indices.append(int(m_num.group(1)))
    start_index = (max(rec_indices) + 1) if rec_indices else 1

    rec_texts = [d.line.text for d in recorded_drafts if d.line.text.strip()]
    rec_fnames = {d.line.clip_filename.lower() for d in recorded_drafts}
    needed = max(0, desired_total - len(recorded_drafts))

    new_drafts: List[VoiceClipDraft] = []
    if needed > 0:
        fresh_lines = generate_tiered_voice_script(
            t_enum,
            num_lines=needed,
            custom_terms=list(custom_terms) if custom_terms else None,
            filename_prefix=detected_prefix,
            start_index=start_index,
            exclude_texts=rec_texts,
        )
        next_idx = start_index
        for ln in fresh_lines:
            fname = f"{detected_prefix}_{next_idx:03d}.wav"
            while fname.lower() in rec_fnames or (output_dir / fname).is_file():
                next_idx += 1
                fname = f"{detected_prefix}_{next_idx:03d}.wav"
            rec_fnames.add(fname.lower())
            wav_p = output_dir / fname
            # Strict safety double-check: NEVER write .txt if a .wav exists for that clip!
            assert not wav_p.is_file(), f"Refusing to overwrite transcript for recorded clip {wav_p}"
            write_transcript(wav_p, ln.text)
            new_drafts.append(
                VoiceClipDraft(
                    line=VoiceScriptLine(
                        index=next_idx,
                        clip_filename=fname,
                        category_key=ln.category_key,
                        category_label=ln.category_label,
                        text=ln.text,
                        delivery_cue=ln.delivery_cue,
                    ),
                    wav_path=wav_p,
                )
            )
            next_idx += 1

    combined = recorded_drafts + new_drafts
    _write_voice_workspace_index_files(
        output_dir,
        combined,
        speaker_name=speaker_name,
        tier_title=spec.title,
    )
    resume_idx = len(recorded_drafts) if new_drafts else max(0, len(combined) - 1)
    save_voice_session(
        output_dir,
        blueprint_id=blueprint_id,
        speaker_name=speaker_name,
        custom_terms=custom_terms if custom_terms is not None else (loaded.custom_terms if loaded else []),
        drafts=combined,
        current_index=resume_idx,
        dataset_tier=t_enum,
    )
    return combined, len(recorded_drafts), len(new_drafts)


def save_image_builder_session(
    output_dir: Path,
    *,
    blueprint_id: str,
    subject_name: str,
    trigger_word: str,
    class_word: str,
    drafts: Sequence[PhotoDraft],
    current_index: int = 0,
) -> Path:
    """Save Image Per-Photo Coach progress to `<output_dir>/builder_session.json`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now().isoformat(timespec="seconds")
    included = [d for d in drafts if d.include]
    tagged_count = sum(1 for d in included if d.shot_category or d.caption_edited)

    photos_payload = [
        {
            "source_path": str(d.source_path),
            "include": bool(d.include),
            "shot_category": d.shot_category,
            "crop_align": d.crop_align,
            "selected_tags": list(d.selected_tags),
            "caption": d.caption,
            "caption_edited": bool(d.caption_edited),
        }
        for d in drafts
    ]

    payload = {
        "schema_version": 1,
        "modality": Modality.IMAGE.value,
        "blueprint_id": blueprint_id,
        "subject_name": subject_name,
        "trigger_word": trigger_word,
        "class_word": class_word,
        "current_index": max(0, min(len(drafts) - 1, int(current_index))) if drafts else 0,
        "updated_at": now_iso,
        "completed_count": tagged_count,
        "total_count": len(included) if included else len(drafts),
        "photos": photos_payload,
    }
    session_file = output_dir / BUILDER_SESSION_FILENAME
    atomic_write_json(session_file, payload, indent=2, keep_backup=True)
    return session_file


def load_image_builder_session(path_or_dir: Path) -> Optional[ImageSessionData]:
    """Load an Image `builder_session.json` and restore per-photo tags, categories, and crop alignment."""
    target = Path(path_or_dir)
    session_file = target / BUILDER_SESSION_FILENAME if target.is_dir() else target
    if not session_file.is_file():
        return None
    try:
        raw = json.loads(session_file.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("modality") != Modality.IMAGE.value:
            return None
    except Exception:
        return None

    bp_id = str(raw.get("blueprint_id") or "image_person")
    if bp_id not in GOAL_BLUEPRINTS:
        bp_id = "image_person"
    trigger_word = str(raw.get("trigger_word") or "")
    class_word = str(raw.get("class_word") or "")
    entries = raw.get("photos") or []

    src_paths: List[Path] = []
    saved_by_path: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("source_path"):
            continue
        p = Path(str(entry["source_path"]))
        if p.is_file():
            src_paths.append(p)
            saved_by_path[str(p)] = entry

    drafts = analyze_photo_drafts(
        src_paths,
        trigger_word=trigger_word,
        class_word=class_word,
        prefer_top_crop_for_portraits=bp_id in ("image_person", "image_pet"),
    )
    for d in drafts:
        saved = saved_by_path.get(str(d.source_path))
        if saved:
            d.include = bool(saved.get("include", d.include))
            d.shot_category = str(saved.get("shot_category") or "")
            d.crop_align = str(saved.get("crop_align") or d.crop_align)
            d.selected_tags = [str(t) for t in saved.get("selected_tags", [])]
            d.caption = str(saved.get("caption") or d.caption)
            d.caption_edited = bool(saved.get("caption_edited", False))

    cur_idx = max(0, min(len(drafts) - 1, int(raw.get("current_index", 0) or 0))) if drafts else 0
    return ImageSessionData(
        session_path=session_file,
        dataset_dir=session_file.parent,
        blueprint_id=bp_id,
        subject_name=str(raw.get("subject_name") or ""),
        trigger_word=trigger_word,
        class_word=class_word,
        current_index=cur_idx,
        updated_at=str(raw.get("updated_at") or ""),
        drafts=drafts,
    )


def save_text_builder_session(
    output_file: Path,
    *,
    blueprint_id: str,
    topic_domain: str,
    persona_or_tone: str,
    cards: Sequence[TextExample],
    current_index: int = 0,
) -> Path:
    """Save Text Flashcard Coach progress to `<folder>/builder_session.json`."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now().isoformat(timespec="seconds")
    answered = sum(1 for c in cards if c.is_valid)

    payload = {
        "schema_version": 1,
        "modality": Modality.TEXT.value,
        "blueprint_id": blueprint_id,
        "output_file": str(output_file),
        "topic_domain": topic_domain,
        "persona_or_tone": persona_or_tone,
        "current_index": max(0, min(len(cards) - 1, int(current_index))) if cards else 0,
        "updated_at": now_iso,
        "completed_count": answered,
        "total_count": len(cards),
        "cards": [
            {"system": c.system, "prompt": c.prompt, "response": c.response}
            for c in cards
        ],
    }
    session_file = output_file.parent / BUILDER_SESSION_FILENAME
    atomic_write_json(session_file, payload, indent=2, keep_backup=True)
    return session_file


def load_text_builder_session(path_or_dir: Path) -> Optional[TextSessionData]:
    """Load a Text `builder_session.json` and restore all flashcards & answered progress."""
    target = Path(path_or_dir)
    session_file = target / BUILDER_SESSION_FILENAME if target.is_dir() else target
    if not session_file.is_file():
        return None
    try:
        raw = json.loads(session_file.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("modality") != Modality.TEXT.value:
            return None
    except Exception:
        return None

    bp_id = str(raw.get("blueprint_id") or "text_style")
    if bp_id not in GOAL_BLUEPRINTS:
        bp_id = "text_style"

    cards: List[TextExample] = []
    for c in raw.get("cards") or []:
        if isinstance(c, dict):
            cards.append(
                TextExample(
                    system=str(c.get("system") or ""),
                    prompt=str(c.get("prompt") or ""),
                    response=str(c.get("response") or ""),
                )
            )
    out_file = Path(str(raw.get("output_file") or (session_file.parent / "my_text_dataset.jsonl")))
    cur_idx = max(0, min(len(cards) - 1, int(raw.get("current_index", 0) or 0))) if cards else 0
    return TextSessionData(
        session_path=session_file,
        output_file=out_file,
        blueprint_id=bp_id,
        topic_domain=str(raw.get("topic_domain") or ""),
        persona_or_tone=str(raw.get("persona_or_tone") or ""),
        current_index=cur_idx,
        updated_at=str(raw.get("updated_at") or ""),
        cards=cards,
    )
