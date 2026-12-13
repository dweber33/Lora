"""Selectable Voice Dataset Tiers (Base, Medium Expressive, Pro Ultimate Clone) with per-line delivery cues."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from lora_studio.core.presets import ModelFamily
from lora_studio.core.voice_script_corpus import EXTRA_CORPUS_BY_CATEGORY

_EXPRESSIVE_TAG_RE = re.compile(r"<([a-zA-Z][a-zA-Z0-9_-]{1,24})>")


class VoiceDatasetTier(str, Enum):
    BASE = "base"
    MEDIUM = "medium"
    PRO = "pro"


class VoiceScriptPack(str, Enum):
    EVERYDAY_EASY = "everyday_easy"
    CLASSIC = "classic"


@dataclass(frozen=True)
class VoiceScriptPackSpec:
    id: VoiceScriptPack
    title: str
    short_title: str
    badge: str
    summary: str
    best_for: str
    folder_suffix: str
    accent_hex: str


@dataclass(frozen=True)
class VoiceClipTargetPreset:
    clips: int
    label: str
    est_time: str
    best_for: str
    expected_quality: str
    tier: VoiceDatasetTier


SCRIPT_PACK_SPECS: Dict[VoiceScriptPack, VoiceScriptPackSpec] = {
    VoiceScriptPack.EVERYDAY_EASY: VoiceScriptPackSpec(
        id=VoiceScriptPack.EVERYDAY_EASY,
        title="Everyday Easy — Natural Conversation (Recommended)",
        short_title="Everyday Easy",
        badge="5th-Grade Natural • 1,000 Unique Lines",
        summary=(
            "1,000 smooth, everyday sentences written at an easy 5th-grade reading level — zero tongue-twisters, "
            "zero tech jargon, zero stiff phrasing. Naturally covers every English sound for effortless cadence."
        ),
        best_for="Most speakers — relaxed natural delivery on VoxCPM2, Orpheus 3B, SpeechT5 & Whisper.",
        folder_suffix="easy",
        accent_hex="#10B981",
    ),
    VoiceScriptPack.CLASSIC: VoiceScriptPackSpec(
        id=VoiceScriptPack.CLASSIC,
        title="Studio Classic (Original)",
        short_title="Studio Classic",
        badge="Original 1,000-Line Phonetic Pack",
        summary=(
            "The original LoRA Studio phonetic & expressive recording pack (Base / Medium / Pro). "
            "Kept 100% untouched for full compatibility with existing voice datasets."
        ),
        best_for="Continuing an existing Studio Classic dataset or combining alongside Everyday Easy.",
        folder_suffix="classic",
        accent_hex="#3B82F6",
    ),
}


VOICE_CLIP_TARGET_PRESETS: Tuple[VoiceClipTargetPreset, ...] = (
    VoiceClipTargetPreset(
        clips=60,
        label="Quick Test",
        est_time="~6–8 min",
        best_for="Fast pipeline test & first voice check",
        expected_quality="Good basic voice likeness",
        tier=VoiceDatasetTier.BASE,
    ),
    VoiceClipTargetPreset(
        clips=150,
        label="Starter",
        est_time="~15–20 min",
        best_for="First real voice LoRA in one relaxed sitting",
        expected_quality="Clear, natural everyday voice",
        tier=VoiceDatasetTier.MEDIUM,
    ),
    VoiceClipTargetPreset(
        clips=300,
        label="Balanced (Recommended)",
        est_time="~30–40 min",
        best_for="Sweet spot of recording time & realism (1–2 sessions)",
        expected_quality="Rich, expressive voice with steady timbre",
        tier=VoiceDatasetTier.MEDIUM,
    ),
    VoiceClipTargetPreset(
        clips=550,
        label="Pro Studio",
        est_time="~55–70 min",
        best_for="Podcasts, audiobooks & varied narration (multi-session)",
        expected_quality="Studio-grade clone with natural range",
        tier=VoiceDatasetTier.PRO,
    ),
    VoiceClipTargetPreset(
        clips=1000,
        label="Master Archive",
        est_time="~1.5–2 hrs",
        best_for="Ultimate long-form voice archive across multiple days",
        expected_quality="Broadcast-level realism across any prompt",
        tier=VoiceDatasetTier.PRO,
    ),
)


def get_voice_script_pack_spec(pack_id: VoiceScriptPack | str) -> VoiceScriptPackSpec:
    p = VoiceScriptPack(pack_id) if isinstance(pack_id, str) else pack_id
    return SCRIPT_PACK_SPECS[p]


def list_voice_script_pack_specs() -> List[VoiceScriptPackSpec]:
    return [SCRIPT_PACK_SPECS[VoiceScriptPack.EVERYDAY_EASY], SCRIPT_PACK_SPECS[VoiceScriptPack.CLASSIC]]


def tier_for_clip_target(num_clips: int) -> VoiceDatasetTier:
    n = int(num_clips or 60)
    if n <= 80:
        return VoiceDatasetTier.BASE
    if n <= 240:
        return VoiceDatasetTier.MEDIUM
    return VoiceDatasetTier.PRO


def default_include_expressive_tags_for_model(model_family: str | ModelFamily | None) -> bool:
    """Auto-detect whether expressive cue tags (<gasp>, <laugh>, <sigh>) should be ON by default for a model.

    Orpheus 3B natively understands inline expressive tags -> True.
    VoxCPM2, SpeechT5, and Whisper do not -> False.
    """
    fam_str = model_family.value if isinstance(model_family, ModelFamily) else str(model_family or "").strip().lower()
    return fam_str == ModelFamily.ORPHEUS_3B.value


@dataclass(frozen=True)
class VoiceTierCategoryMeta:
    key: str
    label: str
    short_label: str
    why_it_matters: str
    weight: float
    default_cue: str


@dataclass(frozen=True)
class VoiceTierSpec:
    id: VoiceDatasetTier
    title: str
    short_title: str
    badge: str
    default_clips: int
    min_clips: int
    max_clips: int
    estimated_time_label: str
    summary: str
    unlocks: str
    multi_session_recommended: bool
    recommended_orpheus_epochs: str
    accent_hex: str
    categories: Tuple[VoiceTierCategoryMeta, ...]


# Default delivery cues for legacy Base categories (keeps VOICE_SCRIPT_CATEGORIES 100% backwards-compatible)
BASE_CATEGORY_DELIVERY_CUES: Dict[str, str] = {
    "phonetic_core": "Podcast Anchor — clear, warm & steady",
    "questions": "Curious Question — gentle rising pitch at the end",
    "pauses_cadence": "Relaxed Cadence — pause naturally at commas and dashes",
    "numbers_acronyms": "Crisp & Clear — articulate numbers, dates & acronyms cleanly",
    "expressive_tone": "Warm & Conversational — engaged storytelling",
    "custom_terms": "Clear & Confident — pronounce custom terms naturally",
}


TIER_SPECS: Dict[VoiceDatasetTier, VoiceTierSpec] = {
    VoiceDatasetTier.BASE: VoiceTierSpec(
        id=VoiceDatasetTier.BASE,
        title="Base — Core Starter",
        short_title="Base",
        badge="60 clips • ~6–8 min",
        default_clips=60,
        min_clips=30,
        max_clips=80,
        estimated_time_label="~6–8 min (1 session)",
        summary="Compact phonetically balanced starter script covering all 44 English sounds cleanly in a single sitting.",
        unlocks="Fast first test of your vocal identity on Orpheus 3B or SpeechT5.",
        multi_session_recommended=False,
        recommended_orpheus_epochs="6–8 epochs",
        accent_hex="#3B82F6",
        categories=(
            VoiceTierCategoryMeta("phonetic_core", "Phonetically Balanced Core", "Phonetic Core", "Covers all 44 English phonemes & consonant clusters.", 0.34, BASE_CATEGORY_DELIVERY_CUES["phonetic_core"]),
            VoiceTierCategoryMeta("questions", "Questions & Rising Intonation", "Questions", "Teaches natural upward pitch inflection.", 0.17, BASE_CATEGORY_DELIVERY_CUES["questions"]),
            VoiceTierCategoryMeta("pauses_cadence", "Natural Pauses, Lists & Cadence", "Pauses & Lists", "Teaches breathing rhythm and clause timing.", 0.17, BASE_CATEGORY_DELIVERY_CUES["pauses_cadence"]),
            VoiceTierCategoryMeta("numbers_acronyms", "Numbers, Dates, Prices & Acronyms", "Numbers & Dates", "Prevents slurred digits and acronyms.", 0.16, BASE_CATEGORY_DELIVERY_CUES["numbers_acronyms"]),
            VoiceTierCategoryMeta("expressive_tone", "Expressive & Conversational Tone", "Expressive", "Adds warmth and storytelling flow.", 0.16, BASE_CATEGORY_DELIVERY_CUES["expressive_tone"]),
        ),
    ),
    VoiceDatasetTier.MEDIUM: VoiceTierSpec(
        id=VoiceDatasetTier.MEDIUM,
        title="Medium — Expressive & Animated",
        short_title="Medium",
        badge="200 clips • ~20–25 min • Recommended",
        default_clips=200,
        min_clips=180,
        max_clips=240,
        estimated_time_label="~20–25 min (1–2 sessions)",
        summary="60% warm 'Podcast Anchor' storytelling + 40% natural expressive range (energy, questions, playful wit, pauses & Orpheus emotion tags).",
        unlocks="Eliminates flat/monotone delivery while keeping your vocal identity rock-solid — zero extreme screaming or whispers.",
        multi_session_recommended=True,
        recommended_orpheus_epochs="4–5 epochs",
        accent_hex="#8B5CF6",
        categories=(
            VoiceTierCategoryMeta("podcast_anchor", "Podcast Anchor (Engaged Core)", "Anchor", "60% warm, slightly upbeat conversational storytelling that locks in natural vocal identity.", 0.60, "Podcast Anchor — warm & engaged"),
            VoiceTierCategoryMeta("expressive_energy", "Upbeat & Excited Reactions", "Upbeat & Energy", "Teaches natural enthusiasm, discovery, and emphatic exclamation without shouting.", 0.125, "Upbeat & Smiling — enthusiastic emphasis"),
            VoiceTierCategoryMeta("questions_curiosity", "Genuine Questions & Curiosity", "Questions", "Builds lifelike questioning contours (? and ?!) instead of flat declarative pitch.", 0.10, "Curious Question — genuine rising pitch"),
            VoiceTierCategoryMeta("playful_nuance", "Playful Wit & Conversational Pauses", "Wit & Pauses", "Teaches natural mid-sentence dashes, trailing pauses, contrast, and light irony.", 0.10, "Playful & Conversational — lean into pauses"),
            VoiceTierCategoryMeta("orpheus_tags", "Orpheus Expressive Tags (<chuckle>, <sigh>...)", "Emotion Tags", "Grounds Orpheus 3B's <chuckle>, <laugh>, <sigh>, and <gasp> tags in your real voice.", 0.075, "Natural Expression — perform the bracketed cue"),
        ),
    ),
    VoiceDatasetTier.PRO: VoiceTierSpec(
        id=VoiceDatasetTier.PRO,
        title="Pro — Ultimate Voice Clone",
        short_title="Pro",
        badge="550–1,200 clips • ~1–2.5 hrs",
        default_clips=550,
        min_clips=450,
        max_clips=1200,
        estimated_time_label="~1–2.5 hrs (auto-saved multi-session)",
        summary="Commercial studio-grade corpus with deep storytelling, emotional arcs, pacing shifts, tricky consonant clusters, numbers, and full Orpheus tag mastery.",
        unlocks="Broadcast-ready voice cloning across audiobooks, narration, podcasts, and dynamic dialogue.",
        multi_session_recommended=True,
        recommended_orpheus_epochs="2–3 epochs",
        accent_hex="#10B981",
        categories=(
            VoiceTierCategoryMeta("podcast_anchor", "Podcast Anchor (Conversational Core)", "Anchor", "Deep conversational foundation keeping timbre consistent across hours of speech.", 0.42, "Podcast Anchor — warm & natural"),
            VoiceTierCategoryMeta("expressive_energy", "Energetic Narration & Reactions", "Energetic", "Lively, animated emphasis and discovery across varied topics.", 0.12, "Upbeat & Animated — lively cadence"),
            VoiceTierCategoryMeta("questions_curiosity", "Questions & Dialogue Turns", "Questions", "Natural interrogative rises, skeptical checks, and double-takes.", 0.10, "Curious Question — natural upward lift"),
            VoiceTierCategoryMeta("playful_nuance", "Pacing Shifts, Pauses & Wit", "Pacing & Wit", "Alternates brisk rhythm with deliberate pauses, dashes, and subtle humor.", 0.10, "Playful & Expressive — vary pacing naturally"),
            VoiceTierCategoryMeta("orpheus_tags", "Orpheus Expressive Tags", "Emotion Tags", "Comprehensive coverage of <chuckle>, <laugh>, <sigh>, and <gasp> in context.", 0.08, "Natural Expression — perform the bracketed cue"),
            VoiceTierCategoryMeta("dramatic_story", "Emotional Arcs (Warm, Empathetic, Authoritative)", "Emotional Arcs", "Captures thoughtful empathy, calm authority, and narrative tension.", 0.10, "Expressive Storytelling — warm & cinematic"),
            VoiceTierCategoryMeta("phonetic_numbers", "Consonant Clusters, Numbers & Acronyms", "Phonetics & Digits", "Eliminates pronunciation stumbles on dense clusters, prices, dates, and tech acronyms.", 0.08, "Crisp Studio Articulation — clear & unhurried"),
        ),
    ),
}


def get_voice_tier_spec(tier: VoiceDatasetTier | str) -> VoiceTierSpec:
    t = VoiceDatasetTier(tier) if isinstance(tier, str) else tier
    return TIER_SPECS[t]


def list_voice_tier_specs() -> List[VoiceTierSpec]:
    return [TIER_SPECS[VoiceDatasetTier.BASE], TIER_SPECS[VoiceDatasetTier.MEDIUM], TIER_SPECS[VoiceDatasetTier.PRO]]


# =============================================================================
# CURATED NATURAL SPOKEN CORPUS (Every entry is (text, delivery_cue), 5-14s spoken)
# =============================================================================

_PODCAST_ANCHOR_LINES: Tuple[Tuple[str, str], ...] = (
    ("Welcome back everyone, today we are taking a closer look at why small daily habits quietly reshape our entire routine.", "Podcast Anchor — warm & welcoming"),
    ("Whenever I start a new creative project, I like to clear off my desk first so my thoughts have room to breathe.", "Podcast Anchor — relaxed & friendly"),
    ("One thing I noticed last weekend is how much calmer the neighborhood feels just twenty minutes before sunrise.", "Podcast Anchor — warm & observant"),
    ("If you have ever tried dialing in an espresso machine before breakfast, you know how quickly patience becomes a real skill.", "Podcast Anchor — light & conversational"),
    ("The best advice I got about learning technical tools is to build something small you genuinely care about using.", "Podcast Anchor — engaged & encouraging"),
    ("A good pair of headphones can completely change how you notice subtle background instruments in songs you have heard for years.", "Podcast Anchor — warm & conversational"),
    ("Most people assume big breakthroughs happen all at once, when in reality they usually look like steady tweaks over a month.", "Podcast Anchor — steady & thoughtful"),
    ("Walking down to the corner bakery on a crisp Saturday morning is still one of my favorite ways to kick off the weekend.", "Podcast Anchor — upbeat & warm"),
    ("When you organize your files cleanly right at the start, your future self will thank you every single time you reopen the project.", "Podcast Anchor — friendly & practical"),
    ("There is something genuinely satisfying about watching a complex build compile cleanly with zero warnings on the very first run.", "Podcast Anchor — warm & pleased"),
    ("I used to keep dozens of half-finished notes scattered everywhere until I finally switched to one simple notebook on my desk.", "Podcast Anchor — relatable & natural"),
    ("Cooking a homemade pot of chili on a rainy Sunday afternoon fills the whole house with the most welcoming aroma.", "Podcast Anchor — cozy & relaxed"),
    ("Even a ten-minute walk outside after lunch does wonders for clearing mental fog and resetting your focus for the afternoon.", "Podcast Anchor — bright & conversational"),
    ("What makes a great podcast host easy to listen to is not a radio voice, it is simply sounding like they are talking to one friend.", "Podcast Anchor — warm & natural"),
    ("Every autumn the trees along the river trail shift from deep emerald green to brilliant shades of amber and copper.", "Podcast Anchor — smooth & descriptive"),
    ("If a piece of software feels effortless to use, you can almost guarantee someone spent hundreds of hours sanding down the rough edges.", "Podcast Anchor — engaged & appreciative"),
    ("Growing fresh basil and rosemary on a sunny kitchen windowsill takes almost no effort and elevates every simple weeknight pasta.", "Podcast Anchor — warm & casual"),
    ("Whenever a thunderstorm rolls across the valley at dusk, I always pause whatever I am doing just to listen to the rain.", "Podcast Anchor — calm & storytelling"),
    ("The trick to packing light for a five-day trip is picking versatile layers that work together without overthinking every outfit.", "Podcast Anchor — helpful & upbeat"),
    ("Reading ten pages of a good book before bed beats scrolling through endless news feeds every single night of the week.", "Podcast Anchor — grounded & warm"),
    ("Modern graphics cards are basically miniature supercomputers sitting quietly under our desks, waiting for something fun to compute.", "Podcast Anchor — enthusiastic & clear"),
    ("Whenever friends visit from out of town, I love skipping the tourist brochures and taking them straight to the local spots.", "Podcast Anchor — friendly & inviting"),
    ("Good lighting in a home studio matters way more than buying an expensive camera lens you barely know how to adjust.", "Podcast Anchor — practical & confident"),
    ("I still remember the first time I built a desktop computer from scratch and held my breath right before pressing the power button.", "Podcast Anchor — warm & nostalgic"),
    ("A well-tuned bicycle glides along smooth pavement so quietly that all you hear is the wind rushing past your ears.", "Podcast Anchor — smooth & vivid"),
    ("Taking five minutes at the end of each workday to write tomorrow's top three tasks makes mornings dramatically smoother.", "Podcast Anchor — clear & helpful"),
    ("One underrated joy of winter is stepping back inside from freezing air and wrapping your hands around a steaming ceramic mug.", "Podcast Anchor — cozy & warm"),
    ("When you listen closely to how real people talk, nobody speaks in stiff textbook paragraphs; we naturally vary our rhythm.", "Podcast Anchor — conversational & easy"),
    ("Spending an afternoon wandering through a secondhand bookstore always turns up at least one unexpected gem you never knew existed.", "Podcast Anchor — warm & curious"),
    ("Keeping your recording microphone about a hand-span away from your mouth gives you rich vocal warmth without harsh pops.", "Podcast Anchor — helpful & clear"),
    ("The quickest way to improve at any craft is to finish small imperfect versions instead of polishing one draft forever.", "Podcast Anchor — encouraging & direct"),
    ("On clear nights far outside the city lights, you can actually trace the faint glowing band of the Milky Way overhead.", "Podcast Anchor — calm & evocative"),
    ("Homemade sourdough bread teaches you to pay attention to room temperature, timing, and patience rather than rushing the clock.", "Podcast Anchor — warm & storytelling"),
    ("Good design usually stays invisible until something breaks, which is why thoughtful engineering rarely gets the applause it deserves.", "Podcast Anchor — thoughtful & clear"),
    ("Every time I revisit a favorite movie from ten years ago, I catch small details and jokes that completely flew past me before.", "Podcast Anchor — warm & amused"),
    ("Setting up clean keyboard shortcuts saves only a couple seconds per action, yet it makes the whole computer feel twice as responsive.", "Podcast Anchor — crisp & practical"),
    ("There is nothing quite like the crisp crunch of fresh snow under your boots on a quiet January morning.", "Podcast Anchor — vivid & relaxed"),
    ("When explaining a tricky concept to a newcomer, one concrete everyday example is worth ten pages of abstract definitions.", "Podcast Anchor — clear & friendly"),
    ("I have found that keeping a glass of room-temperature water nearby makes long recording sessions much smoother on your throat.", "Podcast Anchor — warm & helpful"),
    ("Watching sailboats drift across the harbor at sunset makes it surprisingly easy to forget how hectic the week felt.", "Podcast Anchor — calm & pleasant"),
    ("Most creative blocks vanish the moment you lower the stakes and give yourself permission to make a rough messy first sketch.", "Podcast Anchor — encouraging & natural"),
    ("A clean cast-iron skillet gets better every year you cook with it, turning simple roasted vegetables into something restaurant-worthy.", "Podcast Anchor — warm & upbeat"),
    ("When two musicians truly listen to each other on stage, the pauses between notes carry just as much energy as the melody.", "Podcast Anchor — smooth & expressive"),
    ("Backing up your work to a second drive feels boring right up until the afternoon a hard drive suddenly clicks and goes silent.", "Podcast Anchor — wry & practical"),
    ("One of my favorite parts of spring is opening all the windows for the first time and letting fresh breeze sweep through the house.", "Podcast Anchor — bright & warm"),
    ("If you want consistent audio across multiple recording days, try standing or sitting in the exact same spot relative to your mic.", "Podcast Anchor — clear & steady"),
    ("A tiny tweak to your chair height and monitor angle can eliminate shoulder tension you did not even realize you were carrying.", "Podcast Anchor — helpful & friendly"),
    ("Every neighborhood has at least one hidden park bench where you can sit with a coffee and watch the afternoon go by.", "Podcast Anchor — warm & relaxed"),
    ("Learning how neural networks actually compress sound and images makes the whole field feel less like magic and more like clever math.", "Podcast Anchor — curious & clear"),
    ("The nicest surprise about hosting a casual dinner is that nobody remembers whether the napkins matched; they remember the conversation.", "Podcast Anchor — warm & friendly"),
    ("When you take a road trip along coastal backroads instead of the interstate, the extra hour turns into the best part of the journey.", "Podcast Anchor — relaxed & upbeat"),
    ("Testing your audio playback on two different speakers immediately tells you whether a mix sounds balanced or overly boomy.", "Podcast Anchor — practical & crisp"),
    ("A quiet library room with tall wooden shelves still has a focused atmosphere that no noisy coffee shop can quite replicate.", "Podcast Anchor — calm & warm"),
    ("Once you start noticing typography on street signs and book covers, you can never look at a restaurant menu the same way again.", "Podcast Anchor — lighthearted & natural"),
    ("Simple ingredients treated with care—fresh tomatoes, olive oil, and flaky sea salt—almost always beat overly complicated recipes.", "Podcast Anchor — warm & conversational"),
    ("Taking regular breaks while solving a stubborn software bug often lets the real answer pop into your head five minutes later.", "Podcast Anchor — relatable & calm"),
    ("You can tell a lot about a city just by riding its public transit during the morning rush and watching how everyone moves.", "Podcast Anchor — observant & natural"),
    ("Recording in a closet surrounded by winter coats might look silly, yet it absorbs room echo better than half the foam panels online.", "Podcast Anchor — friendly & practical"),
    ("When a friend asks for feedback on something they built, pointing out what already works well gives them energy to polish the rest.", "Podcast Anchor — warm & encouraging"),
    ("Hearing the first distant rumble of summer thunder while the sky is still bright blue always catches people off guard.", "Podcast Anchor — conversational & vivid"),
    ("A well-written README file feels like a friendly host opening the front door and showing you exactly where to hang your coat.", "Podcast Anchor — warm & clear"),
    ("Switching off non-essential phone notifications for a single week quickly shows how many interruptions were never urgent at all.", "Podcast Anchor — grounded & natural"),
    ("Sitting around a backyard fire pit with roasted marshmallows and clear stars overhead never really gets old at any age.", "Podcast Anchor — cozy & warm"),
    ("Every time you measure before cutting a piece of lumber, you save yourself a frustrating second trip back to the hardware store.", "Podcast Anchor — practical & lighthearted"),
    ("What I appreciate most about open-source communities is seeing people from opposite sides of the world collaborate on one shared tool.", "Podcast Anchor — genuine & warm"),
    ("A freshly sharpened chef's knife glides cleanly through onions and herbs, making meal prep feel calmer and much safer.", "Podcast Anchor — clear & conversational"),
    ("Early morning flights are rough when the alarm rings, yet watching sunrise break above a sea of clouds makes it worth the yawn.", "Podcast Anchor — warm & storytelling"),
    ("Keeping your desk cables tucked neatly behind a single tray turns a cluttered corner into a workspace you actually enjoy entering.", "Podcast Anchor — upbeat & practical"),
    ("Sometimes the smartest move when a project grows tangled is stepping back to ask what problem we originally set out to solve.", "Podcast Anchor — thoughtful & clear"),
    ("Hearing acoustic guitar echo softly across a mountain lake at twilight is the kind of memory that sticks with you for decades.", "Podcast Anchor — calm & expressive"),
    ("Even when two people follow the exact same pancake recipe, the heat of the griddle changes the texture completely.", "Podcast Anchor — casual & friendly"),
    ("If you document the weird edge case you just fixed today, you guarantee you will not lose two hours to it six months from now.", "Podcast Anchor — practical & crisp"),
    ("A quick afternoon stretch between meetings keeps your posture upright and prevents that late-day slump around four o'clock.", "Podcast Anchor — bright & encouraging"),
    ("Watching skilled woodworkers plane a rough board into silky smooth walnut grain is genuinely hypnotic to witness up close.", "Podcast Anchor — appreciative & smooth"),
    ("When a local farmers market opens in late May, the baskets of ripe strawberries and sweet snap peas practically glow in the sunlight.", "Podcast Anchor — warm & upbeat"),
    ("The difference between a decent demo and a great product usually comes down to how gracefully it handles messy real-world inputs.", "Podcast Anchor — clear & insightful"),
    ("Brewing loose-leaf green tea at slightly cooler water temperatures avoids bitterness and brings out a clean, delicate sweetness.", "Podcast Anchor — calm & informative"),
    ("Walking through an old botanical conservatory in mid-winter feels like stepping straight into a humid tropical island for an hour.", "Podcast Anchor — vivid & warm"),
    ("Whenever you feel overwhelmed by a giant checklist, picking just one tiny five-minute item gets the momentum rolling again.", "Podcast Anchor — encouraging & steady"),
    ("Listening back to your first few voice recordings always feels strange at first, and then after ten minutes it becomes completely normal.", "Podcast Anchor — reassuring & friendly"),
    ("A good trail map folded in your backpack never runs out of battery when cell service disappears behind a ridge.", "Podcast Anchor — practical & clear"),
    ("Nothing brings a living room together quite like warm lamps, a soft rug, and a couple of healthy green houseplants.", "Podcast Anchor — cozy & conversational"),
    ("When you build automated tests alongside new features, refactoring later stops feeling like walking across a tightrope blindfolded.", "Podcast Anchor — confident & clear"),
    ("The gentle hum of a ceiling fan on a humid August evening is one of the most underrated sounds of late summer.", "Podcast Anchor — relaxed & natural"),
    ("Sharing half-baked ideas early with someone you trust almost always surfaces blind spots before you invest days going the wrong way.", "Podcast Anchor — collaborative & warm"),
    ("A crisp apple picked straight off the orchard branch tastes noticeably brighter than anything sitting in cold storage for months.", "Podcast Anchor — fresh & upbeat"),
    ("Checking the weather radar before heading out on a bike ride has saved me from getting caught in sudden downpours more than once.", "Podcast Anchor — casual & friendly"),
    ("The magic of a well-paced documentary is making a niche topic you never thought about suddenly feel completely fascinating.", "Podcast Anchor — engaged & warm"),
    ("Putting your phone across the room while charging overnight is the simplest hack I know for actually getting a full night of rest.", "Podcast Anchor — practical & natural"),
    ("Whenever you hear a really natural synthetic voice, pay attention to the tiny micro-pauses and gentle pitch drops at the ends of thoughts.", "Podcast Anchor — observant & clear"),
    ("Making homemade pizza dough on Friday afternoon takes ten minutes of kneading and turns dinner into an instant event.", "Podcast Anchor — warm & upbeat"),
    ("A tidy toolbox where every screwdriver and wrench has a home turns quick household repairs from a chore into a two-minute win.", "Podcast Anchor — practical & cheerful"),
    ("Watching fog lift slowly off a quiet meadow at dawn reminds you how fast light transforms an ordinary landscape.", "Podcast Anchor — smooth & descriptive"),
    ("When a complex app speaks plain English instead of hiding behind jargon, beginners gain confidence within their very first five minutes.", "Podcast Anchor — warm & clear"),
    ("Keep a small notebook by your studio setup to jot down phrases you say naturally, because your everyday phrasing makes the best training data.", "Podcast Anchor — helpful & friendly"),
    ("Strolling along a harbor boardwalk with salty breeze and distant seagulls immediately slows your breathing down a notch.", "Podcast Anchor — relaxed & warm"),
    ("Most hardware upgrades feel incremental, yet moving from a noisy hard drive to a fast solid-state drive still feels transformative.", "Podcast Anchor — conversational & clear"),
    ("Roasting garlic slowly in olive oil until it turns golden and mellow transforms even the simplest loaf of crusty bread.", "Podcast Anchor — cozy & inviting"),
    ("A clear rhythm and genuine interest in your subject carry through every syllable when you speak into a studio microphone.", "Podcast Anchor — warm & poised"),
    ("Even after years of working with computers, seeing clean code bring a brand-new desktop tool to life still feels genuinely exciting.", "Podcast Anchor — upbeat & authentic"),
    ("Taking a scenic train ride through mountain passes lets you enjoy the whole panorama without ever gripping a steering wheel.", "Podcast Anchor — relaxed & warm"),
    ("One simple way to keep long recordings sounding fresh is pausing every fifteen minutes to sip water and roll your shoulders.", "Podcast Anchor — friendly & helpful"),
    ("When two neighboring cafés compete on fresh pastries, the whole street ends up winning every single morning.", "Podcast Anchor — lighthearted & warm"),
    ("Good storytelling does not need dramatic fireworks; it just needs specific details that help the listener picture the room.", "Podcast Anchor — thoughtful & smooth"),
    ("Keeping backups organized by date means you can jump straight back to last Tuesday's version without guessing which file is newer.", "Podcast Anchor — clear & practical"),
    ("The soft glow of string lights on a back porch turns an ordinary weeknight chat into something that feels like a mini vacation.", "Podcast Anchor — cozy & relaxed"),
    ("Learning to read a live volume meter takes thirty seconds and instantly prevents clipped peaks from sneaking into your takes.", "Podcast Anchor — crisp & helpful"),
    ("Whenever you try a new hobby as an adult, being cheerfully bad at it for the first month is actually half the fun.", "Podcast Anchor — warm & upbeat"),
    ("Freshly ground black pepper and a squeeze of bright lemon juice can wake up almost any soup right before serving.", "Podcast Anchor — casual & warm"),
    ("Watching a talented chef work calmly during a busy dinner rush is a masterclass in preparation and steady focus.", "Podcast Anchor — appreciative & clear"),
    ("A reliable pair of walking shoes quietly unlocks whole miles of your own town you normally blur past in a car.", "Podcast Anchor — friendly & conversational"),
    ("When you compare two model checkpoints side by side on the exact same sentence, the better voice usually jumps out within three seconds.", "Podcast Anchor — clear & engaged"),
    ("Nothing beats the smell of dry pine needles warming in afternoon sun along a quiet forest ridge.", "Podcast Anchor — calm & vivid"),
    ("Organizing a studio session into bite-sized sets of twenty clips keeps your vocal energy steady from the first take to the last.", "Podcast Anchor — practical & upbeat"),
    ("Sometimes the most productive hour of the whole week is sitting quietly with no tabs open and sketching the plan on paper.", "Podcast Anchor — grounded & warm"),
    ("Hearing rain tap gently against a skylight while you finish an evening project feels like nature's own ambient soundtrack.", "Podcast Anchor — cozy & smooth"),
    ("Good tools respect your time by keeping common actions one click away while tucking expert dials neatly out of the way.", "Podcast Anchor — clear & confident"),
    ("Every great voice model starts with clean, natural recordings where the speaker sounds completely comfortable in their own skin.", "Podcast Anchor — warm & reassuring"),
    ("Starting the morning with five minutes of natural daylight helps your internal clock wake up far better than a third cup of coffee.", "Podcast Anchor — bright & conversational"),
    ("Whenever you wrap up a solid recording block, save your session and let your voice rest so tomorrow's takes sound just as crisp.", "Podcast Anchor — warm & steady"),
)

_EXPRESSIVE_ENERGY_LINES: Tuple[Tuple[str, str], ...] = (
    ("Whoa, hold on—did you just see how sharp that render came out on the very first try?!", "Upbeat & Excited — genuine surprise"),
    ("Oh, that is awesome! We finally got the audio codec running cleanly at twenty-four kilohertz!", "Upbeat & Smiling — bright enthusiasm"),
    ("Wait a second, this actually works way better than I expected—look how smooth that loss curve is!", "Animated & Impressed — lively energy"),
    ("Yes! That single tweak cut our training memory nearly in half without losing a bit of clarity!", "Triumphant & Upbeat — energetic emphasis"),
    ("Man, you have got to try this recipe—the crust comes out golden, airy, and ridiculously crispy!", "Enthusiastic & Warm — smiling delivery"),
    ("Look at that sunset over the lake right now, the entire sky just lit up in bright orange and violet!", "Excited & Vivid — expressive awe"),
    ("No way! You mean it finished all five epochs in twelve minutes flat on a single desktop card?!", "Animated Surprise — energetic lift"),
    ("Honestly, hearing your own voice come back sounding genuinely natural for the first time is such a cool moment!", "Warm & Delighted — upbeat smile"),
    ("Let's go! Every single one of those seventy-eight automated tests just turned bright green!", "Energetic & Proud — crisp excitement"),
    ("Oh, I love this part! Once you swap in real expressive takes, the voice completely comes alive!", "Upbeat & Engaged — lively warmth"),
    ("Wait until you hear the before-and-after comparison—it genuinely sounds like night and day!", "Animated & Enthusiastic — bright tone"),
    ("Seriously, grab a jacket and step outside right now, because the northern lights are glowing overhead!", "Excited & Urgent — bright wonder"),
    ("That coffee shop around the corner just nailed the exact balance of dark chocolate and toasted hazelnut!", "Delighted & Warm — smiling delivery"),
    ("Boom! Plugged the microphone straight in, checked the green meter zone, and got studio sound in thirty seconds!", "Upbeat & Punchy — lively cadence"),
    ("I cannot believe how tiny the final adapter file is—all that vocal personality packed into seventy megabytes!", "Impressed & Animated — bright emphasis"),
    ("What a view from the top of this ridge! Every single steep mile on that trail was completely worth it!", "Exhilarated & Warm — open energy"),
    ("Hey, welcome in! Pull up a chair because we have a super fun build lined up for today's episode!", "Bright Host Energy — warm & lively"),
    ("Oh, that makes total sense now! Seeing the memory bar update live makes quantization click instantly!", "Aha Moment — bright realization"),
    ("Look how fast that preview loaded—zero lag, crisp waveform, and instant side-by-side playback!", "Upbeat & Impressed — brisk energy"),
    ("Honestly, this might be the cleanest batch of voice clips we have recorded all week!", "Pleased & Smiling — warm enthusiasm"),
    ("Check this out! Just adding natural pauses and real smiles completely erased that flat robotic feel!", "Excited & Helpful — lively clarity"),
    ("Good grief, that thunderstorm moved fast—five minutes ago the driveway was bone dry!", "Animated & Amused — energetic reaction"),
    ("Wait, you built that entire desk out of reclaimed oak over one weekend?! That craftsmanship is incredible!", "Genuinely Impressed — warm admiration"),
    ("Awesome job sticking through the whole set—your pacing stayed rock-solid from clip one to clip sixty!", "Encouraging & Bright — genuine praise"),
    ("Whoa, listen to the detail in that acoustic track—you can practically hear the pick brush every string!", "Delighted & Expressive — warm wonder"),
)

_QUESTIONS_CURIOSITY_LINES: Tuple[Tuple[str, str], ...] = (
    ("Have you ever wondered why some synthetic voices sound warm and human while others feel oddly stiff?", "Curious Question — gentle rising pitch"),
    ("Wait—did we remember to check the room noise floor before starting the second recording block?", "Quick Check-In — natural upward lift"),
    ("Which checkpoint sounded closer to your real cadence, Epoch three or Epoch five?", "Genuine Question — clear contrast"),
    ("Why does cutting batch size to one and raising gradient accumulation give the exact same math?", "Inquisitive & Clear — engaged curiosity"),
    ("Are we still heading down to the harbor market this morning, or should we wait for the rain to clear?", "Casual Question — friendly rising tone"),
    ("Hold on, how on earth did a three-billion-parameter model fit into eight gigabytes of video memory?!", "Astonished Question — lively upward curve"),
    ("Could you hear the difference when we normalized loudness across every clip instead of just peaks?", "Focused Question — warm & curious"),
    ("What happens if you speak slightly faster on one sentence and slower on the next—does the model learn both?", "Curious Exploration — engaged lift"),
    ("Did you catch that tiny breath right before the punchline in the last recording?", "Observant Question — light & friendly"),
    ("Where did I leave my spare XLR cable—was it in the top desk drawer or the backpack?", "Everyday Question — natural searching tone"),
    ("Would you rather record twenty crisp clips a day for a week, or knock out a hundred in one marathon?", "Conversational Choice — warm & playful"),
    ("Wait a minute, is the validation loss actually going down while the training curve looks bumpy?", "Curious Discovery — bright rising inflection"),
    ("How many minutes of clean speech does it really take before a voice clone stops guessing your accent?", "Thoughtful Question — clear & inquisitive"),
    ("Did anyone else notice how much cleaner the mic sounds when you angle it slightly off-center?", "Friendly Check — natural conversational rise"),
    ("What kind of story do you want to narrate first once your studio voice is trained and ready?", "Warm Question — inviting & upbeat"),
    ("Can we compare the base model against the trained adapter on the exact same tricky tongue-twister?", "Eager Question — crisp & curious"),
    ("Why do numbers and dollar amounts trip up older text-to-speech models so often?", "Curious Inquiry — clear teaching cadence"),
    ("Have you checked whether the air conditioner kicked on in the hallway while we were recording?", "Attentive Question — quick & natural"),
    ("Isn't it wild how a single subtle shift in intonation turns a plain statement into a genuine question?", "Amused Curiosity — expressive lift"),
    ("So what should we test next—a lively podcast intro, a calm bedtime story, or rapid-fire trivia?", "Playful Options — upbeat rising pitch"),
)

_PLAYFUL_NUANCE_LINES: Tuple[Tuple[str, str], ...] = (
    ("Oh sure, I definitely only meant to tweak one tiny setting... and somehow it is already midnight.", "Playful Irony — wry smile & pause"),
    ("Let's be honest—nobody actually reads the full software manual until after they accidentally break something.", "Lighthearted Wit — amused & relaxed"),
    ("I told myself I would keep my desk minimal this year... right before buying three more glowing cables.", "Self-Deprecating Humor — playful pause"),
    ("Sure, we could train for fifty epochs if we really want the model to memorize the exact sound of my chair squeaking.", "Dry Humor — light & conversational"),
    ("Wait—let me pause for a second... yeah, okay, that second take actually nailed the rhythm.", "Natural Self-Correction — genuine mid-thought pause"),
    ("Technically the weather app promised sunny skies all afternoon—apparently the clouds never got the memo.", "Warm Sarcasm — amused & light"),
    ("Here is the secret nobody tells you about voice recording... smiling while you talk actually changes how your voice sounds.", "Insider Tip — warm pause & reveal"),
    ("I love how my brain remembers random song lyrics from 1998, yet completely forgets why I walked into the kitchen.", "Relatable Humor — casual & smiling"),
    ("On paper, assembling flat-pack furniture takes thirty minutes; in the real world, step four is a test of character.", "Playful Wit — amused contrast"),
    ("You know that tiny pause right before a great story lands... that is where half the personality lives.", "Expressive Cadence — deliberate brief pause"),
    ("My espresso habit is completely under control—I only need one cup to start the day, and maybe two more for moral support.", "Lighthearted Joke — warm & cheeky"),
    ("Look, if a chart needs a ten-minute lecture just to explain the axes, maybe the chart is working against you.", "Wry Practicality — conversational emphasis"),
    ("I tried recording right next to a mechanical keyboard once... spoiler alert, the model learned to speak fluent spacebar.", "Amused Anecdote — playful delivery"),
    ("Fast, cheap, or studio-grade—pick any two, unless you actually put in twenty clean minutes on a good microphone.", "Playful Contrast — crisp emphasis"),
    ("Some days the code flows effortlessly; other days you spend forty minutes hunting down a single missing comma.", "Relatable Sigh-Free Wit — wry & friendly"),
    ("Wait for it... there it is—that subtle warmth in the mid-range is what makes the voice sound alive.", "Anticipation & Reveal — natural pause"),
    ("I promise this is the last cable adapter I am buying this month... probably... okay, almost certainly.", "Playful Trailing Off — warm amusement"),
    ("Reading stiff textbook lines trains a stiff textbook voice—give the model real life and it hands real life right back.", "Direct & Punchy — rhythmic contrast"),
    ("Funny thing about perfectionism: it dresses up like high standards, yet mostly just keeps great ideas stuck in draft folders.", "Thoughtful Wit — clear & relatable"),
    ("Alright, deep breath, relaxed shoulders—let's make this next take sound like we are chatting across the kitchen table.", "Warm Coaching — grounded & friendly"),
)

_ORPHEUS_TAG_LINES: Tuple[Tuple[str, str], ...] = (
    ("I swore I left my glasses on the desk, <chuckle> and of course they were sitting right on top of my head.", "Light Chuckle at <chuckle> — amused & natural"),
    ("Well, <sigh> after three hours of chasing that cable buzz, it turned out the plug was just loose by two millimeters.", "Relaxed Sigh at <sigh> — relieved & wry"),
    ("Oh my goodness, <gasp> look at the size of that double rainbow stretching across the whole valley!", "Genuine Gasp at <gasp> — bright surprise"),
    ("He tried to carry four coffee mugs at once, <laugh> and somehow the dog ended up catching the only pastry.", "Warm Laugh at <laugh> — cheerful storytelling"),
    ("I thought I was being super sneaky grabbing a midnight snack, <chuckle> until the floorboards creaked like a haunted house.", "Light Chuckle at <chuckle> — playful story"),
    ("Honestly, <sigh> stepping outside into cool evening air after a long day in front of screens feels incredible.", "Contented Sigh at <sigh> — warm relief"),
    ("Wait—<gasp> did you just hit save right before the power flickered?! Talk about lucky timing!", "Surprised Gasp at <gasp> — animated relief"),
    ("Every time my cat hears a cardboard box open, <chuckle> she teleports into the room in half a second.", "Soft Chuckle at <chuckle> — fond amusement"),
    ("We checked the map twice, took the 'shortcut,' <laugh> and somehow ended up right back at the exact same bakery!", "Light Laugh at <laugh> — amused storytelling"),
    ("Okay, <sigh> let's take a quick breath, shake out the tension, and jump back into this story fresh.", "Gentle Sigh at <sigh> — calm reset"),
    ("Wait a second, <gasp> that old vintage microphone from the closet actually sounds warmer than the new one!", "Impressed Gasp at <gasp> — delighted surprise"),
    ("I told everyone I was totally over buying studio gadgets, <chuckle> and then a new pop filter showed up on Tuesday.", "Wry Chuckle at <chuckle> — self-aware humor"),
    ("When the toddler solemnly handed me a plastic banana phone, <laugh> I obviously had to take the call very seriously.", "Warm Laugh at <laugh> — joyful anecdote"),
    ("Man, <sigh> there is nothing quite like finishing the final step of a big weekend project and sitting back.", "Satisfied Sigh at <sigh> — warm & relaxed"),
    ("Hold everything—<gasp> the entire first test clip just played back and it actually sounds just like me!", "Delighted Gasp at <gasp> — genuine excitement"),
    ("I tried explaining neural audio tokens at Thanksgiving dinner, <chuckle> and watched three cousins simultaneously reach for pie.", "Playful Chuckle at <chuckle> — lighthearted wit"),
    ("After six weeks of grey winter clouds, <sigh> feeling real sunshine warm your shoulders feels like a brand-new season.", "Peaceful Sigh at <sigh> — gentle warmth"),
    ("When the sprinklers suddenly turned on mid-photo shoot, <laugh> everyone sprinted like we were in an action movie!", "Bright Laugh at <laugh> — lively storytelling"),
    ("Oh! <gasp> I completely forgot we already recorded the bonus set yesterday—we are way ahead of schedule!", "Pleasant Gasp at <gasp> — upbeat realization"),
    ("Yes, I definitely named the test folder 'final_final_v3_real,' <chuckle> and I am not even slightly ashamed of it.", "Amused Chuckle at <chuckle> — warm humor"),
    ("Well, <sigh> sometimes the smartest engineering move is closing the laptop, getting eight hours of sleep, and trying tomorrow.", "Thoughtful Sigh at <sigh> — calm wisdom"),
    ("Wait—<gasp> you mean the whole audio dataset auto-saved every single take so we did not lose a second?!", "Relieved Gasp at <gasp> — bright gratitude"),
    ("Our neighbor's golden retriever greets every delivery truck like a long-lost celebrity, <laugh> tail wagging at full speed.", "Warm Laugh at <laugh> — cheerful imagery"),
    ("I attempted to fold a fitted bedsheet neatly once, <chuckle> and ended up inventing a brand-new geometric shape.", "Soft Chuckle at <chuckle> — playful wit"),
    ("Alright, <sigh> look at that quiet ocean horizon—I could honestly sit right here listening to the tide all afternoon.", "Relaxed Sigh at <sigh> — serene storytelling"),
)

_DRAMATIC_STORY_LINES: Tuple[Tuple[str, str], ...] = (
    ("The lighthouse beam swept slowly across the dark harbor, catching brief flashes of white foam along the breakwater.", "Cinematic Narration — steady & evocative"),
    ("When the old wooden bridge finally came into view through the mist, every hiker in the group breathed easier.", "Warm Storytelling — calm relief"),
    ("Listen carefully: the difference between rushing a decision and trusting your preparation shows up when pressure hits.", "Calm Authority — grounded & deliberate"),
    ("Even on the hardest weeks, remember that small quiet progress still counts—especially when nobody else is watching.", "Warm Empathy — sincere & gentle"),
    ("Halfway up the ridge the wind dropped completely, leaving a stillness so deep you could hear snow slipping off pine boughs.", "Atmospheric Narration — hushed clarity (no whisper)"),
    ("She set the brass compass down on the weathered map, traced the river bend, and smiled—they had found the pass.", "Storytelling Arc — deliberate build & warmth"),
    ("Trust is built in tiny unglamorous moments: showing up on time, keeping your word, and admitting quickly when you miss.", "Grounded Authority — warm & sincere"),
    ("By the time the train pulled out of the stone station, amber streetlamps were flickering on across the hillside town.", "Evocative Narration — smooth & unhurried"),
    ("It is completely normal to feel stuck halfway through something unfamiliar; that awkward middle stretch is where real skill forms.", "Empathetic Coaching — warm & reassuring"),
    ("No alarms sounded when the power went out—just the sudden silence of fans slowing down and rain tapping the roof.", "Narrative Tension — clear & deliberate"),
    ("Decades later, the handwritten margin notes inside that worn atlas still carried the curiosity of whoever packed it first.", "Reflective Storytelling — warm & measured"),
    ("Before you judge an early draft too harshly, give it a day of distance; fresh eyes are almost always kinder and wiser.", "Empathetic Advice — calm & thoughtful"),
    ("Across the canyon, thunder echoed three distinct times as shafts of late-afternoon sunlight broke straight through the storm wall.", "Dramatic Narration — resonant & clear"),
    ("What separates enduring craft from passing trends is patience—the willingness to care about details few people consciously notice.", "Authoritative & Warm — poised cadence"),
    ("He turned the brass key in the workshop door, flipped the overhead switch, and breathed in the familiar scent of cedar shavings.", "Cozy Storytelling — vivid & grounded"),
    ("Whenever someone shares a tough setback with you, simply listening without rushing to fix everything can mean the world.", "Sincere Empathy — gentle & steady"),
    ("As the ship cleared the outer channel, city lights shrank into a thin golden ribbon along the dark edge of the coast.", "Cinematic Narration — smooth rhythm"),
    ("Great teams do not avoid disagreement; they argue cleanly over ideas while keeping deep respect for the people around the table.", "Confident Leadership — clear & warm"),
    ("At the very bottom of the attic trunk sat a tin box of faded postcards stamped from seven different mountain railways.", "Nostalgic Storytelling — warm & curious"),
    ("Take a slow breath before answering tough questions; three seconds of calm silence sounds far more confident than rushing.", "Composed Authority — clear & unhurried"),
    ("When dawn finally reached the valley floor, silver frost sparkled across every fence post and meadow blade.", "Descriptive Narration — crisp & serene"),
    ("Every master you admire once stared at a blank page wondering whether their very first attempt was good enough to share.", "Encouraging Empathy — warm & authentic"),
    ("The clock tower struck nine as narrow cobblestone alleys emptied out and warm café windows glowed against the mist.", "Atmospheric Story — measured & vivid"),
    ("Clarity is kindness: saying exactly what you mean in plain words saves everyone time, guesswork, and needless friction.", "Calm Authority — crisp & direct"),
    ("Holding onto curiosity as the years pass keeps every new city, conversation, and skill feeling wide open.", "Warm Reflection — genuine & resonant"),
)

_PHONETIC_NUMBERS_LINES: Tuple[Tuple[str, str], ...] = (
    ("Flight 418 departs Gate B12 at 7:45 a.m., arriving in Seattle by 10:20 local time with zero layovers.", "Crisp Articulation — clear digits & letters"),
    ("The studio invoice totaled $1,482.50, reflecting a 15% educational discount plus $34.75 for express shipping.", "Crisp Articulation — clear currency & percentages"),
    ("The bakery opens at 6:30 a.m. and pulls fresh rosemary loaves out every 45 minutes.", "Clear Everyday Schedule — smooth digits"),
    ("Six crisp quartz prisms sparkled beneath bright tungsten lamps while three bronze gears clicked steadily.", "Phonetic Clarity — crisp consonant clusters"),
    ("Please confirm your RSVP by October 19, 2026, using reference code QZ-904 or extension 317.", "Crisp Studio Read — clean dates & codes"),
    ("Our road trip covered 480 miles in two days, averaging 34 miles per gallon along the coast.", "Everyday Travel Figures — natural flow"),
    ("Freshly scrubbed brass latches, thick wool blankets, and twelve glass jars lined the cellar's narrow wooden shelves.", "Phonetic Precision — tricky clusters & fricatives"),
    ("Temperature forecasts swing from 38 degrees Fahrenheit at 6:00 a.m. up to a breezy 67 degrees by 3:30 p.m.", "Broadcast Weather Read — clear numbers"),
    ("Check-in opens at 2:00 p.m. on Friday, and breakfast is served from 7:30 until 10:00.", "Clear Everyday Times — smooth & natural"),
    ("Three bright thrushes hopped through thick spruce branches beside the sparkling mountain brook.", "Phonetic Clarity — clean th/sp/br clusters"),
    ("Quarter-over-quarter efficiency rose 22.4%, trimming average inference latency from 1.85 seconds down to 0.62 seconds.", "Executive Read — steady decimals & stats"),
    ("Zippered canvas backpacks, extra lithium batteries, and waterproof USB-C adapters were packed by 5:15 sharp.", "Crisp & Natural — clear consonants"),
    ("The archival vault preserves 14,500 stereo master tapes recorded between January 1968 and December 1994.", "Documentary Read — smooth years & figures"),
    ("Check your WAV export header: 1 channel mono, 16-bit PCM, normalized near -18 dBFS RMS with a -1 dBFS ceiling.", "Clear Audio Spec — steady units & signs"),
    ("Bright azure butterflies drifted gracefully past purple lavender bushes and glistening crystal garden chimes.", "Phonetic Balance — smooth z/zh/ch/sh sounds"),
    ("Order #7829 shipped via USPS Priority on March 14th and weighed exactly 4.6 pounds upon pickup.", "Clear Logistics Read — natural numbers"),
    ("Split long podcast tracks into 3-to-12-second clips so Whisper's 30-second window and Orpheus stay razor-sharp.", "Clear Instructional Read — clean hyphens & digits"),
    ("Strong westerly squalls swept swiftly across the rocky peninsula, splashing freezing spray over granite cliffs.", "Phonetic Clusters — crisp sw/sq/sp/cl sounds"),
    ("Introduced in 2021, low-rank adaptation lets you save an 80 MB adapter instead of duplicating a full 12 GB fine-tuned model.", "Clear Tech Narration — clean contrast"),
    ("Double-check version 0.14.0 in pyproject.toml, run pytest across all 85 unit tests, and tag the release cleanly.", "Crisp Developer Read — clear versions & names"),
)

# Extra hand-written lines for Pro tier expansion (pushing raw hand-written base corpus over 260+ unique lines
# before clean multi-axis narrative studio expansion scales seamlessly from 450 up to 1,200 unique clips!)
_PRO_EXTRA_ANCHOR_LINES: Tuple[Tuple[str, str], ...] = (
    ("A well-placed acoustic rug on a hardwood floor cuts harsh room reflections more effectively than you might ever guess.", "Podcast Anchor — practical & warm"),
    ("Every Saturday afternoon, the local chess club sets up wooden boards under the oak trees and welcomes complete newcomers.", "Podcast Anchor — warm storytelling"),
    ("You can hear genuine confidence when a narrator stops worrying about every tiny syllable and simply communicates the idea.", "Podcast Anchor — encouraging & poised"),
    ("Mixing roasted sweet potatoes with crispy chickpeas and smoky paprika makes one of the easiest sheet-pan dinners around.", "Podcast Anchor — cozy & upbeat"),
    ("One neat trick when learning a new guitar chord is practicing the silent transition between shapes for two minutes straight.", "Podcast Anchor — clear & helpful"),
    ("Early spring hikes always keep you guessing: warm sunshine on the south slope and crunchy patches of ice in the shade.", "Podcast Anchor — vivid & casual"),
    ("Good headphones reveal tiny mouth clicks and room fans right away, letting you fix them before recording fifty clips.", "Podcast Anchor — crisp & practical"),
    ("Visiting a small town's historical museum often reveals wild stories about local inventors you would never read online.", "Podcast Anchor — curious & warm"),
    ("Keeping your shoulders dropped and jaw relaxed while speaking immediately adds depth and ease to your recorded tone.", "Podcast Anchor — calm & coaching"),
    ("Freshly brewed pour-over coffee smells best during the first thirty-second bloom right as the grounds rise.", "Podcast Anchor — cozy & descriptive"),
    ("When you track your experiments in a tidy lab notebook, patterns that felt mysterious suddenly become obvious.", "Podcast Anchor — clear & thoughtful"),
    ("Walking along a quiet beach at low tide reveals smooth sea glass, tide pools, and tiny sandpipers racing the waves.", "Podcast Anchor — relaxed & vivid"),
    ("A simple desk timer set for twenty-five focused minutes can break procrastination on tasks you put off all week.", "Podcast Anchor — upbeat & practical"),
    ("Nothing brings back childhood memories faster than the smell of rain hitting hot summer asphalt for the first time.", "Podcast Anchor — warm & nostalgic"),
    ("Clear structure beats fancy vocabulary every time—if a friend understands it on the first listen, the writing works.", "Podcast Anchor — direct & friendly"),
    ("Watching classic black-and-white cinema reminds you how much emotion pure lighting and strong pacing can carry.", "Podcast Anchor — appreciative & smooth"),
    ("Adjusting your microphone gain so normal speech hovers near minus twelve decibels leaves plenty of headroom for laughs.", "Podcast Anchor — crisp & helpful"),
    ("Baking cinnamon rolls from scratch on a snowy morning turns the whole kitchen into everyone's favorite room.", "Podcast Anchor — warm & cozy"),
    ("Even a brief voice warm-up—humming gently for thirty seconds—smooths out morning rasp before your first take.", "Podcast Anchor — helpful & calm"),
    ("When a local orchestra tunes up before the curtain rises, that rising swirl of strings builds instant anticipation.", "Podcast Anchor — vivid & expressive"),
    ("Keeping a spare notebook in your jacket pocket catches half the good ideas that pop up while waiting in line.", "Podcast Anchor — casual & friendly"),
    ("The best technical demos show real results in the first thirty seconds instead of burying the payoff behind twenty slides.", "Podcast Anchor — punchy & clear"),
    ("Trimming just half a second of dead air from the start of every clip keeps TTS pacing crisp and responsive.", "Podcast Anchor — clear & steady"),
    ("Sitting by a window seat on a rainy afternoon train with a hot tea is practically built for deep reading.", "Podcast Anchor — cozy & relaxed"),
    ("Whenever you compare two training runs, changing only one variable at a time tells you what actually drove the win.", "Podcast Anchor — crisp & practical"),
    ("Growing heirloom tomatoes on a sunny patio rewards you with flavors grocery-store produce rarely comes close to matching.", "Podcast Anchor — warm & upbeat"),
    ("A calm, unhurried pace actually makes a speaker sound more energetic and authoritative than racing through sentences.", "Podcast Anchor — grounded & warm"),
    ("Exploring an unfamiliar neighborhood on foot without checking maps every block always leads to great street murals and cafés.", "Podcast Anchor — curious & upbeat"),
    ("Checking your waveform visually after a take lets you spot clipped peaks or dead silence in a single glance.", "Podcast Anchor — clear & helpful"),
    ("At the end of a long creative sprint, stepping back to admire what you shipped gives you real fuel for what comes next.", "Podcast Anchor — warm & proud"),
)


def _category_handcrafted_pool(cat_key: str) -> List[Tuple[str, str]]:
    extra = list(EXTRA_CORPUS_BY_CATEGORY.get(cat_key, ()))
    if cat_key == "podcast_anchor":
        return list(_PODCAST_ANCHOR_LINES) + list(_PRO_EXTRA_ANCHOR_LINES) + extra
    if cat_key == "expressive_energy":
        return list(_EXPRESSIVE_ENERGY_LINES) + extra
    if cat_key == "questions_curiosity":
        return list(_QUESTIONS_CURIOSITY_LINES) + extra
    if cat_key == "playful_nuance":
        return list(_PLAYFUL_NUANCE_LINES) + extra
    if cat_key == "orpheus_tags":
        return list(_ORPHEUS_TAG_LINES) + extra
    if cat_key == "dramatic_story":
        return list(_DRAMATIC_STORY_LINES) + extra
    if cat_key == "phonetic_numbers":
        return list(_PHONETIC_NUMBERS_LINES) + extra
    return extra


def _expand_category_lines(
    cat_key: str,
    needed: int,
    seen_lower: Set[str],
    *,
    allow_expressive_tags: bool = True,
) -> List[Tuple[str, str]]:
    """Return up to `needed` 100% unique, hand-crafted natural (text, delivery_cue) lines for `cat_key`."""
    out: List[Tuple[str, str]] = []
    for text, cue in _category_handcrafted_pool(cat_key):
        if len(out) >= needed:
            return out
        if not allow_expressive_tags and _EXPRESSIVE_TAG_RE.search(text):
            continue
        norm = text.strip().lower()
        if norm and norm not in seen_lower:
            seen_lower.add(norm)
            out.append((text.strip(), cue))
    return out


def generate_tier_raw_entries(
    tier: VoiceDatasetTier | str,
    *,
    num_lines: Optional[int] = None,
    exclude_texts: Optional[Sequence[str]] = None,
    include_expressive_tags: bool = True,
) -> List[Tuple[str, str, str, str]]:
    """Generate unique (category_key, category_label, text, delivery_cue) entries for Medium or Pro tiers.

    Note: For VoiceDatasetTier.BASE, dataset_builder.py uses the original VOICE_SCRIPT_CATEGORIES
    directly to preserve 100% backwards compatibility with existing scripts and tests.
    """
    spec = get_voice_tier_spec(tier)
    max_allowed = 1200 if num_lines is not None else spec.max_clips
    target = int(num_lines) if num_lines is not None else spec.default_clips
    target = max(1, min(max_allowed, target))

    seen_lower: Set[str] = {str(t).strip().lower() for t in (exclude_texts or ()) if str(t).strip()}

    cats = [c for c in spec.categories if include_expressive_tags or c.key != "orpheus_tags"]
    if not cats:
        cats = list(spec.categories)
    total_w = sum(c.weight for c in cats) or 1.0

    # Compute exact per-category quotas proportional to tier weights
    quotas: Dict[str, int] = {}
    remaining = target
    for i, cat in enumerate(cats):
        if i == len(cats) - 1:
            q = max(0, remaining)
        else:
            norm_w = cat.weight / total_w
            q = max(1, int(round(target * norm_w))) if target >= len(cats) else (1 if remaining > 0 else 0)
            q = min(q, remaining)
        quotas[cat.key] = q
        remaining -= q

    # Pull unique lines per category
    per_cat: Dict[str, List[Tuple[str, str, str, str]]] = {}
    for cat in cats:
        pairs = _expand_category_lines(
            cat.key,
            quotas[cat.key],
            seen_lower,
            allow_expressive_tags=include_expressive_tags,
        )
        per_cat[cat.key] = [(cat.key, cat.label, txt, cue) for txt, cue in pairs]

    # Top up across remaining categories (and full Pro pool if needed) so untagged requests always hit exact target
    total_got = sum(len(v) for v in per_cat.values())
    if total_got < target:
        fallback_cats = list(cats)
        seen_cat_keys = {c.key for c in fallback_cats}
        for pro_cat in TIER_SPECS[VoiceDatasetTier.PRO].categories:
            if pro_cat.key not in seen_cat_keys and (include_expressive_tags or pro_cat.key != "orpheus_tags"):
                fallback_cats.append(pro_cat)
                seen_cat_keys.add(pro_cat.key)
        for cat in fallback_cats:
            shortfall = target - total_got
            if shortfall <= 0:
                break
            extra = _expand_category_lines(
                cat.key,
                shortfall,
                seen_lower,
                allow_expressive_tags=include_expressive_tags,
            )
            if extra:
                if cat.key not in per_cat:
                    per_cat[cat.key] = []
                    cats.append(cat)
                per_cat[cat.key].extend((cat.key, cat.label, txt, cue) for txt, cue in extra)
                total_got += len(extra)

    # Interleave categories smoothly in small blocks so recording feels varied and lively (not 120 anchor lines in a row!)
    interleaved: List[Tuple[str, str, str, str]] = []
    cursors = {cat.key: 0 for cat in cats}
    # Chunk sizes keep ~60/40 cadence naturally while grouping 2-3 anchor lines per expressive line
    chunk_map = {cat.key: (3 if cat.key == "podcast_anchor" else 1) for cat in cats}
    while len(interleaved) < target:
        progressed = False
        for cat in cats:
            lst = per_cat[cat.key]
            cur = cursors[cat.key]
            if cur >= len(lst):
                continue
            take = min(chunk_map[cat.key], len(lst) - cur, target - len(interleaved))
            if take > 0:
                interleaved.extend(lst[cur : cur + take])
                cursors[cat.key] = cur + take
                progressed = True
            if len(interleaved) >= target:
                break
        if not progressed:
            break

    return interleaved[:target]
