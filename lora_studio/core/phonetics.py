"""Offline plain-English Phonetic Helper, Pacing Guide, and Sound-Group Analyzer for LoRA Studio.

Uses the offline 126,000+ word CMU Pronouncing Dictionary (plus curated overrides and a rule-based fallback)
to convert EVERY word in a sentence into clear, plain-English phonetic respelling with CAPS on stressed syllables.
Strictly display-only hints that NEVER modify saved `.txt` or `metadata.csv` transcripts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PronunciationHint:
    """Plain-English pronunciation callout for a word, acronym, number, or custom term."""

    word: str
    respelling: str
    source: str = "lexicon"  # "custom" | "lexicon" | "number" | "acronym"

    @property
    def display_chip(self) -> str:
        return f"{self.word} → {self.respelling}"


@dataclass(frozen=True)
class SoundGroupSpec:
    """One English phonetic / prosody family tracked for recording coverage."""

    key: str
    label: str
    short_label: str
    examples: str
    description: str


@dataclass
class LinePhoneticAnalysis:
    """Complete display-only pronunciation, pacing, and phonetic analysis for a teleprompter sentence."""

    original_text: str
    hints: List[PronunciationHint] = field(default_factory=list)
    pacing_guide: str = ""
    has_pauses: bool = False
    tag_tips: List[str] = field(default_factory=list)
    sound_groups: List[str] = field(default_factory=list)
    sound_group_labels: List[str] = field(default_factory=list)
    tts_clean_text: str = ""
    spoken_guide: str = ""
    spoken_segments: List[Tuple[str, str]] = field(default_factory=list)
    rhythm_and_style_tip: str = ""


@dataclass
class PhoneticCoverageSummary:
    """Coverage across key English sound groups computed over recorded clips."""

    covered_counts: Dict[str, int]
    covered_groups: List[SoundGroupSpec]
    missing_groups: List[SoundGroupSpec]
    recorded_clip_count: int

    @property
    def total_groups(self) -> int:
        return len(self.covered_groups) + len(self.missing_groups)

    @property
    def covered_total(self) -> int:
        return len(self.covered_groups)


# ---------------------------------------------------------------------------
# Sound Group Definitions
# ---------------------------------------------------------------------------

SOUND_GROUPS: Tuple[SoundGroupSpec, ...] = (
    SoundGroupSpec(
        key="plosives",
        label="Plosives (p / b / t / d / k / g)",
        short_label="Plosives (p/b/t/d/k/g)",
        examples="paper, crisp, bright, clock",
        description="Crisp burst consonants that anchor speech intelligibility and mic pop control.",
    ),
    SoundGroupSpec(
        key="fricatives",
        label="Fricatives (th / sh / zh / f / v)",
        short_label="Fricatives (th/sh/zh)",
        examples="think, rhythm, fresh, measure, vision",
        description="Continuous airflow consonants and sibilants that give a voice its crisp texture.",
    ),
    SoundGroupSpec(
        key="liquids",
        label="Liquids & Glides (r / l)",
        short_label="Liquids (r/l)",
        examples="clear, rolling, brilliant, melody",
        description="Resonant tongue glides that carry much of a speaker's personal vocal timbre.",
    ),
    SoundGroupSpec(
        key="diphthongs",
        label="Diphthongs (oi / ou / ow / ai)",
        short_label="Diphthongs (oi/ow/ai)",
        examples="voice, sourdough, bright, noise",
        description="Two-target gliding vowels essential for natural accent and warmth.",
    ),
    SoundGroupSpec(
        key="clusters",
        label="Consonant Clusters (str / spl / cr / tr)",
        short_label="Clusters (str/tr/cr)",
        examples="stream, crisp, practice, strength",
        description="Tightly stacked consonants that prevent slurring in cloned speech.",
    ),
    SoundGroupSpec(
        key="questions",
        label="Rising Questions (?)",
        short_label="Questions (?)",
        examples="Wait—did you hear that?",
        description="Upward pitch intonation at sentence boundaries for conversational questions.",
    ),
    SoundGroupSpec(
        key="numbers",
        label="Numbers, Times & Acronyms",
        short_label="Numbers & Acronyms",
        examples="9:30, $42, 16-bit, GPU",
        description="Digits, prices, timestamps, percentages, and spelled-out acronyms.",
    ),
    SoundGroupSpec(
        key="expressive",
        label="Pauses, Cadence & Expressive Tags",
        short_label="Cadence & Expression",
        examples="em-dash —, ellipsis …, !, <chuckle>",
        description="Natural breath pauses, emphatic rhythm shifts, and expressive vocalizations.",
    ),
)

SOUND_GROUP_MAP: Dict[str, SoundGroupSpec] = {g.key: g for g in SOUND_GROUPS}


# ---------------------------------------------------------------------------
# Curated Plain-English Pronunciation Lexicon (CAPS = stressed syllable)
# ---------------------------------------------------------------------------

PHONETIC_LEXICON: Dict[str, str] = {
    # Core requested examples & LoRA / AI / Audio terms
    "biscotti": "bis-KOT-ee",
    "sourdough": "SOW-er-doh",
    "café": "ka-FAY",
    "cafés": "ka-FAYZ",
    "cafe": "ka-FAY",
    "cafes": "ka-FAYZ",
    "cadence": "KAY-dens",
    "cadences": "KAY-den-siz",
    "acoustics": "uh-KOO-stiks",
    "acoustic": "uh-KOO-stik",
    "nuance": "NOO-ahns",
    "nuances": "NOO-ahn-siz",
    "nuanced": "NOO-ahnst",
    "lora": "LOH-rah",
    "loras": "LOH-rahz",
    "qlora": "Q-LOH-rah",
    "orpheus": "OR-fee-us",
    "wav": "wave",
    "wavs": "waves",
    "dbfs": "D-B-F-S",
    "gpu": "G-P-U",
    "gpus": "G-P-Uz",
    "vram": "VEE-ram",
    "cuda": "KOO-dah",
    "snac": "snack",
    "jsonl": "JAY-sawn-L",
    "json": "JAY-sawn",
    "csv": "C-S-V",
    "pcm": "P-C-M",
    "rms": "R-M-S",
    "tts": "T-T-S",
    "asr": "A-S-R",
    "llm": "L-L-M",
    "llms": "L-L-Mz",
    "xlr": "X-L-R",
    "usb": "U-S-B",
    "usb-c": "U-S-B-C",
    "usps": "U-S-P-S",
    "rsvp": "R-S-V-P",
    "http": "H-T-T-P",
    "https": "H-T-T-P-S",
    "api": "A-P-I",
    "apis": "A-P-Iz",
    "nf4": "N-F-four",
    "rtx": "R-T-X",
    "cpu": "C-P-U",
    "pdf": "P-D-F",
    "nasa": "NAH-sah",
    "khz": "KIL-oh-hertz",
    "hz": "hertz",
    "gb": "GIG-uh-bytes",
    "mb": "MEG-uh-bytes",
    "peft": "peft",
    "gguf": "G-G-U-F",
    "sdxl": "S-D-X-L",
    "pytorch": "PIE-torch",
    "speecht5": "speech-T-five",
    "qwen": "kwen",
    "llama": "LAH-mah",
    "bfloat16": "B-float sixteen",
    "bf16": "B-F sixteen",
    "fp16": "F-P sixteen",
    "fp32": "F-P thirty-two",
    "epoch": "EP-uk",
    "epochs": "EP-uks",
    "cache": "kash",
    "cached": "kasht",
    "caching": "KASH-ing",
    "latent": "LAY-tent",
    "latents": "LAY-tents",
    "quantize": "KWON-tyze",
    "quantized": "KWON-tyzd",
    "quantization": "kwon-tih-ZAY-shun",
    "gradient": "GRAY-dee-ent",
    "gradients": "GRAY-dee-ents",
    "deterministic": "dee-ter-mih-NIS-tik",
    "asynchronous": "ay-SINK-ruh-nus",
    "heuristic": "hyoo-RIS-tik",
    "telemetry": "tuh-LEM-uh-tree",
    "calibration": "kal-uh-BRAY-shun",
    "codebooks": "KOHD-books",
    "tokenizer": "TOH-ken-eye-zer",
    "parameters": "puh-RAM-uh-terz",
    # Voice / Linguistics / Music terms
    "prosody": "PROS-uh-dee",
    "timbre": "TAM-ber",
    "phoneme": "FOH-neem",
    "phonemes": "FOH-neemz",
    "phonetic": "fuh-NET-ik",
    "phonetically": "fuh-NET-ik-lee",
    "enunciation": "ee-nun-see-AY-shun",
    "intonation": "in-toh-NAY-shun",
    "sibilance": "SIB-ih-lens",
    "plosive": "PLOH-siv",
    "plosives": "PLOH-sivz",
    "fricative": "FRIK-uh-tiv",
    "fricatives": "FRIK-uh-tivz",
    "resonance": "REZ-uh-nens",
    "resonant": "REZ-uh-nent",
    "rhythm": "RITH-um",
    "rhythmic": "RITH-mik",
    "crescendo": "kruh-SHEN-doh",
    "staccato": "stuh-KAH-toh",
    "legato": "luh-GAH-toh",
    "symphony": "SIM-fuh-nee",
    # Everyday tricky words & loanwords (including ones in LoRA Studio scripts)
    "espresso": "es-PRES-oh",
    "cappuccino": "kap-oo-CHEE-noh",
    "croissant": "kwah-SAHN",
    "croissants": "kwah-SAHNZ",
    "quiche": "keesh",
    "gnocchi": "NYOH-kee",
    "bruschetta": "broo-SKET-ah",
    "charcuterie": "shar-KOO-ter-ee",
    "pistachio": "pih-STASH-ee-oh",
    "pistachios": "pih-STASH-ee-ohz",
    "quinoa": "KEEN-wah",
    "zucchini": "zoo-KEE-nee",
    "terracotta": "tair-uh-KOT-ah",
    "turquoise": "TUR-kwoyz",
    "boulevard": "BOOL-uh-vard",
    "brochure": "broh-SHOOR",
    "brochures": "broh-SHOORZ",
    "conservatory": "kun-SUR-vuh-tor-ee",
    "authoritative": "uh-THOR-ih-tay-tiv",
    "anecdote": "AN-ik-doht",
    "anecdotes": "AN-ik-dohts",
    "subtle": "SUT-ul",
    "subtly": "SUT-lee",
    "subtlety": "SUT-ul-tee",
    "debris": "duh-BREE",
    "genre": "ZHAHN-ruh",
    "genres": "ZHAHN-ruhz",
    "epitome": "ih-PIT-uh-mee",
    "hyperbole": "hy-PUR-buh-lee",
    "facade": "fuh-SAHD",
    "façade": "fuh-SAHD",
    "naive": "nah-EEV",
    "naïve": "nah-EEV",
    "rendezvous": "RAHN-day-voo",
    "entrepreneur": "ahn-truh-pruh-NUR",
    "chassis": "SHAS-ee",
    "colonel": "KUR-nul",
    "mischievous": "MIS-chuh-vus",
    "repertoire": "REP-er-twahr",
    "camaraderie": "kah-muh-RAH-der-ee",
    "serendipity": "sair-en-DIP-ih-tee",
    "ubiquitous": "yoo-BIK-wih-tus",
    "colloquial": "kuh-LOH-kwee-ul",
    "connoisseur": "kon-uh-SUR",
    "archipelago": "ar-kih-PEL-uh-goh",
    "kaleidoscope": "kuh-LY-duh-skohp",
    "labyrinth": "LAB-uh-rinth",
    "silhouette": "sil-oo-ET",
    "vignette": "vin-YET",
    "soliloquy": "suh-LIL-uh-kwee",
    "camembert": "KAM-em-bair",
    "meringue": "muh-RANG",
    "worcestershire": "WOO-ster-sher",
    "espresso's": "es-PRES-ohz",
    "botanical": "buh-TAN-ih-kul",
    "cobblestone": "KOB-ul-stohn",
    "craftsmanship": "KRAFTS-mun-ship",
    "documentary": "dok-yoo-MEN-tuh-ree",
    "simultaneously": "sy-mul-TAY-nee-us-lee",
    "simultaneous": "sy-mul-TAY-nee-us",
    "unpredictable": "un-prih-DIK-tuh-bul",
    "enthusiastic": "en-thoo-zee-AS-tik",
    "extraordinary": "ik-STROR-dih-nair-ee",
    "phenomenon": "fuh-NOM-uh-non",
    "itinerary": "eye-TIN-uh-rair-ee",
    "specifically": "spuh-SIF-ik-lee",
    "particularly": "par-TIK-yoo-ler-lee",
    "comfortable": "KUMF-ter-bul",
    "february": "FEB-yoo-air-ee",
    "wednesday": "WENZ-day",
    "library": "LY-brair-ee",
    "schedule": "SKEJ-ool",
    "literally": "LIT-er-uh-lee",
    "probably": "PROB-uh-blee",
    "thorough": "THUR-oh",
    "thoroughly": "THUR-oh-lee",
    "gauge": "gayj",
    "queue": "kyoo",
    "choir": "kwire",
    "chaos": "KAY-os",
    "chaotic": "kay-OT-ik",
    "aesthetic": "es-THET-ik",
    "aesthetics": "es-THET-iks",
    "albeit": "awl-BEE-it",
    "archive": "AR-kyve",
    "archives": "AR-kyvz",
    "chameleon": "kuh-MEEL-yun",
    "cinnamon": "SIN-uh-mun",
    "draught": "draft",
    "fiancé": "fee-ahn-SAY",
    "fiancée": "fee-ahn-SAY",
    "faux": "foh",
    "gourmet": "goor-MAY",
    "homage": "OH-mahzh",
    "lingerie": "lahn-zhuh-RAY",
    "memoir": "MEM-wahr",
    "niche": "neesh",
    "paradigm": "PAIR-uh-dyme",
    "plateau": "pla-TOH",
    "pneumonia": "noo-MOHN-yah",
    "pseudonym": "SOO-doh-nim",
    "rapport": "ruh-POR",
    "regime": "ruh-ZHEEM",
    "résumé": "REZ-oo-may",
    "sabotage": "SAB-uh-tahzh",
    "segue": "SEG-way",
    "suite": "sweet",
    "trough": "trawf",
    "valet": "va-LAY",
    "vehement": "VEE-uh-ment",
    "zealous": "ZEL-us",
}

EXPRESSIVE_TAG_TIPS: Dict[str, str] = {
    "<chuckle>": "<chuckle>: Soft 1-beat warm chuckle right at the tag — keep smiling into the next words.",
    "<laugh>": "<laugh>: Relaxed natural laugh — stay slightly back from the mic so peaks don't clip.",
    "<sigh>": "<sigh>: Gentle relaxed exhale — drop pitch slightly and angle slightly off-mic.",
    "<gasp>": "<gasp>: Quick light intake of breath — surprised and crisp, not overly loud.",
    "<yawn>": "<yawn>: Soft sleepy yawn — keep tone relaxed and conversational.",
    "<cough>": "<cough>: Brief light throat-clear — turn slightly off-axis from the mic.",
    "<snicker>": "<snicker>: Playful muffled half-laugh — amused and low-key.",
    "<groan>": "<groan>: Playful exasperated groan — light and expressive.",
}


# ---------------------------------------------------------------------------
# Custom Term = Pronunciation Hint Parsing (Strips hints from transcripts!)
# ---------------------------------------------------------------------------


def parse_custom_terms(raw_terms: Sequence[str] | str | None) -> Tuple[List[str], Dict[str, str]]:
    """Parse Stage 3 Custom Words supporting optional `Term = PRON-un-see-AY-shun` pairs.

    Returns:
      - `clean_terms`: list of pure surface terms (with any `= HINT` stripped) for transcripts
      - `custom_hints`: mapping of lowercase term -> user-supplied pronunciation hint
    """
    if raw_terms is None:
        return ([], {})
    items = raw_terms.split(",") if isinstance(raw_terms, str) else list(raw_terms)

    clean_terms: List[str] = []
    custom_hints: Dict[str, str] = {}
    seen_lower: set[str] = set()

    for raw in items:
        entry = str(raw).strip()
        if not entry:
            continue
        if "=" in entry:
            term_part, hint_part = entry.split("=", 1)
            term = term_part.strip()
            hint = hint_part.strip()
            if not term:
                continue
            if hint:
                custom_hints[term.lower()] = hint
        else:
            term = entry

        key = term.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            clean_terms.append(term)

    return (clean_terms, custom_hints)


def strip_custom_term_hints(raw_terms: Sequence[str] | str | None) -> List[str]:
    """Return ONLY the clean term names (stripping `= HINT`) so transcripts never contain phonetic hints."""
    clean_terms, _ = parse_custom_terms(raw_terms)
    return clean_terms


# ---------------------------------------------------------------------------
# Pure-Python Number / Currency / Time / Percentage Spoken Converter
# ---------------------------------------------------------------------------

_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_ORDINAL_IRREG = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}


def int_to_spoken_words(n: int) -> str:
    """Convert an integer (-999,999..999,999) into natural spoken English words."""
    if n < 0:
        return "minus " + int_to_spoken_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return _TENS[tens] if rem == 0 else f"{_TENS[tens]}-{_ONES[rem]}"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        base = f"{_ONES[hundreds]} hundred"
        return base if rem == 0 else f"{base} {int_to_spoken_words(rem)}"
    if n < 1_000_000:
        thousands, rem = divmod(n, 1000)
        base = f"{int_to_spoken_words(thousands)} thousand"
        return base if rem == 0 else f"{base} {int_to_spoken_words(rem)}"
    return " ".join(_ONES[int(ch)] for ch in str(n) if ch.isdigit())


def _ordinal_to_words(n: int) -> str:
    card = int_to_spoken_words(n)
    if "-" in card:
        head, tail = card.rsplit("-", 1)
        sep = "-"
    elif " " in card:
        head, tail = card.rsplit(" ", 1)
        sep = " "
    else:
        head, tail, sep = "", card, ""

    if tail in _ORDINAL_IRREG:
        ord_tail = _ORDINAL_IRREG[tail]
    elif tail.endswith("y"):
        ord_tail = tail[:-1] + "ieth"
    else:
        ord_tail = tail + "th"
    return f"{head}{sep}{ord_tail}" if head else ord_tail


def _digits_spaced(digits: str) -> str:
    return " ".join(_ONES[int(d)] for d in digits if d.isdigit())


def _year_to_words(year: int) -> str:
    if 2000 <= year <= 2009:
        rem = year - 2000
        return "two thousand" if rem == 0 else f"two thousand {_ONES[rem]}"
    hi, lo = divmod(year, 100)
    if lo == 0:
        return f"{int_to_spoken_words(hi)} hundred"
    if lo < 10:
        return f"{int_to_spoken_words(hi)} oh {_ONES[lo]}"
    return f"{int_to_spoken_words(hi)} {int_to_spoken_words(lo)}"


def _speak_decimal_str(num_str: str) -> str:
    neg = num_str.startswith("-")
    clean = num_str.lstrip("+-").replace(",", "")
    prefix = "minus " if neg else ""
    if "." in clean:
        whole_s, frac_s = clean.split(".", 1)
        whole_w = int_to_spoken_words(int(whole_s)) if whole_s else "zero"
        frac_w = _digits_spaced(frac_s)
        return f"{prefix}{whole_w} point {frac_w}"
    return f"{prefix}{int_to_spoken_words(int(clean))}"


def _format_number_or_symbol_token(raw_token: str) -> Optional[str]:
    """Return spoken plain-English respelling for times, currency, percentages, ordinals, decimals, or numbers."""
    tok = raw_token.strip()
    if not tok:
        return None

    # 1. Currency: $42, $48.75, $1,250
    m_cur = re.fullmatch(r"\$([0-9]{1,3}(?:,[0-9]{3})*|[0-9]+)(?:\.([0-9]{1,2}))?", tok)
    if m_cur:
        dollars = int(m_cur.group(1).replace(",", ""))
        cents_str = m_cur.group(2)
        d_word = int_to_spoken_words(dollars)
        d_unit = "dollar" if dollars == 1 else "dollars"
        if cents_str is None:
            return f"{d_word} {d_unit}"
        cents = int(cents_str.ljust(2, "0"))
        if cents == 0:
            return f"{d_word} {d_unit}"
        c_word = int_to_spoken_words(cents)
        c_unit = "cent" if cents == 1 else "cents"
        return f"{d_word} {d_unit} and {c_word} {c_unit}"

    # 2. Clock time: 9:30, 10:05, 6:00
    m_time = re.fullmatch(r"([0-2]?\d):([0-5]\d)", tok)
    if m_time:
        hr = int(m_time.group(1))
        mn = int(m_time.group(2))
        if 0 <= hr <= 23:
            hr_word = int_to_spoken_words(hr)
            if mn == 0:
                return f"{hr_word} o'clock"
            if mn < 10:
                return f"{hr_word} oh {_ONES[mn]}"
            return f"{hr_word} {int_to_spoken_words(mn)}"

    # 3. Percentage: 12.5%, 15%
    m_pct = re.fullmatch(r"(-?\d+(?:\.\d+)?)%", tok)
    if m_pct:
        return f"{_speak_decimal_str(m_pct.group(1))} percent"

    # 4. Model size / parameter shorthand: 3B, 7B, 70B
    m_size = re.fullmatch(r"(\d+(?:\.\d+)?)([BMK])", tok)
    if m_size:
        unit_map = {"B": "billion", "M": "million", "K": "thousand"}
        return f"{_speak_decimal_str(m_size.group(1))} {m_size.group(2)} ({_speak_decimal_str(m_size.group(1))} {unit_map[m_size.group(2)]})"

    # 5. Ordinal: 1st, 2nd, 3rd, 14th
    m_ord = re.fullmatch(r"(\d+)(?:st|nd|rd|th)", tok, re.IGNORECASE)
    if m_ord:
        return _ordinal_to_words(int(m_ord.group(1)))

    # 6. Hyphenated bit/second/unit numbers: 16-bit, 4-bit, 30-second
    m_hyph = re.fullmatch(r"(\d+)-([A-Za-z]+)", tok)
    if m_hyph:
        return f"{int_to_spoken_words(int(m_hyph.group(1)))}-{m_hyph.group(2).lower()}"

    # 7. Version string: v3, 0.14.0
    m_ver = re.fullmatch(r"v(\d+(?:\.\d+)*)", tok, re.IGNORECASE)
    if m_ver:
        parts = [int_to_spoken_words(int(p)) for p in m_ver.group(1).split(".")]
        return "version " + " point ".join(parts)
    if re.fullmatch(r"\d+\.\d+\.\d+", tok):
        parts = [int_to_spoken_words(int(p)) for p in tok.split(".")]
        return " point ".join(parts)

    # 8. ISO date: 2026-11-08
    m_iso = re.fullmatch(r"((?:19|20)\d{2})-(\d{2})-(\d{2})", tok)
    if m_iso:
        months = (
            "", "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        )
        yr, mo, dy = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        if 1 <= mo <= 12 and 1 <= dy <= 31:
            return f"{months[mo]} {_ordinal_to_words(dy)}, {_year_to_words(yr)}"

    # 9. Negative / Decimal number: -18, -18.0, 0.62, 19.4
    m_dec = re.fullmatch(r"-?\d+\.\d+", tok)
    if m_dec:
        return _speak_decimal_str(tok)

    # 10. Plain integer (skip trivial 1-99 everyday numbers like 12 or 80; speak negatives, years, and 100+)
    m_int = re.fullmatch(r"(-?)(\d{1,3}(?:,\d{3})*|\d+)", tok)
    if m_int:
        sign = m_int.group(1)
        raw_digits = m_int.group(2).replace(",", "")
        val = int(raw_digits)
        if sign == "-":
            return f"minus {int_to_spoken_words(val)}"
        if 1900 <= val <= 2099 and "," not in m_int.group(2):
            return _year_to_words(val)
        if val >= 100:
            return int_to_spoken_words(val)

    return None


# ---------------------------------------------------------------------------
# Pacing Guide & Tag Tips
# ---------------------------------------------------------------------------

_TAG_RE = re.compile(r"<([a-zA-Z]+)>")


def build_pacing_guide(text: str) -> Tuple[str, bool]:
    """Return a display-only pacing view inserting light `/` pause markers at commas, em-dashes, and ellipses."""
    if not text or not text.strip():
        return ("", False)

    guided = text.strip()
    original = guided
    # Em-dash or double hyphen -> brief beat pause
    guided = re.sub(r"\s*—\s*", " — / ", guided)
    guided = re.sub(r"\s*--\s*", " — / ", guided)
    # Ellipsis -> lingering pause
    guided = re.sub(r"\.{3}\s*", "… / ", guided)
    guided = re.sub(r"…\s*", "… / ", guided)
    # Comma / semicolon / colon (not inside clock times like 9:30 or numbers like 1,200)
    guided = re.sub(r",(?!\d)\s*", ", / ", guided)
    guided = re.sub(r";\s*", "; / ", guided)
    guided = re.sub(r":(?!\d)\s*", ": / ", guided)
    # Clean up duplicate slashes or trailing slash
    guided = re.sub(r"(\s*/\s*){2,}", " / ", guided)
    guided = re.sub(r"\s*/\s*$", "", guided)
    guided = re.sub(r"\s{2,}", " ", guided).strip()
    has_pauses = "/" in guided and guided != original
    return (guided, has_pauses)


def extract_tag_tips(text: str) -> List[str]:
    """Return concise performance tips for any Orpheus expressive tags found in the sentence."""
    tips: List[str] = []
    seen: set[str] = set()
    for match in _TAG_RE.finditer(text):
        tag = f"<{match.group(1).lower()}>"
        if tag in seen:
            continue
        seen.add(tag)
        if tag in EXPRESSIVE_TAG_TIPS:
            tips.append(EXPRESSIVE_TAG_TIPS[tag])
        else:
            tips.append(f"{tag}: Perform this vocal cue naturally right where the tag sits.")
    return tips


def clean_text_for_tts(text: str) -> str:
    """Strip inline markup tags like `<chuckle>` so OS Text-to-Speech reads only spoken words."""
    cleaned = _TAG_RE.sub(" ", text or "")
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


# ---------------------------------------------------------------------------
# English Sound-Group Detection & Coverage Tracking
# ---------------------------------------------------------------------------

_CLUSTER_RE = re.compile(
    r"\b(?:str|spr|spl|scr|shr|thr|chr|squ|bl|br|cl|cr|dr|fl|fr|gl|gr|pl|pr|sc|sk|sl|sm|sn|sp|st|sw|tr|tw)|"
    r"(?:ct|ft|lt|mp|nd|nk|nt|pt|sk|sp|st|xt)\b",
    re.IGNORECASE,
)
_FRICATIVE_RE = re.compile(
    r"(?:th|sh|ch|ph|gh|zh|tion|sion|sure|sual)|[fvsz]",
    re.IGNORECASE,
)
_STRONG_FRICATIVE_RE = re.compile(
    r"(?:th|sh|zh|tion|sion|sure|sual|\b[fv]\w*)",
    re.IGNORECASE,
)
_DIPHTHONG_RE = re.compile(
    r"(?:oi|oy|ou|ow|igh|ai|ay|ei|ey|au|aw|ear|air|our|ire)",
    re.IGNORECASE,
)
_NUMBER_SYMBOL_RE = re.compile(r"(?:\d|\$\d|%|\b[A-Z]{2,5}\b)")
_PLOSIVE_RE = re.compile(r"[pbtkdg]", re.IGNORECASE)
_LIQUID_RE = re.compile(r"[rl]", re.IGNORECASE)


def detect_sound_groups(text: str) -> List[str]:
    """Identify which English phonetic & prosody families a sentence practices."""
    if not text or not text.strip():
        return []
    plain = clean_text_for_tts(text)
    found: List[str] = []

    if len(_PLOSIVE_RE.findall(plain)) >= 3:
        found.append("plosives")
    if _STRONG_FRICATIVE_RE.search(plain):
        found.append("fricatives")
    if len(_LIQUID_RE.findall(plain)) >= 2:
        found.append("liquids")
    if _DIPHTHONG_RE.search(plain):
        found.append("diphthongs")
    if _CLUSTER_RE.search(plain):
        found.append("clusters")
    if "?" in plain:
        found.append("questions")
    if _NUMBER_SYMBOL_RE.search(plain):
        found.append("numbers")
    if any(mark in text for mark in ("—", "--", "...", "…", "!")) or bool(_TAG_RE.search(text)):
        found.append("expressive")

    return found


def compute_phonetic_coverage(recorded_texts: Iterable[str]) -> PhoneticCoverageSummary:
    """Compute overall English sound-group coverage across all recorded clips."""
    counts: Dict[str, int] = {g.key: 0 for g in SOUND_GROUPS}
    clip_count = 0
    for txt in recorded_texts:
        if not txt or not str(txt).strip():
            continue
        clip_count += 1
        for key in detect_sound_groups(str(txt)):
            if key in counts:
                counts[key] += 1

    covered = [g for g in SOUND_GROUPS if counts[g.key] > 0]
    missing = [g for g in SOUND_GROUPS if counts[g.key] == 0]
    return PhoneticCoverageSummary(
        covered_counts=counts,
        covered_groups=covered,
        missing_groups=missing,
        recorded_clip_count=clip_count,
    )


# ---------------------------------------------------------------------------
# Main Line Analyzer
# ---------------------------------------------------------------------------

# Matches currency, times, percentages, ISO dates, hyphenated number-words, decimals, integers,
# hyphenated acronyms/words, and accented words.
_TOKEN_RE = re.compile(
    r"\$[0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]{1,2})?|"
    r"\$[0-9]+(?:\.[0-9]{1,2})?|"
    r"[0-2]?\d:[0-5]\d|"
    r"-?\d+(?:\.\d+)?%|"
    r"(?:19|20)\d{2}-\d{2}-\d{2}|"
    r"\d+\.\d+\.\d+|"
    r"\d+(?:\.\d+)?[BMK]\b|"
    r"\d+(?:st|nd|rd|th)\b|"
    r"\d+-[A-Za-z]+|"
    r"v\d+(?:\.\d+)*\b|"
    r"-?\d+\.\d+|"
    r"-?\d{1,3}(?:,\d{3})+|-?\d+|"
    r"[A-Za-zÀ-ÿ]+(?:-[A-Za-zÀ-ÿ0-9]+)*(?:'[A-Za-z]+)?"
)

_COMMON_UPPER_IGNORE = {"I", "A", "OK", "AM", "PM", "US", "UK", "TV", "ID", "DO", "NO", "SO", "GO", "TO", "IN", "ON", "OR", "IF", "IT", "IS", "AT", "BY", "OF", "AN", "AS", "BE", "WE", "HE", "ME", "MY", "UP"}


_INLINE_TAG_CUES: Dict[str, str] = {
    "<chuckle>": "(soft chuckle)",
    "<laugh>": "(natural laugh)",
    "<sigh>": "(gentle sigh)",
    "<gasp>": "(quick gasp)",
    "<yawn>": "(soft yawn)",
    "<cough>": "(light cough)",
    "<snicker>": "(playful snicker)",
    "<groan>": "(light groan)",
}


# ---------------------------------------------------------------------------
# Full-English Word-by-Word Phonetic Respelling (CMUdict 126k+ + Fallback)
# ---------------------------------------------------------------------------

_CMU_DICT_CACHE: Optional[Dict[str, List[List[str]]]] = None


def _get_cmudict() -> Dict[str, List[List[str]]]:
    """Lazily load the offline 126k-word CMU Pronouncing Dictionary once per process."""
    global _CMU_DICT_CACHE
    if _CMU_DICT_CACHE is None:
        try:
            import cmudict  # type: ignore

            _CMU_DICT_CACHE = cmudict.dict()
        except Exception:
            _CMU_DICT_CACHE = {}
    return _CMU_DICT_CACHE


# High-frequency everyday words & contractions tuned for effortless natural reading
_EVERYDAY_PHONETIC_OVERRIDES: Dict[str, str] = {
    "a": "uh",
    "an": "an",
    "the": "thuh",
    "to": "too",
    "of": "uv",
    "for": "for",
    "from": "frum",
    "with": "with",
    "at": "at",
    "in": "in",
    "on": "on",
    "by": "by",
    "as": "az",
    "is": "iz",
    "was": "wuz",
    "were": "wur",
    "are": "ar",
    "be": "bee",
    "been": "bin",
    "have": "hav",
    "has": "haz",
    "had": "had",
    "do": "doo",
    "does": "duz",
    "did": "did",
    "done": "dun",
    "i": "eye",
    "i'm": "eyem",
    "i've": "eyev",
    "i'll": "eyel",
    "i'd": "eyed",
    "you": "yoo",
    "you're": "yoor",
    "you've": "yoov",
    "you'll": "yool",
    "you'd": "yood",
    "your": "yor",
    "we": "wee",
    "we're": "weer",
    "we've": "weev",
    "we'll": "weel",
    "they": "thay",
    "they're": "thair",
    "they've": "thayv",
    "they'll": "thayl",
    "their": "thair",
    "there": "thair",
    "there's": "thairz",
    "here": "heer",
    "here's": "heerz",
    "where": "wair",
    "when": "wen",
    "what": "wut",
    "what's": "wuts",
    "who": "hoo",
    "who's": "hooz",
    "why": "wye",
    "how": "how",
    "this": "this",
    "that": "that",
    "that's": "thats",
    "these": "theez",
    "those": "thohz",
    "it": "it",
    "it's": "its",
    "he": "hee",
    "he's": "heez",
    "she": "shee",
    "she's": "sheez",
    "his": "hiz",
    "her": "hur",
    "my": "my",
    "me": "mee",
    "us": "us",
    "them": "them",
    "our": "owr",
    "and": "and",
    "but": "but",
    "or": "or",
    "so": "soh",
    "no": "noh",
    "not": "not",
    "don't": "dohnt",
    "doesn't": "DUZ-unt",
    "didn't": "DID-unt",
    "can't": "kant",
    "won't": "wohnt",
    "isn't": "IZ-unt",
    "aren't": "arnt",
    "wasn't": "WUZ-unt",
    "weren't": "wurnt",
    "haven't": "HAV-unt",
    "hasn't": "HAZ-unt",
    "wouldn't": "WUD-unt",
    "couldn't": "KUD-unt",
    "shouldn't": "SHUD-unt",
    "let's": "lets",
    "one": "wun",
    "once": "wuns",
    "two": "too",
    "four": "for",
    "eight": "ayt",
    "would": "wud",
    "could": "kud",
    "should": "shud",
    "said": "sed",
    "says": "sez",
    "some": "sum",
    "come": "kum",
    "love": "luv",
    "give": "giv",
    "live": "liv",
    "move": "moov",
    "prove": "proov",
    "through": "throo",
    "though": "thoh",
    "thought": "thawt",
    "enough": "ih-NUF",
    "tough": "tuf",
    "rough": "ruf",
    "cough": "kawf",
    "laugh": "laf",
    "look": "look",
    "good": "good",
    "book": "book",
    "wood": "wood",
    "foot": "foot",
    "put": "put",
    "pull": "pul",
    "full": "ful",
    "push": "push",
    "bush": "bush",
    "bushes": "BUSH-iz",
    "lilac": "LIE-lak",
    "lilacs": "LIE-laks",
    "pesto": "PES-toh",
    "fawn": "fawn",
    "peony": "PEE-uh-nee",
    "peonies": "PEE-uh-neez",
    "walnut": "WAWL-nut",
    "walnuts": "WAWL-nuts",
    "pine": "pyne",
    "squirrel": "SKWUR-ul",
    "squirrels": "SKWUR-ulz",
    "beautiful": "BYOO-tih-ful",
    "people": "PEE-pul",
    "because": "bih-KUZ",
    "water": "WAW-ter",
    "other": "UTH-er",
    "mother": "MUTH-er",
    "brother": "BRUTH-er",
    "another": "uh-NUTH-er",
    "nothing": "NUTH-ing",
    "something": "SUM-thing",
    "everything": "EV-ree-thing",
    "everyone": "EV-ree-wun",
    "someone": "SUM-wun",
    "anyone": "EN-ee-wun",
    "every": "EV-ree",
    "very": "VAIR-ee",
    "many": "MEN-ee",
    "any": "EN-ee",
    "only": "OHN-lee",
    "really": "REE-lee",
    "actually": "AK-choo-uh-lee",
    "usually": "YOO-zhoo-uh-lee",
    "different": "DIF-er-ent",
    "favorite": "FAY-vrit",
    "chocolate": "CHOK-lit",
    "restaurant": "RES-trahnt",
    "vegetable": "VEJ-tuh-bul",
    "vegetables": "VEJ-tuh-bulz",
    "business": "BIZ-nis",
    "right": "ryte",
    "out": "owt",
    "about": "uh-BOWT",
    "into": "IN-too",
    "onto": "ON-too",
    "over": "OH-ver",
    "under": "UN-der",
    "after": "AF-ter",
    "before": "bih-FOR",
    "behind": "bih-HYND",
    "around": "uh-ROWND",
    "between": "bih-TWEEN",
    "again": "uh-GEN",
    "against": "uh-GENST",
    "always": "AWL-wayz",
    "already": "awl-RED-ee",
    "almost": "AWL-mohst",
    "also": "AWL-soh",
    "just": "just",
    "even": "EE-ven",
    "ever": "EV-er",
    "never": "NEV-er",
    "instead": "in-STED",
    "quiet": "KWY-et",
    "quietly": "KWY-et-lee",
}

_ARPABET_VOWELS = frozenset(
    {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
)

_VALID_ONSETS_2 = frozenset(
    {
        ("B", "L"), ("B", "R"), ("B", "Y"),
        ("D", "R"), ("D", "W"), ("D", "Y"),
        ("F", "L"), ("F", "R"), ("F", "Y"),
        ("G", "L"), ("G", "R"), ("G", "W"), ("G", "Y"),
        ("HH", "W"), ("HH", "Y"),
        ("K", "L"), ("K", "R"), ("K", "W"), ("K", "Y"),
        ("M", "Y"), ("N", "Y"),
        ("P", "L"), ("P", "R"), ("P", "Y"),
        ("S", "F"), ("S", "K"), ("S", "L"), ("S", "M"), ("S", "N"), ("S", "P"), ("S", "T"), ("S", "W"),
        ("SH", "R"), ("T", "R"), ("T", "W"), ("T", "Y"),
        ("TH", "R"), ("TH", "W"), ("V", "Y"),
    }
)
_VALID_ONSETS_3 = frozenset(
    {
        ("S", "K", "L"), ("S", "K", "R"), ("S", "K", "W"), ("S", "K", "Y"),
        ("S", "P", "L"), ("S", "P", "R"), ("S", "P", "Y"),
        ("S", "T", "R"), ("S", "T", "Y"),
    }
)

_CONSONANT_MAP: Dict[str, str] = {
    "P": "p", "B": "b", "T": "t", "D": "d", "K": "k", "G": "g",
    "CH": "ch", "JH": "j", "F": "f", "V": "v", "TH": "th", "DH": "th",
    "S": "s", "Z": "z", "SH": "sh", "ZH": "zh", "HH": "h",
    "M": "m", "N": "n", "NG": "ng", "L": "l", "R": "r", "W": "w", "Y": "y",
}

_SIBILANTS = frozenset({"S", "Z", "SH", "ZH", "CH", "JH"})


def _strip_stress(phone: str) -> Tuple[str, Optional[int]]:
    if phone and phone[-1] in "012":
        return (phone[:-1], int(phone[-1]))
    return (phone, None)


def _syllabify_arpabet(phones: Sequence[str]) -> List[Tuple[List[str], str, int, List[str]]]:
    """Split an ARPAbet phoneme sequence into `(onset, vowel_base, stress, coda)` syllables."""
    vowel_indices: List[Tuple[int, str, int]] = []
    for i, ph in enumerate(phones):
        base, stress = _strip_stress(ph)
        if base in _ARPABET_VOWELS:
            vowel_indices.append((i, base, stress if stress is not None else 0))

    if not vowel_indices:
        return []

    syllables: List[Tuple[List[str], str, int, List[str]]] = []
    prev_end = 0
    for s_idx, (v_pos, v_base, v_stress) in enumerate(vowel_indices):
        onset = [_strip_stress(p)[0] for p in phones[prev_end:v_pos]]
        if s_idx == len(vowel_indices) - 1:
            coda = [_strip_stress(p)[0] for p in phones[v_pos + 1 :]]
            syllables.append((onset, v_base, v_stress, coda))
            break

        next_v_pos, next_v_base, next_v_stress = vowel_indices[s_idx + 1]
        inter = [_strip_stress(p)[0] for p in phones[v_pos + 1 : next_v_pos]]

        # Keep stem consonant before "-ing" or sibilant plural "-iz" so "PEEK-ing" / "BUSH-iz" read naturally
        if (
            s_idx == len(vowel_indices) - 2
            and next_v_base == "IH"
            and next_v_stress == 0
            and next_v_pos + 1 == len(phones) - 1
            and _strip_stress(phones[next_v_pos + 1])[0] == "NG"
            and len(inter) == 1
            and inter[0] not in ("Y", "W", "HH")
        ):
            split_at = len(inter)
        elif (
            s_idx == len(vowel_indices) - 2
            and next_v_base in ("AH", "IH")
            and next_v_stress == 0
            and next_v_pos + 1 == len(phones) - 1
            and _strip_stress(phones[next_v_pos + 1])[0] == "Z"
            and len(inter) == 1
            and inter[0] in _SIBILANTS
        ):
            split_at = len(inter)
        elif not inter:
            split_at = 0
        elif len(inter) == 1:
            if inter[0] == "NG":
                split_at = 1
            elif (
                v_base in ("AE", "EH", "IH", "UH")
                and v_stress > 0
                and inter[0] in ("P", "B", "T", "D", "K", "G", "M", "N", "F", "V", "S", "Z", "SH", "CH", "JH", "L")
            ):
                # Short stressed vowel closes its syllable (e.g. druh-MAT-ik, LEV-el, CIT-ee) so readers don't say long A/E/I
                split_at = 1
            else:
                split_at = 0
        elif len(inter) >= 3 and tuple(inter[-3:]) in _VALID_ONSETS_3:
            split_at = len(inter) - 3
        elif tuple(inter[-2:]) in _VALID_ONSETS_2:
            split_at = len(inter) - 2
        else:
            split_at = len(inter) - 1
            if split_at < len(inter) and inter[split_at] == "NG":
                split_at = len(inter)

        coda = inter[:split_at]
        syllables.append((onset, v_base, v_stress, coda))
        prev_end = v_pos + 1 + split_at

    return syllables


def _render_consonants(cons: Sequence[str]) -> str:
    return "".join(_CONSONANT_MAP.get(c, c.lower()) for c in cons)


def arpabet_to_respelling(phones: Sequence[str]) -> str:
    """Convert an ARPAbet phoneme list (from CMUdict) into plain-English syllable respelling.

    Primary-stressed syllables in multi-syllable words are capitalized (e.g., `L AY1 L AE2 K` -> `LIE-lak`).
    """
    sylls = _syllabify_arpabet(phones)
    if not sylls:
        return _render_consonants([_strip_stress(p)[0] for p in phones])

    multi = len(sylls) > 1
    rendered: List[str] = []

    for idx, (onset, v_base, stress, coda) in enumerate(sylls):
        o_list = list(onset)
        c_list = list(coda)

        # Merge Y + UW -> "yoo"
        y_glide = False
        if v_base == "UW" and o_list and o_list[-1] == "Y":
            o_list.pop()
            y_glide = True

        # Handle R-colored vowels when R starts the coda
        r_colored = False
        if c_list and c_list[0] == "R" and v_base in ("AA", "AO", "EH", "EY", "IH", "IY", "OW", "UH", "UW"):
            r_colored = True
            c_list.pop(0)

        o_txt = _render_consonants(o_list)
        c_txt = _render_consonants(c_list)
        is_open = not c_list and not r_colored

        # Check sibilant plural/past ending like BUSH-iz, TOHS-tid
        prev_coda_sib = idx > 0 and bool(sylls[idx - 1][3]) and sylls[idx - 1][3][-1] in _SIBILANTS

        if r_colored:
            r_map = {
                "AA": "ar",
                "AO": "or",
                "OW": "or",
                "EH": "air",
                "EY": "air",
                "IH": "eer",
                "IY": "eer",
                "UH": "oor",
                "UW": "oor",
            }
            v_txt = r_map[v_base]
            syll_txt = o_txt + v_txt + c_txt
        elif v_base == "AA":
            v_txt = "ah" if (is_open or c_txt in ("m", "n", "l", "r", "lm")) else "o"
            syll_txt = o_txt + v_txt + c_txt
        elif v_base == "AE":
            v_txt = "a"
            syll_txt = o_txt + v_txt + c_txt
        elif v_base == "AH":
            if stress == 0:
                if prev_coda_sib and c_list == ["Z"]:
                    syll_txt = o_txt + "iz"
                elif o_list in (["T"], ["D"]) and c_list == ["D"] and idx == len(sylls) - 1:
                    syll_txt = o_txt + "id"
                elif not o_list and idx > 0 and sylls[idx - 1][3] and sylls[idx - 1][3][-1] in ("T", "D") and c_list == ["D"] and idx == len(sylls) - 1:
                    syll_txt = "id"
                elif is_open:
                    syll_txt = o_txt + "uh"
                elif c_list == ["L"]:
                    syll_txt = o_txt + "ul"
                elif c_list and c_list[0] in ("N", "M", "S", "T", "D", "Z", "K", "P", "B"):
                    syll_txt = o_txt + "u" + c_txt
                else:
                    syll_txt = o_txt + "uh" + c_txt
            else:
                v_txt = "uh" if is_open else "u"
                syll_txt = o_txt + v_txt + c_txt
        elif v_base == "AO":
            syll_txt = o_txt + "aw" + c_txt
        elif v_base == "AW":
            syll_txt = o_txt + "ow" + c_txt
        elif v_base == "AY":
            if not o_txt and is_open:
                syll_txt = "eye"
            elif is_open:
                if not multi and o_txt in ("b", "m", "w", "tr", "fl", "sk", "sh", "dr", "kr", "pr", "fr", "sp", "st"):
                    syll_txt = o_txt + "y"
                else:
                    syll_txt = o_txt + "ie"
            elif len(c_list) == 1 and c_list[0] in ("T", "D", "K", "N", "M", "L", "P", "B", "S", "Z", "V", "F"):
                syll_txt = o_txt + "y" + c_txt + "e"
            else:
                syll_txt = o_txt + "y" + c_txt
        elif v_base == "EH":
            v_txt = "eh" if is_open else "e"
            syll_txt = o_txt + v_txt + c_txt
        elif v_base == "ER":
            v_txt = "ur" if stress > 0 else "er"
            syll_txt = o_txt + v_txt + c_txt
        elif v_base == "EY":
            syll_txt = o_txt + "ay" + c_txt
        elif v_base == "IH":
            v_txt = "ih" if is_open else "i"
            syll_txt = o_txt + v_txt + c_txt
        elif v_base == "IY":
            syll_txt = o_txt + "ee" + c_txt
        elif v_base == "OW":
            syll_txt = o_txt + "oh" + c_txt
        elif v_base == "OY":
            syll_txt = o_txt + "oy" + c_txt
        elif v_base == "UH":
            v_txt = "oo" if (c_list and c_list[0] in ("K", "D", "T")) else "u"
            syll_txt = o_txt + v_txt + c_txt
        elif v_base == "UW":
            v_txt = "yoo" if y_glide else "oo"
            syll_txt = o_txt + v_txt + c_txt
        else:
            syll_txt = o_txt + v_base.lower() + c_txt

        # Clean double-h or awkward endings (e.g. "k" + "s" is fine)
        if multi and stress == 1:
            syll_txt = syll_txt.upper()
        else:
            syll_txt = syll_txt.lower()
        rendered.append(syll_txt)

    return "-".join(rendered)


def _fallback_grapheme_respell(word: str) -> str:
    """Rule-based plain-English phonetic fallback for rare/coined words not in CMUdict."""
    w = re.sub(r"[^a-zA-Z']", "", word).lower()
    if not w:
        return word

    # Common suffix & digraph replacements in order
    rules: Sequence[Tuple[str, str]] = (
        (r"tion$", "-shun"),
        (r"sion$", "-zhun"),
        (r"cious$", "-shus"),
        (r"tious$", "-shus"),
        (r"ough", "oh"),
        (r"igh", "ye"),
        (r"ph", "f"),
        (r"qu", "kw"),
        (r"ck", "k"),
        (r"kn", "n"),
        (r"wr", "r"),
        (r"ee", "ee"),
        (r"ea", "ee"),
        (r"oo", "oo"),
        (r"ai", "ay"),
        (r"ay", "ay"),
        (r"oa", "oh"),
        (r"oi", "oy"),
        (r"oy", "oy"),
        (r"au", "aw"),
        (r"aw", "aw"),
        (r"c(?=[eiy])", "s"),
        (r"c", "k"),
        (r"x", "ks"),
    )
    out = w
    for pat, rep in rules:
        out = re.sub(pat, rep, out)
    # Trim leading hyphen if suffix rule matched near start
    out = re.sub(r"^-+|-+$", "", out)
    out = re.sub(r"-{2,}", "-", out)
    return out or word.lower()


def _lookup_cmu_with_morphology(word_lower: str) -> Optional[str]:
    """Look up a word in CMUdict, falling back to hyphen parts, possessives, and simple inflections."""
    cmu = _get_cmudict()
    if not cmu:
        return None

    direct = cmu.get(word_lower)
    if direct:
        return arpabet_to_respelling(direct[0])

    # Hyphenated compound (e.g. "sun-dried", "well-known")
    if "-" in word_lower:
        parts = [p for p in word_lower.split("-") if p]
        if len(parts) >= 2:
            sub = [respell_english_word(p)[0] for p in parts]
            return "-".join(sub)

    # Possessive "'s"
    if word_lower.endswith("'s") and len(word_lower) > 2:
        stem = word_lower[:-2]
        base = cmu.get(stem)
        if base:
            last_ph = _strip_stress(base[0][-1])[0]
            if last_ph in _SIBILANTS:
                return arpabet_to_respelling(base[0] + ["IH0", "Z"])
            elif last_ph in ("P", "T", "K", "F", "TH"):
                return arpabet_to_respelling(base[0] + ["S"])
            return arpabet_to_respelling(base[0] + ["Z"])

    # Simple regular plural / past / gerund / adverb
    for suffix, extra_phones in (
        ("ing", ["IH0", "NG"]),
        ("ly", ["L", "IY0"]),
        ("ed", ["D"]),
        ("es", ["IH0", "Z"]),
        ("s", ["Z"]),
    ):
        if word_lower.endswith(suffix) and len(word_lower) > len(suffix) + 2:
            stem = word_lower[: -len(suffix)]
            candidates = [stem, stem + "e"]
            if stem.endswith("i"):
                candidates.append(stem[:-1] + "y")
            if len(stem) >= 2 and stem[-1] == stem[-2]:
                candidates.append(stem[:-1])
            for cand in candidates:
                base = cmu.get(cand)
                if base:
                    phones = list(base[0])
                    if suffix == "s":
                        last_ph = _strip_stress(phones[-1])[0]
                        if last_ph in _SIBILANTS:
                            extra = ["IH0", "Z"]
                        elif last_ph in ("P", "T", "K", "F", "TH"):
                            extra = ["S"]
                        else:
                            extra = ["Z"]
                    elif suffix == "ed":
                        last_ph = _strip_stress(phones[-1])[0]
                        if last_ph in ("T", "D"):
                            extra = ["IH0", "D"]
                        elif last_ph in ("P", "K", "F", "S", "SH", "CH", "TH"):
                            extra = ["T"]
                        else:
                            extra = ["D"]
                    else:
                        extra = extra_phones
                    return arpabet_to_respelling(phones + extra)

    return None


def respell_english_word(
    raw_word: str,
    *,
    custom_map: Optional[Dict[str, str]] = None,
) -> Tuple[str, bool]:
    """Convert any English word, acronym, or number token into `(respelling, is_notable)`.

    `is_notable` is True when the word is a custom term, curated tricky word, multi-syllable word,
    number/time/price, or acronym so the UI can highlight it gently inside the full phonetic sentence.
    """
    tok = (raw_word or "").strip()
    if not tok:
        return ("", False)

    low = tok.lower()
    if custom_map and low in custom_map:
        return (custom_map[low], True)

    if low in PHONETIC_LEXICON:
        return (PHONETIC_LEXICON[low], True)

    if low.endswith("'s") and low[:-2] in PHONETIC_LEXICON:
        return (PHONETIC_LEXICON[low[:-2]] + "-iz", True)

    if any(ch.isdigit() for ch in tok):
        spoken_num = _format_number_or_symbol_token(tok)
        if spoken_num:
            return (spoken_num, True)
        # Still convert standalone small integers like 12 or 80 into spoken English for the full reading line
        if re.fullmatch(r"-?\d+", tok):
            n_val = int(tok)
            if -9999 <= n_val <= 9999:
                return (int_to_spoken_words(n_val), True)

    if tok.isupper() and 2 <= len(tok) <= 5 and tok.isalpha() and tok not in _COMMON_UPPER_IGNORE:
        has_vowel = any(v in tok for v in "AEIOUY")
        has_consonant_run = bool(re.search(r"[^AEIOUY]{3}", tok))
        if not has_vowel or len(tok) <= 3 or has_consonant_run:
            return ("-".join(tok), True)

    if low in _EVERYDAY_PHONETIC_OVERRIDES:
        resp = _EVERYDAY_PHONETIC_OVERRIDES[low]
        is_multi = "-" in resp and any(ch.isupper() for ch in resp)
        return (resp, is_multi)

    cmu_resp = _lookup_cmu_with_morphology(low)
    if cmu_resp:
        is_multi = "-" in cmu_resp and any(ch.isupper() for ch in cmu_resp)
        return (cmu_resp, is_multi)

    # Pure hyphenated fallback
    if "-" in low:
        parts = [p for p in low.split("-") if p]
        if len(parts) >= 2:
            sub = [respell_english_word(p, custom_map=custom_map)[0] for p in parts]
            return ("-".join(sub), True)

    fb = _fallback_grapheme_respell(tok)
    return (fb, "-" in fb or len(tok) >= 7)


def build_spoken_phonetic_guide(
    text: str,
    hints: Sequence[PronunciationHint],
    *,
    custom_pronunciations: Optional[Dict[str, str]] = None,
) -> Tuple[str, List[Tuple[str, str]]]:
    """Rewrite the ENTIRE sentence word-by-word into plain-English phonetics, with `/` pauses and tag cues.

    Returns `(plain_spoken_guide, segments)` where each segment is `(piece, kind)` with `kind` in:
      - `"plain"`: ordinary 1-syllable phonetic words & punctuation
      - `"phonetic"`: highlighted phonetic words (multi-syllable with CAPS stress, tricky lexicon words, numbers, custom terms)
      - `"pause"`: subtle `/` breath marker
      - `"tag"`: inline stage direction for expressive tags like `(quick gasp)`
    """
    if not text or not text.strip():
        return ("", [])

    # First insert subtle `/` breath markers at natural pauses
    guided, _ = build_pacing_guide(text)

    # Priority replacement map for multi-word custom terms & pre-computed hints
    custom_map: Dict[str, str] = {
        k.strip().lower(): v.strip()
        for k, v in (custom_pronunciations or {}).items()
        if k.strip() and v.strip()
    }
    hint_map: Dict[str, str] = {}
    multi_word_terms: List[str] = []
    for h in hints:
        k = h.word.strip().lower()
        v = h.respelling.strip()
        if k and v:
            hint_map[k] = v
            if " " in k:
                multi_word_terms.append(k)
    for k in custom_map:
        if " " in k and k not in multi_word_terms:
            multi_word_terms.append(k)

    # Combined tokenizer matching expressive tags, `/` pauses, multi-word custom terms, and every word/number token
    patterns: List[str] = [r"<[a-zA-Z]+>", r"\s+/\s+"]
    for term in sorted(multi_word_terms, key=len, reverse=True):
        esc = re.escape(term)
        prefix = r"(?<!\w)" if term[0].isalnum() else ""
        suffix = r"(?!\w)" if term[-1].isalnum() else ""
        patterns.append(f"{prefix}{esc}{suffix}")
    patterns.append(_TOKEN_RE.pattern)

    combined_re = re.compile("|".join(patterns), re.IGNORECASE)
    segments: List[Tuple[str, str]] = []
    pos = 0
    for m in combined_re.finditer(guided):
        if m.start() > pos:
            segments.append((guided[pos : m.start()], "plain"))
        matched = m.group(0)
        low = matched.lower()
        if matched.startswith("<") and matched.endswith(">"):
            cue_label = _INLINE_TAG_CUES.get(low, f"({matched[1:-1].lower()})")
            segments.append((cue_label, "tag"))
        elif matched.strip() == "/":
            segments.append((" / ", "pause"))
        elif low in custom_map:
            segments.append((custom_map[low], "phonetic"))
        elif low in hint_map:
            segments.append((hint_map[low], "phonetic"))
        else:
            resp, notable = respell_english_word(matched, custom_map=custom_map)
            segments.append((resp or matched, "phonetic" if notable else "plain"))
        pos = m.end()
    if pos < len(guided):
        segments.append((guided[pos:], "plain"))

    plain_out = "".join(piece for piece, _kind in segments)
    plain_out = re.sub(r"\s{2,}", " ", plain_out).strip()
    return (plain_out, segments)


def build_rhythm_and_style_tip(
    text: str,
    hints: Sequence[PronunciationHint],
    *,
    delivery_cue: str = "",
) -> str:
    """Generate concise, natural coaching on rhythm (pace, pauses, intonation) and vocal style."""
    original = (text or "").strip()
    if not original:
        return ""

    plain = clean_text_for_tts(original)
    word_count = len(plain.split())
    has_question = "?" in plain
    has_exclaim = "!" in plain
    has_dash_or_ellipsis = any(m in original for m in ("—", "--", "...", "…"))
    comma_count = plain.count(",")
    has_nums_or_acronyms = any(h.source in ("number", "acronym") for h in hints)
    tags = extract_tag_tips(original)

    # 1. Rhythm guidance (pace, breath pauses, pitch movement)
    if has_question and has_exclaim:
        rhythm = "Lively, surprised rhythm — pause a half-beat at `/` and lift your pitch sharply at the end."
    elif has_question:
        rhythm = "Conversational pace — lift your pitch naturally on the final words so it sounds like a real question."
    elif has_dash_or_ellipsis:
        rhythm = "Unrushed timing — pause a half-beat at the dash or ellipsis (`/`) so the next thought lands cleanly."
    elif has_nums_or_acronyms:
        rhythm = "Steady pace — slow down slightly on numbers and acronyms" + (
            " and take a light breath at `/`." if comma_count > 0 else " so every digit and letter lands clearly."
        )
    elif comma_count >= 2:
        rhythm = "Easy, unhurried rhythm — take a tiny light breath at each `/` instead of rushing straight through."
    elif word_count >= 16:
        rhythm = "Smooth, steady pace — take a light breath midway (`/`) and keep the final words clear."
    else:
        rhythm = "Relaxed, natural rhythm — speak in one smooth breath like you're talking to a friend."

    # 2. Style guidance (delivery color / emotion / expressive tag direction)
    style_parts: List[str] = []
    if tags:
        # Concise inline direction for the first expressive tag in the line
        first_tag_tip = tags[0]
        if ":" in first_tag_tip:
            tag_name, tag_body = first_tag_tip.split(":", 1)
            style_parts.append(f"{_INLINE_TAG_CUES.get(tag_name.strip().lower(), tag_name.strip())}: {tag_body.strip()}")
        else:
            style_parts.append(first_tag_tip)
    elif has_exclaim:
        style_parts.append("Bright, upbeat energy — smile slightly as you speak and lean into the key word.")

    cue_clean = (delivery_cue or "").strip()
    if cue_clean and not tags:
        style_parts.append(f"Style: {cue_clean}.")
    elif not style_parts:
        style_parts.append("Warm, conversational tone — relaxed and natural, not robotic.")

    return "  ·  ".join([rhythm] + style_parts)


def analyze_line_phonetics(
    text: str,
    custom_pronunciations: Optional[Dict[str, str]] = None,
    *,
    max_hints: int = 8,
    delivery_cue: str = "",
) -> LinePhoneticAnalysis:
    """Analyze a teleprompter sentence into inline phonetic reading, rhythm/style coaching, and sound groups."""
    original = (text or "").strip()
    plain = clean_text_for_tts(original)
    custom_map = {k.strip().lower(): v.strip() for k, v in (custom_pronunciations or {}).items() if k.strip() and v.strip()}

    hints: List[PronunciationHint] = []
    seen_words: set[str] = set()

    # 1. Match multi-word or single-word custom pronunciations first (highest priority!)
    if custom_map and plain:
        for term_lower, respell in custom_map.items():
            pattern = re.compile(r"(?<!\w)" + re.escape(term_lower) + r"(?!\w)", re.IGNORECASE)
            m = pattern.search(plain)
            if m and term_lower not in seen_words:
                seen_words.add(term_lower)
                hints.append(PronunciationHint(word=m.group(0), respelling=respell, source="custom"))

    # 2. Scan tokens in reading order for lexicon matches, numbers/times/prices, and spelled-out acronyms
    for match in _TOKEN_RE.finditer(plain):
        if len(hints) >= max_hints:
            break
        raw_tok = match.group(0)
        key_lower = raw_tok.lower()
        if key_lower in seen_words:
            continue

        # Check custom map (in case of punctuation/casing variant)
        if key_lower in custom_map:
            seen_words.add(key_lower)
            hints.append(PronunciationHint(word=raw_tok, respelling=custom_map[key_lower], source="custom"))
            continue

        # Check built-in tricky-word / tech / audio lexicon
        if key_lower in PHONETIC_LEXICON:
            seen_words.add(key_lower)
            hints.append(PronunciationHint(word=raw_tok, respelling=PHONETIC_LEXICON[key_lower], source="lexicon"))
            continue

        # Check stripped possessive (e.g. "Orpheus's" -> "Orpheus")
        if key_lower.endswith("'s") and key_lower[:-2] in PHONETIC_LEXICON:
            seen_words.add(key_lower)
            hints.append(
                PronunciationHint(
                    word=raw_tok,
                    respelling=PHONETIC_LEXICON[key_lower[:-2]] + "-iz",
                    source="lexicon",
                )
            )
            continue

        # Check numbers, times, currency, percentages, ordinals, years
        if any(ch.isdigit() for ch in raw_tok):
            spoken_num = _format_number_or_symbol_token(raw_tok)
            if spoken_num:
                seen_words.add(key_lower)
                hints.append(PronunciationHint(word=raw_tok, respelling=spoken_num, source="number"))
                continue

        # Fallback: unknown all-caps 2-5 letter acronyms (e.g. HDMI, HTML, FAQ) -> spell out H-D-M-I
        if raw_tok.isupper() and 2 <= len(raw_tok) <= 5 and raw_tok.isalpha() and raw_tok not in _COMMON_UPPER_IGNORE:
            has_vowel = any(v in raw_tok for v in "AEIOUY")
            has_consonant_run = bool(re.search(r"[^AEIOUY]{3}", raw_tok))
            if not has_vowel or len(raw_tok) <= 3 or has_consonant_run:
                seen_words.add(key_lower)
                hints.append(PronunciationHint(word=raw_tok, respelling="-".join(raw_tok), source="acronym"))

    pacing_guide, has_pauses = build_pacing_guide(original)
    tag_tips = extract_tag_tips(original)
    groups = detect_sound_groups(original)
    group_labels = [SOUND_GROUP_MAP[k].short_label for k in groups if k in SOUND_GROUP_MAP]
    spoken_guide, spoken_segments = build_spoken_phonetic_guide(
        original,
        hints,
        custom_pronunciations=custom_map,
    )
    rhythm_style = build_rhythm_and_style_tip(original, hints, delivery_cue=delivery_cue)

    return LinePhoneticAnalysis(
        original_text=original,
        hints=hints,
        pacing_guide=pacing_guide,
        has_pauses=has_pauses,
        tag_tips=tag_tips,
        sound_groups=groups,
        sound_group_labels=group_labels,
        tts_clean_text=plain,
        spoken_guide=spoken_guide,
        spoken_segments=spoken_segments,
        rhythm_and_style_tip=rhythm_style,
    )
