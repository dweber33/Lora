"""Orpheus 3B (24 kHz SNAC) audio tokenization/decoding and SpeechT5 text normalization helpers."""

from __future__ import annotations

import re
from typing import List, Sequence, Tuple

# Official CanopyLabs / Unsloth Orpheus-3B special token IDs (extended Llama-3 vocabulary)
ORPHEUS_START_OF_TEXT = 128000     # <|begin_of_text|>
ORPHEUS_END_OF_TEXT = 128009       # <|eot_id|>
ORPHEUS_START_OF_SPEECH = 128257   # <custom_token_1>
ORPHEUS_END_OF_SPEECH = 128258     # <custom_token_2>
ORPHEUS_START_OF_HUMAN = 128259    # <custom_token_3>
ORPHEUS_END_OF_HUMAN = 128260      # <custom_token_4>
ORPHEUS_START_OF_AI = 128261       # <custom_token_5>
ORPHEUS_END_OF_AI = 128262         # <custom_token_6>
ORPHEUS_PAD_TOKEN = 128263         # <custom_token_7>
ORPHEUS_AUDIO_OFFSET = 128266      # <custom_token_10>
ORPHEUS_CODEBOOK_SIZE = 4096
ORPHEUS_TOKENS_PER_FRAME = 7
ORPHEUS_SAMPLE_RATE = 24000
ORPHEUS_SNAC_REPO = "hubertsiuzdak/snac_24khz"


def interleave_snac_codes(
    layer0: Sequence[int],
    layer1: Sequence[int],
    layer2: Sequence[int],
) -> List[int]:
    """Interleave 3 hierarchical SNAC codebook layers into Orpheus's 7-tokens-per-frame sequence."""
    num_frames = min(len(layer0), len(layer1) // 2, len(layer2) // 4)
    tokens: List[int] = []
    base = ORPHEUS_AUDIO_OFFSET
    cs = ORPHEUS_CODEBOOK_SIZE
    for i in range(num_frames):
        tokens.append(int(layer0[i]) + base)
        tokens.append(int(layer1[2 * i]) + base + cs)
        tokens.append(int(layer2[4 * i]) + base + 2 * cs)
        tokens.append(int(layer2[4 * i + 1]) + base + 3 * cs)
        tokens.append(int(layer1[2 * i + 1]) + base + 4 * cs)
        tokens.append(int(layer2[4 * i + 2]) + base + 5 * cs)
        tokens.append(int(layer2[4 * i + 3]) + base + 6 * cs)
    return tokens


def remove_duplicate_frames(audio_tokens: Sequence[int]) -> List[int]:
    """Drop consecutive duplicate 7-token SNAC frames (official Orpheus preprocessing step)."""
    n_frames = len(audio_tokens) // ORPHEUS_TOKENS_PER_FRAME
    if n_frames == 0:
        return []
    out: List[int] = []
    prev_c0: int | None = None
    for f in range(n_frames):
        start = f * ORPHEUS_TOKENS_PER_FRAME
        c0 = int(audio_tokens[start])
        if c0 != prev_c0:
            out.extend(int(t) for t in audio_tokens[start : start + ORPHEUS_TOKENS_PER_FRAME])
            prev_c0 = c0
    return out


def deinterleave_orpheus_tokens(generated_ids: Sequence[int]) -> Tuple[List[int], List[int], List[int]]:
    """Extract SNAC audio tokens from Orpheus generated IDs and split back into 3 codebook layers."""
    ids = [int(t) for t in generated_ids]
    # Locate the last START_OF_SPEECH marker if present
    start_idx = 0
    for idx, tok in enumerate(ids):
        if tok == ORPHEUS_START_OF_SPEECH:
            start_idx = idx + 1
    speech_slice = ids[start_idx:]

    # Truncate at END_OF_SPEECH if present
    if ORPHEUS_END_OF_SPEECH in speech_slice:
        speech_slice = speech_slice[: speech_slice.index(ORPHEUS_END_OF_SPEECH)]

    # Keep only valid audio codebook tokens
    max_audio_tok = ORPHEUS_AUDIO_OFFSET + ORPHEUS_TOKENS_PER_FRAME * ORPHEUS_CODEBOOK_SIZE - 1
    audio_only = [t for t in speech_slice if ORPHEUS_AUDIO_OFFSET <= t <= max_audio_tok]

    num_frames = len(audio_only) // ORPHEUS_TOKENS_PER_FRAME
    l0: List[int] = []
    l1: List[int] = []
    l2: List[int] = []
    base = ORPHEUS_AUDIO_OFFSET
    cs = ORPHEUS_CODEBOOK_SIZE

    def _clamp(v: int) -> int:
        return max(0, min(cs - 1, v))

    for i in range(num_frames):
        off = i * ORPHEUS_TOKENS_PER_FRAME
        l0.append(_clamp(audio_only[off] - base))
        l1.append(_clamp(audio_only[off + 1] - (base + cs)))
        l2.append(_clamp(audio_only[off + 2] - (base + 2 * cs)))
        l2.append(_clamp(audio_only[off + 3] - (base + 3 * cs)))
        l1.append(_clamp(audio_only[off + 4] - (base + 4 * cs)))
        l2.append(_clamp(audio_only[off + 5] - (base + 5 * cs)))
        l2.append(_clamp(audio_only[off + 6] - (base + 6 * cs)))

    return l0, l1, l2


def format_orpheus_prompt_text(transcript: str, speaker_name: str = "") -> str:
    """Format prompt text with speaker label using Orpheus's '<speaker>: <text>' convention."""
    text = transcript.strip()
    spk = speaker_name.strip()
    if spk:
        return f"{spk}: {text}"
    return text


def build_orpheus_inference_prompt(text_token_ids: Sequence[int]) -> List[int]:
    """Build exact Orpheus inference prompt token sequence ending at START_OF_SPEECH."""
    # Avoid duplicating BOS if tokenizer already prepended it
    core = list(text_token_ids)
    if core and core[0] == ORPHEUS_START_OF_TEXT:
        core = core[1:]
    return [
        ORPHEUS_START_OF_HUMAN,
        ORPHEUS_START_OF_TEXT,
        *core,
        ORPHEUS_END_OF_TEXT,
        ORPHEUS_END_OF_HUMAN,
        ORPHEUS_START_OF_AI,
        ORPHEUS_START_OF_SPEECH,
    ]


def build_orpheus_training_sequence(
    text_token_ids: Sequence[int],
    audio_tokens: Sequence[int],
) -> Tuple[List[int], List[int]]:
    """Build (input_ids, labels) with text prompt masked (-100) so loss trains purely on speech synthesis."""
    prompt = build_orpheus_inference_prompt(text_token_ids)
    target = [*audio_tokens, ORPHEUS_END_OF_SPEECH, ORPHEUS_END_OF_AI]
    input_ids = prompt + target
    labels = ([-100] * len(prompt)) + target
    return input_ids, labels


def encode_waveform_to_orpheus_tokens(wav_24k, snac_model, device) -> List[int]:
    """Encode a 1D float32 24 kHz mono numpy/torch waveform into deduplicated Orpheus SNAC tokens."""
    import torch

    wav_t = torch.as_tensor(wav_24k, dtype=torch.float32, device=device)
    if wav_t.ndim == 1:
        wav_t = wav_t.unsqueeze(0).unsqueeze(0)
    elif wav_t.ndim == 2:
        wav_t = wav_t.unsqueeze(0)
    with torch.no_grad():
        codes = snac_model.encode(wav_t)
    l0 = codes[0][0].detach().cpu().tolist()
    l1 = codes[1][0].detach().cpu().tolist()
    l2 = codes[2][0].detach().cpu().tolist()
    return remove_duplicate_frames(interleave_snac_codes(l0, l1, l2))


def decode_orpheus_tokens_to_waveform(generated_ids: Sequence[int], snac_model, device):
    """Decode Orpheus generated token IDs into a 1D float32 24 kHz numpy waveform via SNAC."""
    import numpy as np
    import torch

    l0, l1, l2 = deinterleave_orpheus_tokens(generated_ids)
    if not l0:
        return np.zeros((ORPHEUS_SAMPLE_RATE // 2,), dtype=np.float32)
    codes = [
        torch.tensor(l0, dtype=torch.long, device=device).unsqueeze(0),
        torch.tensor(l1, dtype=torch.long, device=device).unsqueeze(0),
        torch.tensor(l2, dtype=torch.long, device=device).unsqueeze(0),
    ]
    with torch.no_grad():
        audio = snac_model.decode(codes)
    return audio.squeeze().detach().cpu().float().numpy()


# ---------------------------------------------------------------------------
# SpeechT5 text normalization (prevents <unk> drops on digits/currency/dashes)
# ---------------------------------------------------------------------------
_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + _int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _TENS[t] + (f" {_ONES[r]}" if r else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_ONES[h]} hundred" + (f" {_int_to_words(r)}" if r else "")
    if n < 1_000_000:
        th, r = divmod(n, 1000)
        return f"{_int_to_words(th)} thousand" + (f" {_int_to_words(r)}" if r else "")
    return " ".join(_ONES[int(ch)] for ch in str(n))


def normalize_text_for_speecht5(text: str) -> str:
    """Expand digits, currency, percentages, and smart punctuation so SpeechT5's small vocab doesn't drop <unk>."""
    s = (text or "").strip()
    replacements = {
        "\u2014": ", ",  # em-dash
        "\u2013": ", ",  # en-dash
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2026": "...",
        "&": " and ",
        "%": " percent",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)

    # Currency like $42.50 -> forty two dollars and fifty cents
    def _rep_dollars(m: re.Match) -> str:
        dollars = int(m.group(1).replace(",", ""))
        cents_str = m.group(2)
        out = f"{_int_to_words(dollars)} dollar" + ("" if dollars == 1 else "s")
        if cents_str:
            cents = int(cents_str.ljust(2, "0")[:2])
            if cents:
                out += f" and {_int_to_words(cents)} cent" + ("" if cents == 1 else "s")
        return out

    s = re.sub(r"\$(\d[\d,]*)(?:\.(\d+))?", _rep_dollars, s)
    s = re.sub(r"\b(\d+)\b", lambda m: _int_to_words(int(m.group(1))), s)
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s
