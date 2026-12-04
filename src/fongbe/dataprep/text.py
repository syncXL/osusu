"""Canonical Fongbe text normalisation, syllabification, tone restoration, and Zindi scoring.

Consolidates ``data/normalize.py``, ``data/score.py``, and ``utils/text_tools.py`` while
enforcing a critical invariant: **always call ``restore_tones()`` before ``syllables()``
and ``tonal_target()``** so digit-marked tones (``1``–``5``) predicted by ASR models are
converted into NFD combining tone marks before digits are stripped by ``tonal_target()``.
"""

from __future__ import annotations

import collections
import math
import re
import unicodedata
from typing import Any, Sequence

from rapidfuzz.distance import Levenshtein

ACUTE, CARON, GRAVE, CIRCUMFLEX, MACRON = "\u0301", "\u030c", "\u0300", "\u0302", "\u0304"
TONES = frozenset({ACUTE, CARON, GRAVE, CIRCUMFLEX, MACRON})
TONE_NAMES = {
    ACUTE: "high",
    GRAVE: "low",
    CARON: "rising",
    CIRCUMFLEX: "falling",
    MACRON: "mid",
}
TONE_MARKS = {
    "1": ACUTE,      # high: acute
    "2": GRAVE,      # low: grave
    "3": CARON,      # rising: caron
    "4": CIRCUMFLEX, # falling: circumflex
    "5": MACRON,     # mid: macron
}
TONE_DIGIT = {mark: digit for digit, mark in TONE_MARKS.items()}

# Diacritics with no tonal value in Fon: removed during normalisation.
SPURIOUS = frozenset({"\u0327", "\u0308", "\u0323"})  # cedilla, diaeresis, dot below
LETTERS = frozenset("abcdefghijklmnopqrstuvwxyz") | {"ɔ", "ɖ", "ɛ"}
DIGITS = frozenset("0123456789")
VOWELS = frozenset("aeiou") | {"ɔ", "ɛ", "ə"}
MARKUP = frozenset("<>+*")
LOOK_ALIKES = {
    "ε": "ɛ",
    "Ε": "ɛ",
    "ð": "ɖ",
    "đ": "ɖ",
    "ɗ": "ɖ",
    "‚": ",",
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    "œ": "oe",
}
_SPACES = re.compile(r" {2,}")


def normalize(text: str) -> str:
    """Canonical form: NFD, lowercase, look-alike characters fixed. Idempotent."""
    t = unicodedata.normalize("NFD", text or "").lower()
    t = unicodedata.normalize("NFD", t)
    for wrong, right in LOOK_ALIKES.items():
        t = t.replace(wrong, right)
    return unicodedata.normalize("NFD", t)


def tonal_target(text: str, digits: bool = False) -> str:
    """Extract spoken surface (letters, spaces, combining tones; strips digits/punctuation)."""
    out: list[str] = []
    for c in normalize(text):
        if c in TONES:
            if out and out[-1] != " ":
                out.append(c)
        elif digits and c in DIGITS:
            out.extend((" ", c, " "))
        elif c in LETTERS or c == " ":
            out.append(c)
        elif c.isdigit() or c in SPURIOUS or c in MARKUP or unicodedata.category(c).startswith("P"):
            continue
        elif c.isspace():
            out.append(" ")
    return _SPACES.sub(" ", "".join(out)).strip()


def strip_tones(text: str) -> str:
    """Remove tones carried by vowels; keep tones carried by syllabic consonants (e.g. ``ń``)."""
    out, base = [], ""
    for c in unicodedata.normalize("NFD", text or ""):
        if c in TONES:
            if base in (LETTERS - (VOWELS - {"ə"})):
                out.append(c)
            elif base in VOWELS:
                continue
            else:
                out.append(c)
        else:
            base = c
            out.append(c)
    return "".join(out)


def eval_space(text: str, digits: bool = False) -> str:
    """Tone-free evaluation space (letters and spaces only)."""
    return " ".join(strip_tones(tonal_target(text, digits)).split())


def eval_space_tonal(text: str, digits: bool = False) -> str:
    """Tonal evaluation space (letters, spaces, and combining tone marks)."""
    return " ".join(tonal_target(text, digits).split())


def rejoin_digits(t: str) -> str:
    """Merge consecutive single-digit tokens back into multi-digit numbers."""
    out: list[str] = []
    for w in (t or "").split():
        if w.isdigit() and out and out[-1].isdigit():
            out[-1] += w
        else:
            out.append(w)
    return " ".join(out)


def digit_sequence(t: str) -> str:
    """Return ordered digits present in ``t`` without separators."""
    return "".join(c for c in unicodedata.normalize("NFD", t or "") if c in DIGITS)


def _coerce_text(text: Any) -> str:
    if text is None:
        return ""
    if isinstance(text, str):
        return text
    try:
        if math.isnan(text):
            return ""
    except (TypeError, ValueError):
        pass
    if type(text).__name__ == "NAType":
        return ""
    return str(text)


def restore_tones(text: Any) -> str:
    """Convert syllable-trailing tone digits (``1``–``5``) into Unicode diacritics (NFC).

    Leaves pure numeric tokens (such as ``2026``) untouched, while attaching ``1``–``5``
    to the most recent vowel (or syllabic consonant) in the current syllable.
    """
    cleaned = _coerce_text(text)
    if not cleaned:
        return ""

    def restore_token(match: re.Match[str]) -> str:
        restored: list[str] = []
        syllable_start = 0

        for char in unicodedata.normalize("NFD", match.group(0)):
            mark = TONE_MARKS.get(char)
            if mark is None or not restored:
                restored.append(char)
                continue

            target = next(
                (
                    i
                    for i in range(len(restored) - 1, syllable_start - 1, -1)
                    if restored[i].lower() in VOWELS
                ),
                next(
                    (
                        i
                        for i in range(len(restored) - 1, syllable_start - 1, -1)
                        if restored[i].isalpha()
                    ),
                    None,
                ),
            )

            if target is None:
                restored.append(char)
            else:
                restored.insert(target + 1, mark)
                syllable_start = len(restored)

        return unicodedata.normalize("NFC", "".join(restored))

    return re.sub(r"\S+", restore_token, cleaned)


# Backward-compatible alias (deduplicated from utils/text_tools.py).
desyllabify = restore_tones


def _units(word: str) -> list[list[Any]]:
    out: list[list[Any]] = []
    for c in word:
        if unicodedata.category(c).startswith("M") and out:
            out[-1][1].append(c)
        elif not unicodedata.category(c).startswith("M"):
            out.append([c, []])
    return out


def syllables(text: str) -> list[tuple[str, str]]:
    """Split text into ``(base, tone_marks)`` syllables.

    Always invokes ``restore_tones()`` prior to ``tonal_target()`` so digit-marked
    tones (``1``–``5``) are preserved rather than stripped.
    """
    res: list[tuple[str, str]] = []
    restored = restore_tones(text or "")
    for word in tonal_target(restored).split():
        u = _units(word)
        i = 0
        onset = ""
        while i < len(u):
            b, m = u[i]
            tone = "".join(sorted(x for x in m if x in TONES))
            other = "".join(x for x in m if x not in TONES)
            if b in VOWELS:
                base = onset + b + other
                onset = ""
                if (
                    i + 1 < len(u)
                    and u[i + 1][0] == "n"
                    and not u[i + 1][1]
                    and (i + 2 >= len(u) or u[i + 2][0] not in VOWELS)
                ):
                    base += "n"
                    i += 1
                res.append((base, tone))
                i += 1
            elif tone:
                res.append((onset + b + other, tone))
                onset = ""
                i += 1
            else:
                onset += b + other
                i += 1
        if onset:
            res.append((onset, ""))
    return res


def syllabify(text: str) -> str:
    """Convert text to space-separated digit-marked syllables (e.g. ``'Un nɔ́ ɖu nǔ'`` -> ``'un nɔ1 ɖu nu3'``)."""
    restored = restore_tones(text or "")
    return " ".join(
        unicodedata.normalize("NFC", base) + "".join(TONE_DIGIT[t] for t in tone)
        for base, tone in syllables(restored)
    )


def encode_tones(text: str) -> str:
    """Convert text into word-intact inline tone digits ``1``–``5`` matching ``v512`` targets.

    Keeps word boundaries intact while marking each syllable inside a word with its
    tone digit (e.g. ``'sinsɛ́nnú aklúnɔ́zangbe'`` -> ``'sinsɛn1nu1 aklu1nɔ1zangbe'``),
    stripping raw punctuation/numbers so all characters stay within the 35-symbol
    512-token vocabulary and round-trip losslessly via ``restore_tones()``.
    """
    restored = restore_tones(text or "")
    target = tonal_target(restored, digits=False)
    if not target:
        return ""
    encoded_words: list[str] = []
    for word in target.split():
        word_syls = syllables(word)
        encoded_words.append(
            "".join(
                unicodedata.normalize("NFC", base) + "".join(TONE_DIGIT[t] for t in tone)
                for base, tone in word_syls
            )
        )
    return " ".join(encoded_words)


def format_for_submission(pred_text: str, target_format: str = "diacritics") -> str:
    """Format model predictions for either Zindi submission (``diacritics``) or ``syllables``.

    Args:
        pred_text: Raw transcription containing Unicode diacritics, tone digits (``1``–``5``),
            or space-separated syllables.
        target_format: ``"diacritics"`` (default, matching ``SampleSubmission.csv``) returns
            readable Fongbe orthography with Unicode tone diacritics via ``restore_tones(pred_text)``;
            ``"syllables"`` returns space-separated digit-marked syllables via
            ``syllabify(restore_tones(pred_text))``.
    """
    fmt = target_format.strip().lower()
    if fmt == "diacritics":
        return restore_tones(pred_text)
    if fmt == "syllables":
        return syllabify(restore_tones(pred_text))
    raise ValueError(f"Unsupported target_format={target_format!r}; expected 'diacritics' or 'syllables'.")


def _equal_pairs(a: Sequence[str], b: Sequence[str]):
    for op in Levenshtein.opcodes(a, b):
        if op.tag == "equal":
            for k in range(op.src_end - op.src_start):
                yield op.src_start + k, op.dest_start + k


def score_zindi(pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """Compute official Zindi Fongbe tonal ASR metrics over ``(reference, hypothesis)`` pairs.

    Applies ``restore_tones()`` to both reference and hypothesis prior to ``syllables()`` so
    both diacritic transcriptions and digit-marked syllable outputs (``1``–``5``) score accurately.
    """
    c: collections.Counter[str] = collections.Counter()
    per_tone: collections.Counter[str] = collections.Counter()
    per_tone_err: collections.Counter[str] = collections.Counter()

    for ref, hyp in pairs:
        r = syllables(restore_tones(ref or ""))
        h = syllables(restore_tones(hyp or ""))
        c["ref_syllables"] += len(r)
        c["tonal_distance"] += int(
            Levenshtein.distance([b + "|" + t for b, t in r], [b + "|" + t for b, t in h])
        )
        rb = [b for b, _ in r]
        hb = [b for b, _ in h]
        c["segmental_distance"] += int(Levenshtein.distance(rb, hb))
        for i, j in _equal_pairs(rb, hb):
            tr, th = r[i][1], h[j][1]
            c["matched"] += 1
            c["wrong_tone"] += int(tr != th)
            cat = "+".join(TONE_NAMES[x] for x in tr) or "unmarked"
            per_tone[cat] += 1
            per_tone_err[cat] += int(tr != th)

    tser = min(1.0, c["tonal_distance"] / max(1, c["ref_syllables"]))
    terc = c["wrong_tone"] / max(1, c["matched"])
    return {
        "score": 0.7 * tser + 0.3 * terc,
        "TSER": tser,
        "TER_conditional": terc,
        "segmental_SER_without_tones": c["segmental_distance"] / max(1, c["ref_syllables"]),
        "matched_syllable_rate": c["matched"] / max(1, c["ref_syllables"]),
        "TER_per_tone": {k: round(per_tone_err[k] / per_tone[k], 4) for k in sorted(per_tone)},
        "counts": {k: int(v) for k, v in c.items()},
    }


measure = score_zindi


def score_utterance(ref: str, hyp: str) -> float:
    """Compute the Zindi competition weighted score (lower is better) for one ``(ref, hyp)`` pair."""
    return float(score_zindi([(ref, hyp)])["score"])
