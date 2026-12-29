"""Devanagari text handling: normalisation, akshara splitting, label checks.

An akshara here is what a reader sees as one unit: a consonant or conjunct plus
its vowel sign and marks, or an independent vowel plus its marks. The rules
follow Unicode's extended grapheme clusters (UAX #29, including the Indic
conjunct rule GB9c). They are written out so that results don't depend on the
Unicode version of an installed library.
"""

import re
import unicodedata

ZWNJ = "\u200c"
ZWJ = "\u200d"
NUKTA = "\u093c"
VIRAMA = "\u094d"
CHANDRABINDU = "\u0901"
ANUSVARA = "\u0902"
VISARGA = "\u0903"
RA = "\u0930"

# Character classes, for use inside [...]
_CONS = "\u0915-\u0939\u0958-\u095f\u0978-\u097f"
_VOWEL = "\u0904-\u0914\u0960\u0961\u0972-\u0977"
_MATRA = "\u093a\u093b\u093e-\u094c\u094e\u094f\u0955-\u0957\u0962\u0963"
_BINDU = "\u0900-\u0903"
_STRESS = "\u0951-\u0954"
_EXTEND = f"{_MATRA}{_BINDU}{_STRESS}{NUKTA}{VIRAMA}{ZWJ}{ZWNJ}"

_CONJUNCT = f"[{_CONS}]{NUKTA}?(?:{VIRAMA}{ZWJ}?[{_CONS}]{NUKTA}?)*"
# ZWNJ after a virama keeps the halant visible, so the akshara ends there.
_AKSHARA = re.compile(f"(?:{_CONJUNCT}|.)[{_EXTEND}]*", re.DOTALL)


def normalise(text: str) -> str:
    """NFC, with surrounding whitespace removed. Use on every string we read.

    NFC stores क़ ख़ ग़ ज़ ड़ ढ़ फ़ य़ as base + nukta, but composes ऩ ऱ ऴ.
    """
    return unicodedata.normalize("NFC", text).strip()


def split_aksharas(text: str) -> list[str]:
    """Split text into aksharas. Joining the result gives normalise(text)."""
    return _AKSHARA.findall(normalise(text))


_FEATURES = {
    "nukta": re.compile(f"{NUKTA}|[\u0929\u0931\u0934]"),
    "anusvara": re.compile(ANUSVARA),
    "chandrabindu": re.compile(CHANDRABINDU),
    "visarga": re.compile(VISARGA),
    # र् before a consonant is the hook above the line; र् + ZWJ is eyelash ra.
    "reph": re.compile(f"^{RA}{VIRAMA}[{_CONS}]"),
    # ् + र is the slanted stroke below, as in प्र.
    "rakar": re.compile(f"[{_CONS}]{NUKTA}?{VIRAMA}{ZWJ}?{RA}"),
    "conjunct": re.compile(f"{VIRAMA}{ZWJ}?[{_CONS}]"),
    "halant": re.compile(f"{VIRAMA}[{ZWJ}{ZWNJ}]?$"),
    "zwj": re.compile(ZWJ),
    "zwnj": re.compile(ZWNJ),
}


def akshara_features(akshara: str) -> set[str]:
    """Names of the features an akshara has, for error analysis and sampling."""
    return {name for name, pattern in _FEATURES.items() if pattern.search(akshara)}


_PROBLEMS = {
    "empty": re.compile(r"^$"),
    "whitespace": re.compile(r"\s"),
    # A hyphen inside a word is normal: लेना-देना.
    "non_devanagari": re.compile(f"[^\u0900-\u097f{ZWJ}{ZWNJ}\\s-]|^-|-$"),
    "sign_without_base": re.compile(f"(?:^|[^{_CONS}{_VOWEL}{_EXTEND}])[{_EXTEND}]"),
    # Word-initial र् + consonant cannot be pronounced, e.g. र्दज.
    "initial_reph": re.compile(f"^{RA}{VIRAMA}[{_CONS}]"),
    "two_matras": re.compile(f"[{_MATRA}][{_MATRA}]"),
    "matra_on_vowel": re.compile(f"[{_VOWEL}][{_MATRA}]"),
    "matra_after_mark": re.compile(f"[{_BINDU}{VIRAMA}][{_MATRA}]"),
    "repeated_mark": re.compile(f"[{_BINDU}][{_BINDU}]|{VIRAMA}{VIRAMA}|{NUKTA}{NUKTA}"),
    "misplaced_nukta": re.compile(f"[^{_CONS}]{NUKTA}"),
    "misplaced_virama": re.compile(f"[^{_CONS}{NUKTA}]{VIRAMA}"),
    "stray_joiner": re.compile(f"(?<!{VIRAMA})[{ZWJ}{ZWNJ}]|[{ZWJ}{ZWNJ}]$"),
}


def label_problems(text: str) -> list[str]:
    """Reasons a one-word label looks malformed; empty if it looks fine.

    These check structure, not spelling. A word-final halant (अर्थात्) is valid.
    """
    text = normalise(text)
    return [name for name, pattern in _PROBLEMS.items() if pattern.search(text)]


_NOTES = {
    "hyphen": re.compile("-"),
    "danda": re.compile("[\u0964\u0965]"),
    "digit": re.compile("[\u0966-\u096f]"),
}


def label_notes(text: str) -> list[str]:
    """Valid but non-letter content in a label."""
    return [name for name, pattern in _NOTES.items() if pattern.search(text)]


_REORDER = [
    (re.compile(f"([{_MATRA}]+){NUKTA}"), NUKTA + r"\1"),  # जुडे़ -> जुड़े
    (re.compile("\u093e\u0947|\u0947\u093e"), "\u094b"),  # ा + े -> ो
    (re.compile("\u093e\u0948|\u0948\u093e"), "\u094c"),  # ा + ै -> ौ
    (re.compile("\u093e\u0945|\u0945\u093e"), "\u0949"),  # ा + ॅ -> ॉ
]


def reorder_signs(text: str) -> str:
    """Standard spelling for signs typed in visual order. The look is unchanged."""
    text = normalise(text)
    for pattern, replacement in _REORDER:
        text = pattern.sub(replacement, text)
    return normalise(text)


def word_key(text: str) -> str:
    """The word without punctuation, digits or joiners.

    Labels with the same key (आती and आती।) count as one word when splitting.
    """
    return re.sub(f"[^\u0900-\u0963\u0971-\u097f]", "", normalise(text))
