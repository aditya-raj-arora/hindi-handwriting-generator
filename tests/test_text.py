import unicodedata

import pytest

from hhw.text import (
    ZWJ,
    ZWNJ,
    akshara_features,
    label_notes,
    label_problems,
    normalise,
    reorder_signs,
    split_aksharas,
)


@pytest.mark.parametrize(
    "word, expected",
    [
        ("कमल", ["क", "म", "ल"]),
        ("किताब", ["कि", "ता", "ब"]),
        ("आई", ["आ", "ई"]),
        ("हिंदी", ["हिं", "दी"]),
        ("चाँद", ["चाँ", "द"]),
        ("दुःख", ["दुः", "ख"]),
        ("क्षत्रिय", ["क्ष", "त्रि", "य"]),
        ("ज्ञान", ["ज्ञा", "न"]),
        ("धर्म", ["ध", "र्म"]),
        ("वर्षों", ["व", "र्षों"]),
        ("स्त्री", ["स्त्री"]),
        ("राष्ट्र", ["रा", "ष्ट्र"]),
        ("अर्थात्", ["अ", "र्था", "त्"]),
        ("लड़का", ["ल", "ड़", "का"]),
        ("ज़्यादा", ["ज़्या", "दा"]),
        (f"क्{ZWJ}ष", [f"क्{ZWJ}ष"]),
        (f"क्{ZWNJ}ष", [f"क्{ZWNJ}", "ष"]),
        (f"र्{ZWJ}य", [f"र्{ZWJ}य"]),
        ("", []),
        ("a1क", ["a", "1", "क"]),
    ],
)
def test_split(word, expected):
    assert split_aksharas(word) == [normalise(a) for a in expected]


@pytest.mark.parametrize("word", ["ािक", "क््ष", "र्दज", "अा", "कंा", f"{ZWJ}क", "a b"])
def test_split_loses_nothing_on_malformed_text(word):
    assert "".join(split_aksharas(word)) == normalise(word)


def test_nukta_forms_become_identical():
    composed, decomposed = "\u095c", "\u0921\u093c"
    assert composed != decomposed
    assert normalise(composed) == normalise(decomposed) == decomposed
    assert split_aksharas("ल\u095cका") == split_aksharas("ल\u0921\u093cका")
    # NFC goes the other way for ऩ, which must still count as a nukta letter.
    assert normalise("\u0928\u093c") == "\u0929"
    assert "nukta" in akshara_features("\u0929")


@pytest.mark.parametrize(
    "akshara, expected",
    [
        ("क", set()),
        ("ड़", {"nukta"}),
        ("हिं", {"anusvara"}),
        ("चाँ", {"chandrabindu"}),
        ("दुः", {"visarga"}),
        ("र्म", {"reph", "conjunct"}),
        ("प्र", {"rakar", "conjunct"}),
        ("र्षों", {"reph", "conjunct", "anusvara"}),
        ("त्", {"halant"}),
        (f"र्{ZWJ}य", {"conjunct", "zwj"}),
        (f"क्{ZWNJ}", {"halant", "zwnj"}),
    ],
)
def test_features(akshara, expected):
    assert akshara_features(normalise(akshara)) == expected


@pytest.mark.parametrize(
    "word", ["कमल", "अर्थात्", "ज़्यादा", "वर्षों", "चाँद", "दुःख", "ऑफ़िस", "स्त्री", "लेना-देना", "पड़ा।", f"क्{ZWNJ}ष"]
)
def test_good_labels(word):
    assert label_problems(word) == []


@pytest.mark.parametrize(
    "word, problem",
    [
        ("", "empty"),
        ("दो शब्द", "whitespace"),
        ("abc", "non_devanagari"),
        ("-क", "non_devanagari"),
        ("ाक", "sign_without_base"),
        ("र्दज", "initial_reph"),
        ("काी", "two_matras"),
        ("अा", "matra_on_vowel"),
        ("कंा", "matra_after_mark"),
        ("कंं", "repeated_mark"),
        ("का\u093c", "misplaced_nukta"),
        ("का्", "misplaced_virama"),
        (f"क{ZWJ}ल", "stray_joiner"),
    ],
)
def test_bad_labels(word, problem):
    assert problem in label_problems(word)


def test_normalise_is_nfc():
    word = "\u0915\u093c\u0932\u092e"
    assert unicodedata.is_normalized("NFC", normalise(word))


def test_notes():
    assert label_notes("लेना-देना") == ["hyphen"]
    assert label_notes("५-६।") == ["hyphen", "danda", "digit"]
    assert label_notes("कमल") == []


@pytest.mark.parametrize(
    "typed, fixed",
    [("जुडे़", "जुड़े"), ("घडि़याल", "घड़ियाल"), ("लपकाें", "लपकों"), ("घेालते", "घोलते"),
     ("बॅाम्बे", "बॉम्बे"), ("कमल", "कमल"), ("वर्षों", "वर्षों")],
)
def test_reorder_signs(typed, fixed):
    assert reorder_signs(typed) == normalise(fixed)
    assert label_problems(reorder_signs(typed)) == []
