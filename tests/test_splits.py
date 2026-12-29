from hhw.splits import split_words
from hhw.text import word_key


def test_split_is_fixed_and_has_the_right_sizes():
    words = [f"w{i}" for i in range(1000)]
    a = split_words(words, 0.1, 0.1, seed=0)
    b = split_words(list(reversed(words)) * 3, 0.1, 0.1, seed=0)
    assert a == b
    counts = [list(a.values()).count(s) for s in ("train", "val", "test")]
    assert counts == [800, 100, 100]
    assert split_words(words, 0.1, 0.1, seed=1) != a


def test_punctuation_variants_share_a_key():
    assert word_key("आती।") == word_key("आती!") == word_key(" आती") == "आती"
    assert word_key("लेना-देना") == "लेनादेना"
    assert word_key("कड़ा") != word_key("कडा")
