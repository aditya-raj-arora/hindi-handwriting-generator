import pytest

from hhw.handwriter import check_word


@pytest.mark.parametrize("word", ["नमस्ते", "एक-डेढ़", "अर्थात्", "१९"])
def test_good_words_pass_unchanged(word):
    assert check_word(f" {word} ") == word


def test_signs_typed_in_visual_order_are_corrected():
    assert check_word("जुडे़") == "जुड़े"


@pytest.mark.parametrize("text, message", [
    ("", "Type"), ("नमस्ते दुनिया", "One word"), ("hello", "Devanagari"), ("िक", "signs"), ("क" * 41, "too long")])
def test_bad_words_are_explained(text, message):
    with pytest.raises(ValueError, match=message):
        check_word(text)
