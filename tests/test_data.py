import pytest

from hhw.data import clean_label
from hhw.text import normalise


@pytest.mark.parametrize(
    "text, expected",
    [("जुडे़", ("जुड़े", False)), ("कमल", ("कमल", False)), ("पे्रक्टिस", ("पे्रक्टिस", True)),
     ("करो़ड", ("करो़ड", True)), ("पड़ा।", ("पड़ा।", False))],
)
def test_clean_label(text, expected):
    assert clean_label(normalise(text)) == (normalise(expected[0]), expected[1])
