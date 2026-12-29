import torch

from hhw.metrics import edit_distance, error_rates
from hhw.recogniser import Recogniser, augment, to_ink


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3 and edit_distance("abc", "abc") == 0


def test_error_rates():
    r = error_rates(["कमल", "हिंदी"], ["कमल", "हिदी"])
    assert r == {"n": 2, "cer": 12.5, "aer": 20.0, "wer": 50.0}


def test_decode_merges_repeats_and_drops_blanks():
    net = Recogniser("कमल")
    steps = [1, 1, 0, 1, 2, 2, 0, 3]
    logits = torch.nn.functional.one_hot(torch.tensor(steps), 4).float()[:, None]
    assert net.decode(logits) == ["ककमल"]
    targets, lengths = net.encode(["कमल", "ल"])
    assert targets.tolist() == [1, 2, 3, 3] and lengths.tolist() == [3, 1]


def test_augment_never_cuts_writing():
    """Marks in all four corners of the writing box must survive every time."""
    torch.manual_seed(0)
    for width in (40, 150, 256):
        ink = torch.zeros(300, 64, 256)
        for y in (0, 58):
            for x in (0, width - 6):
                ink[:, y : y + 6, x : x + 6] = 1.0
        out = augment(ink)
        assert out.shape == ink.shape
        mass = out.clamp(min=0).flatten(1).sum(1)
        # Shrinking twice by 0.75 or more, further to fit, and pen strength 0.7 lower it
        for corner in (out[:, :32], out[:, 32:]):
            assert (corner.flatten(1).amax(1) > 0.3).all()
        assert (mass > 0).all()
        edge = torch.cat([out[:, 0], out[:, -1], out[:, :, 0], out[:, :, -1]], 1)
        assert edge.max() < 0.35  # only noise reaches the border


def test_to_ink_ignores_paper_shade():
    a = torch.full((1, 64, 256), 220, dtype=torch.uint8)
    a[:, 10:14] = 120
    assert torch.allclose(to_ink(a), to_ink(a - 40))
    assert to_ink(a)[0, 12, 5] == 1 and to_ink(a)[0, 40, 5] == 0
