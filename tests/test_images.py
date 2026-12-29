import numpy as np
from PIL import Image

from hhw.images import fit_image, measure


def word_image(w, h, paper=210, ink=60):
    a = np.full((h, w), paper, dtype=np.uint8)
    a[h // 4 : h // 2, w // 4 : w // 2] = ink
    return Image.fromarray(a)


def test_fit_keeps_proportions_and_pads_with_paper():
    out, scale = fit_image(word_image(400, 290), (64, 256))
    assert out.shape == (64, 256) and out.dtype == np.uint8
    assert scale == 64 / 290
    assert (out[:, 100:] == 210).all()
    rows, cols = np.nonzero(out < 130)
    assert abs((np.ptp(cols) + 1) / (np.ptp(rows) + 1) - 100 / 73) < 0.15


def test_long_word_is_shrunk_not_cut():
    img = np.full((290, 1450), 210, dtype=np.uint8)
    img[100:200, 1400:1440] = 60  # ink close to the right end
    out, scale = fit_image(Image.fromarray(img), (64, 256))
    assert scale == 256 / 1450
    assert (out[:, 245:] < 130).any()
    assert (out[:5] == 210).all() and (out[-5:] == 210).all()


def test_measure_blank_and_edge_ink():
    assert measure(Image.new("RGB", (100, 80), (210, 210, 210)), 40)["ink_fraction"] == 0
    a = np.full((80, 100, 3), 210, dtype=np.uint8)
    a[30:40, :50] = 60
    m = measure(Image.fromarray(a), 40)
    assert m["edge_left"] == 10 and m["edge_right"] == 0 and m["ink_right"] == 49
