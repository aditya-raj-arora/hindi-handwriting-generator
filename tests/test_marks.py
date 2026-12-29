import numpy as np

from hhw.marks import ink_box, small_marks


def word():
    g = np.full((290, 500), 215, dtype=np.uint8)
    g[100:107, 50:400] = 100  # headline
    g[100:200, 100:107] = 100
    g[60:75, 200:215] = 100  # dot above
    g[210:222, 100:112] = 100  # dot below
    return g


def test_marks_above_and_below():
    marks = small_marks(word(), 215)
    assert sorted((m["where"], m["box"]) for m in marks) == [
        ("above", (60, 75, 200, 215)), ("below", (210, 222, 100, 112))]


def test_ink_box_ignores_border_but_keeps_strokes_that_reach_it():
    g = word()
    g[:3] = 60  # printed border
    assert ink_box(g, 215) == (60, 222, 50, 400)
    g[0:60, 205:210] = 100  # a real stroke up to the top edge
    assert ink_box(g, 215)[0] == 0
