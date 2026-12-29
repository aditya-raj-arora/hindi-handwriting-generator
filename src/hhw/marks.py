"""Find small detached marks (dots of anusvara, chandrabindu, nukta) in raw images."""

import numpy as np

from hhw.images import paper_shade

EDGE = 6  # raw pixels at each side where the printed table border may be


def ink_mask(gray, paper, threshold=40):
    return gray < paper - threshold


def ink_box(gray, paper):
    """Bounding box (top, bottom, left, right; ends exclusive) of the writing.

    The border zone is ignored, but if writing reaches it that side is kept whole,
    so trimming to this box never cuts a stroke.
    """
    h, w = gray.shape
    inner = ink_mask(gray, paper)[EDGE:-EDGE, EDGE:-EDGE]
    rows, cols = np.flatnonzero(inner.any(1)), np.flatnonzero(inner.any(0))
    if len(rows) == 0:
        return 0, h, 0, w
    top, bottom = rows[0] + EDGE, rows[-1] + EDGE + 1
    left, right = cols[0] + EDGE, cols[-1] + EDGE + 1
    return (0 if top <= EDGE else int(top), h if bottom >= h - EDGE else int(bottom),
            0 if left <= EDGE else int(left), w if right >= w - EDGE else int(right))


def trim_box(gray, margin):
    """The writing's box plus a margin, inside the image: (top, bottom, left, right)."""
    t, b, l, r = ink_box(gray, paper_shade(gray))
    h, w = gray.shape
    return max(0, t - margin), min(h, b + margin), max(0, l - margin), min(w, r + margin)


def components(mask):
    """8-connected components as arrays of (row, column)."""
    todo, found = set(zip(*(a.tolist() for a in np.nonzero(mask)))), []
    while todo:
        stack, part = [todo.pop()], []
        while stack:
            r, c = stack.pop()
            part.append((r, c))
            for p in ((r + i, c + j) for i in (-1, 0, 1) for j in (-1, 0, 1)):
                if p in todo:
                    todo.remove(p)
                    stack.append(p)
        found.append(np.array(part))
    return found


def small_marks(gray, paper):
    """Detached marks as dicts: where ('above' or 'below') and box (t, b, l, r).

    'above' is over the headline, taken as the row with most ink; 'below' is lower
    than the middle of the writing under it.
    """
    mask = ink_mask(gray, paper)
    mask[:EDGE] = mask[-EDGE:] = False
    mask[:, :EDGE] = mask[:, -EDGE:] = False
    if not mask.any():
        return []
    headline = int(mask.sum(1).argmax())
    bottom = np.flatnonzero(mask.any(1))[-1]
    marks = []
    for part in components(mask):
        (t, l), (b, r) = part.min(0), part.max(0) + 1
        if not 30 <= len(part) <= 1500 or b - t > 60 or r - l > 90:
            continue
        middle = (t + b) / 2
        if b <= headline + 3:
            where = "above"
        elif middle > (headline + bottom) / 2:
            where = "below"
        else:
            continue
        marks.append({"where": where, "box": (int(t), int(b), int(l), int(r))})
    return marks
