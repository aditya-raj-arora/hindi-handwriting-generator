"""Turn raw word photos into fixed-size grayscale images, and measure them."""

import io

import numpy as np
from PIL import Image


def decode(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


def paper_shade(gray: Image.Image | np.ndarray) -> int:
    """Background gray level. Ink covers far less than half, so the median works."""
    counts = np.asarray(gray.histogram()) if isinstance(gray, Image.Image) else np.bincount(gray.ravel())
    return int(np.searchsorted(np.cumsum(counts), counts.sum() / 2))


def fit_image(gray: Image.Image, size: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Resize keeping proportions, then pad with the paper shade.

    The word sits at the left, centred vertically. Nothing is cropped or flipped.
    Returns the image and the resize factor.
    """
    height, width = size
    scale = min(height / gray.height, width / gray.width)
    w = min(width, max(1, round(gray.width * scale)))
    h = min(height, max(1, round(gray.height * scale)))
    small = np.asarray(gray.resize((w, h), Image.Resampling.LANCZOS))
    out = np.full(size, paper_shade(gray), dtype=np.uint8)
    top = (height - h) // 2
    out[top : top + h, :w] = small
    return out, scale


def measure(rgb: Image.Image, ink_threshold: int) -> dict:
    """Simple measurements for finding bad images and comparing pens."""
    colour = np.asarray(rgb)
    gray = np.asarray(rgb.convert("L"))
    paper = paper_shade(gray)
    ink = gray < max(0, paper - ink_threshold)
    h, w = ink.shape
    m = {"height": h, "width": w, "paper": paper, "ink_fraction": float(ink.mean())}
    paper_rgb = np.median(colour.reshape(-1, 3)[::101], axis=0)
    m |= {f"paper_{c}": float(v) for c, v in zip("rgb", paper_rgb)}
    if not ink.any():
        return m

    rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    m |= {"ink_top": int(rows[0]), "ink_bottom": int(rows[-1]),
          "ink_left": int(cols[0]), "ink_right": int(cols[-1])}
    m |= {f"ink_{c}": float(v) for c, v in zip("rgb", np.median(colour[ink][::5], axis=0))}
    # Ink pixels on each outer edge: many of them suggest a cut-off word.
    m |= {"edge_top": int(ink[:2].any(0).sum()), "edge_bottom": int(ink[-2:].any(0).sum()),
          "edge_left": int(ink[:, :2].any(1).sum()), "edge_right": int(ink[:, -2:].any(1).sum())}
    # A column that is nearly all ink is a ruled table line, not writing.
    m["max_column_ink"] = float(ink.mean(0).max())
    # Stroke width: area over half the outline length.
    outline = (ink[1:] != ink[:-1]).sum() + (ink[:, 1:] != ink[:, :-1]).sum()
    m["stroke_width"] = float(2 * ink.sum() / max(1, outline))
    return m
