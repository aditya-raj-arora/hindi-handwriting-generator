"""Images for the README and model card, from the test evaluation and the released model.

The random and misread pairs are picked by seed, not by hand.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hhw.handwriter import Handwriter

FONT = "/mnt/c/Windows/Fonts/Nirmala.ttc"
OUT, TEST = Path("docs/images"), Path("outputs/evaluation/test")


def grid(cells, columns, path, zoom=1.25):
    """cells: (caption, uint8 image)."""
    h, w = (int(zoom * n) for n in cells[0][1].shape)
    font = ImageFont.truetype(FONT, 20)
    sheet = Image.new("L", (columns * (w + 16), -(-len(cells) // columns) * (h + 44)), 255)
    draw = ImageDraw.Draw(sheet)
    for j, (caption, image) in enumerate(cells):
        x, y = (j % columns) * (w + 16) + 8, (j // columns) * (h + 44)
        draw.text((x, y + 2), caption, font=font, fill=0)
        sheet.paste(Image.fromarray(image).resize((w, h), Image.Resampling.BICUBIC), (x, y + 34))
    sheet.save(path, optimize=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = json.loads((TEST / "readings.json").read_text(encoding="utf-8"))["unseen_words"]
    fake = np.load(TEST / "unseen_words_generated.npy", mmap_mode="r")
    real = np.load("data/processed/images_trimmed.npy", mmap_mode="r")
    rng = np.random.default_rng(2)
    wrong = [n for n, i in enumerate(items) if i["generated"] != i["truth"]]
    for name, chosen in (("random", rng.choice(len(items), 8, replace=False)), ("misread", rng.choice(wrong, 8, replace=False))):
        cells = []
        for n in chosen:
            i = items[n]
            read = "" if i["generated"] == i["truth"] else f"  (read as {i['generated']})"
            cells.append((i["truth"] + read, np.hstack([real[i["index"]], fake[n]])))
        grid(cells, 2, OUT / f"{name}.png")
    writer = Handwriter.load("release")
    images = writer.draw(["हिंदुस्तान"] * 12, range(1, 13), seed=0)
    grid([(f"Writer {n + 1}", x) for n, x in enumerate(images)], 4, OUT / "writers.png", zoom=1)
    print("writers.png read as", writer.read(images), "new aksharas", writer.new_aksharas("हिंदुस्तान"))


if __name__ == "__main__":
    main()
