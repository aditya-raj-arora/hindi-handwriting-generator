"""Does the recogniser notice a missing dot, or fill it in from the rest of the word?

Takes real images whose word has exactly one anusvara or one nukta and where exactly
one matching dot is found and the recogniser reads the word correctly. Erases the dot
and reads again. A fair judge should now leave the sign out.
"""

import argparse
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from data_report import RawImages
from hhw.data import load_manifest
from hhw.images import fit_image, paper_shade
from hhw.marks import small_marks, trim_box
from hhw.recogniser import Recogniser
from hhw.text import ANUSVARA, NUKTA
from train_recogniser import read_words

SIGNS = {"anusvara": (ANUSVARA, "above"), "nukta": (NUKTA, "below")}


def erase_dot(gray, where, margin, size):
    """(image, image without its dot), cropped the same way; None unless one dot is found."""
    a = np.asarray(gray).copy()
    marks = [m for m in small_marks(a, paper_shade(a)) if m["where"] == where]
    if len(marks) != 1:
        return None
    t, b, l, r = trim_box(a, margin)
    whole = fit_image(Image.fromarray(a[t:b, l:r]), size)[0]
    y0, y1, x0, x1 = marks[0]["box"]
    a[max(0, y0 - 4) : y1 + 4, max(0, x0 - 4) : x1 + 4] = paper_shade(a)
    return whole, fit_image(Image.fromarray(a[t:b, l:r]), size)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/recogniser.yaml")
    parser.add_argument("--per-sign", type=int, default=600)
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    data_cfg = yaml.safe_load(open("configs/data.yaml"))
    out, rng = Path(cfg["out_dir"]), random.Random(cfg["seed"])
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    net = Recogniser(result["characters"], cfg["hidden"], cfg["dropout"]).cuda()
    net.load_state_dict(torch.load(cfg["checkpoint"], map_location="cpu", weights_only=False)["objects"]["net"])

    report, sheet = {}, []
    # Val words are unseen; train words show whether memorised words are filled in more
    for split, wanted in (("val", "unseen"), ("train", "seen")):
        rows = load_manifest(cfg["processed_dir"], split, "recogniser")
        for sign, (character, where) in SIGNS.items():
            pool = [r for r in rows if r["text"].count(character) == 1 and not r["flags"]]
            pool = rng.sample(pool, min(args.per_sign, len(pool)))
            raw = RawImages(data_cfg["raw_dir"]).load([r["index"] for r in pool])
            job = partial(erase_dot, where=where, margin=data_cfg["trim_margin"], size=tuple(data_cfg["image_size"]))
            with ProcessPoolExecutor(data_cfg["workers"]) as workers:
                done = workers.map(job, [raw[r["index"]].convert("L") for r in pool], chunksize=10)
                kept = [(*pair, r["text"]) for pair, r in zip(done, pool) if pair]
            whole, erased, texts = zip(*kept)
            before = read_words(net, torch.from_numpy(np.stack(whole)).cuda())
            after = read_words(net, torch.from_numpy(np.stack(erased)).cuda())
            verdicts = Counter()
            for t, x, y, e in zip(texts, before, after, erased):
                if x == t:
                    verdict = "still reads the sign" if character in y else "noticed"
                    verdicts[verdict] += 1
                    if verdict != "noticed" and len(sheet) < 40:
                        sheet.append((e, t))
            n = sum(verdicts.values())
            report[f"{wanted} words, {sign}"] = {"tested": n, "noticed_percent": round(100 * verdicts["noticed"] / n, 1)}
    (out / "judge_check.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), [t for _, t in sheet])
    if sheet:
        tiles = [e for e, _ in sheet] + [np.full((64, 256), 255, np.uint8)] * (-len(sheet) % 4)
        Image.fromarray(np.vstack([np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)])).save(out / "judge_check.png")


if __name__ == "__main__":
    main()
