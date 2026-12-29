"""Phase 2: do small marks survive the Stable Diffusion autoencoder?

Takes 150 train and val words (never test), with and without blank margins trimmed,
at two sizes, through two VAEs. For every dot found in the raw image it checks
  shrink_lost   not visible after resizing, before any VAE
  vae_lost      visible after resizing but not after the VAE
  distorted     still visible, but its patch no longer looks like the resized one
Writes report.html (side by side), stats.json and marks.csv.
"""

import argparse
import base64
import csv
import html
import io
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from data_report import RawImages
from hhw.data import load_manifest
from hhw.images import fit_image, paper_shade
from hhw.marks import ink_box, ink_mask, small_marks
from hhw.text import akshara_features, split_aksharas
from hhw.vae import VAE

DOT_GROUPS = {"anusvara": "above", "chandrabindu": "above", "nukta": "below"}
GROUPS = (*DOT_GROUPS, "reph", "conjunct")


def group_of(text):
    """The one group a word can stand for, or None if it mixes dot types."""
    features = set().union(*(akshara_features(a) for a in split_aksharas(text)))
    dots = features & set(DOT_GROUPS)
    if len(dots) == 1:
        return dots.pop()
    if dots:
        return None
    return "reph" if "reph" in features else "conjunct" if "conjunct" in features else None


def choose_words(cfg, rng):
    """Distinct words for each group, from clean images in train and val."""
    rows = [r for s in ("train", "val") for r in load_manifest(cfg["processed_dir"], s, "generator")]
    rows = [r for r in rows if not r["flags"] and not r["malformed"]]
    by_group = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if group := group_of(r["text"]):
            by_group[group][r["text"]].append(r)
    chosen = []
    for group in GROUPS:
        words = rng.sample(sorted(by_group[group]), cfg["words_per_group"])
        chosen += [rng.choice(by_group[group][w]) | {"group": group} for w in words]
    return chosen


def variants(gray, cfg):
    """{name: (image, function from raw box to resized box)}"""
    a = np.asarray(gray)
    t, b, l, r = ink_box(a, paper_shade(a))
    m = cfg["trim_margin"]
    trimmed = (max(0, t - m), min(a.shape[0], b + m), max(0, l - m), min(a.shape[1], r + m))
    out = {}
    for crop, (t, b, l, r) in (("full", (0, a.shape[0], 0, a.shape[1])), ("trimmed", trimmed)):
        piece = gray.crop((l, t, r, b))
        for size in cfg["sizes"]:
            image, scale = fit_image(piece, tuple(size))
            top = (size[0] - min(size[0], round(piece.height * scale))) // 2

            def to_small(box, t=t, l=l, scale=scale, top=top):
                y0, y1, x0, x1 = box
                return (int(top + (y0 - t) * scale), int(np.ceil(top + (y1 - t) * scale)),
                        int((x0 - l) * scale), int(np.ceil((x1 - l) * scale)))

            out[f"{size[0]}x{size[1]} {crop}"] = (image, to_small)
    return out


def patch(image, box, pad):
    y0, y1, x0, x1 = box
    return image[max(0, y0 - pad) : y1 + pad, max(0, x0 - pad) : x1 + pad]


def correlation(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a**2).sum() * (b**2).sum()) + 1e-9))


def f1(a, b):
    return float(2 * (a & b).sum() / max(1, a.sum() + b.sum()))


def picture(image, width=384):
    im = Image.fromarray(image) if isinstance(image, np.ndarray) else image
    im = im.resize((width, round(im.height * width / im.width)), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/vae_test.yaml")
    cfg = yaml.safe_load(open(parser.parse_args().config))
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    rows = choose_words(cfg, random.Random(cfg["seed"]))
    assert all(r["split"] in ("train", "val") for r in rows)
    raw = RawImages(cfg["raw_dir"]).load([r["index"] for r in rows])

    for r in rows:
        gray = raw[r["index"]].convert("L")
        a = np.asarray(gray)
        r["paper"] = paper_shade(a)
        r["ink"] = float(np.median(a[ink_mask(a, r["paper"])]))
        r["variants"] = variants(gray, cfg)
        where = DOT_GROUPS.get(r["group"])
        r["marks"] = [m["box"] for m in small_marks(a, r["paper"]) if m["where"] == where]

    names = list(rows[0]["variants"])
    results, speed = {}, {}
    for vae_name, path in cfg["vaes"].items():
        vae = VAE.from_file(path).cuda()
        for name in names:
            x = np.stack([r["variants"][name][0] for r in rows])
            batch = torch.from_numpy(x).cuda()[:, None].float() / 127.5 - 1
            start = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                y = torch.cat([vae.decode(vae.encode(b)) for b in batch.split(16)]).float()
            results[vae_name, name] = ((y[:, 0] + 1) * 127.5).round().byte().cpu().numpy()
            speed[f"{vae_name} {name}"] = round((time.perf_counter() - start) / len(rows) * 1000, 1)
        del vae
        torch.cuda.empty_cache()

    # Judge every mark and the ink as a whole
    records, f1s, problems = [], defaultdict(list), set()
    for n, r in enumerate(rows):
        def contrast(image):
            return (r["paper"] - image.astype(np.float32)) / (r["paper"] - r["ink"])
        for name in names:
            small, to_small = r["variants"][name]
            before = contrast(small)
            for vae_name in cfg["vaes"]:
                after = contrast(results[vae_name, name][n])
                f1s[vae_name, name, r["group"]].append(f1(before > 0.4, after > 0.4))
                for box in r["marks"]:
                    b = to_small(box)
                    p0, p1 = patch(before, b, 0).max(), patch(after, b, 0).max()
                    similarity = correlation(patch(before, b, 2), patch(after, b, 2))
                    if p0 < cfg["visible_contrast"]:
                        verdict = "shrink_lost"
                    elif p1 < cfg["visible_contrast"]:
                        verdict = "vae_lost"
                    elif similarity < cfg["min_similarity"]:
                        verdict = "distorted"
                    else:
                        verdict = "ok"
                    if verdict != "ok":
                        problems.add((n, vae_name, name))
                    records.append({"index": r["index"], "text": r["text"], "group": r["group"],
                                    "vae": vae_name, "version": name, "verdict": verdict,
                                    "contrast_before": round(float(p0), 3), "contrast_after": round(float(p1), 3),
                                    "similarity": round(similarity, 3)})
    with open(out / "marks.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, records[0])
        writer.writeheader()
        writer.writerows(records)

    stats = {"config": cfg, "words": len(rows), "splits": Counter(r["split"] for r in rows),
             "marks_found": {g: sum(len(r["marks"]) for r in rows if r["group"] == g) for g in DOT_GROUPS},
             "words_without_a_found_mark": {g: sum(not r["marks"] for r in rows if r["group"] == g)
                                            for g in DOT_GROUPS},
             "ms_per_image": speed, "results": {}}
    for vae_name in cfg["vaes"]:
        for name in names:
            mine = [x for x in records if x["vae"] == vae_name and x["version"] == name]
            stats["results"][f"{vae_name} {name}"] = {
                "marks": {g: dict(Counter(x["verdict"] for x in mine if x["group"] == g)) for g in DOT_GROUPS},
                "median_similarity": round(float(np.median([x["similarity"] for x in mine])), 3),
                "ink_f1": {g: round(float(np.mean(f1s[vae_name, name, g])), 3) for g in GROUPS},
            }
    (out / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(out / "images.npz", index=[r["index"] for r in rows],
                        **{f"in {n}": np.stack([r["variants"][n][0] for r in rows]) for n in names},
                        **{f"{v} {n}": a for (v, n), a in results.items()})

    parts = ["""<!doctype html><meta charset="utf-8"><title>VAE test</title><style>
body{font:15px system-ui,"Nirmala UI",sans-serif;margin:24px;color:#222;background:#fff}
td,th{padding:3px 6px;text-align:left}img{display:block;border:3px solid #fff}
img.bad{border-color:#d33}h3{margin:28px 0 4px;font-size:22px}small{color:#666;font-weight:400}</style>
<h1>VAE test</h1><p>Left: the image after resizing. Middle and right: after each VAE. A red frame means
the program judged a small mark lost or distorted. "Trimmed" means blank margins were removed first.</p>"""]
    for group in GROUPS:
        parts.append(f"<h2>{group}</h2>")
        for n, r in enumerate(rows):
            if r["group"] != group:
                continue
            parts.append(f'<h3>{html.escape(r["text"])} <small>{r["index"]}</small></h3>'
                         f'<img src="{picture(raw[r["index"]])}"><table><tr><th><th>resized'
                         + "".join(f"<th>{v}" for v in cfg["vaes"]))
            for name in names:
                cells = f'<td><img src="{picture(r["variants"][name][0])}">'
                for v in cfg["vaes"]:
                    bad = ' class="bad"' if (n, v, name) in problems else ""
                    cells += f'<td><img{bad} src="{picture(results[v, name][n])}">'
                parts.append(f"<tr><td>{name}{cells}")
            parts.append("</table>")
    (out / "report.html").write_text("\n".join(parts), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "config"}, indent=1))


if __name__ == "__main__":
    main()
