"""Phase 1 report: statistics, suspicious-image list, word splits, contact sheet.

Needs prepare_data.py to have run. Writes:
  processed_dir/splits.parquet   split of every image, plus the official split
  report_dir/stats.json, flags.csv, report.html
"""

import argparse
import base64
import bisect
import csv
import html
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from PIL import Image

from hhw.images import decode
from hhw.splits import split_words
from hhw.text import (akshara_features, label_notes, label_problems, reorder_signs,
                      split_aksharas, word_key)
from prepare_data import list_groups


def crosses(band):
    """True if a pen stroke runs through this edge band (rows from edge inwards).

    A stroke is a narrow run of columns (1-5 px) that are ink at every depth. The
    printed table border that many crops include is thinner than the band or makes
    a much longer run, so it does not count. Corners are skipped because a border
    along the neighbouring side would look like a stroke there.
    """
    padded = np.concatenate([[0], band.all(0)[3:-3].astype(np.int8), [0]])
    steps = np.diff(padded)
    runs = np.flatnonzero(steps == -1) - np.flatnonzero(steps == 1)
    return bool(((runs >= 1) & (runs <= 5)).any()) and band[0].mean() < 0.3


def touches_edge(images, rows, depth=5):
    """Which sides the writing runs into, judged on the resized images."""
    result = []
    for r in rows:
        img = images[r["index"]]
        h, w = round(r["height"] * r["scale"]), min(256, round(r["width"] * r["scale"]))
        top = (64 - h) // 2
        ink = img[top : top + h, :w] < r["paper"] - 30
        bands = {"top": ink[:depth], "bottom": ink[::-1][:depth],
                 "left": ink[:, :depth].T, "right": ink[:, ::-1][:, :depth].T}
        result.append([side for side, band in bands.items() if crosses(band)])
    return result


def has_horizontal_line(img, r):
    """A printed line across the image, ignoring the outermost row of the crop."""
    h, w = round(r["height"] * r["scale"]), min(256, round(r["width"] * r["scale"]))
    top = (64 - h) // 2
    return bool(((img[top + 1 : top + h - 1, :w] < r["paper"] - 30).mean(1) > 0.95).any())


def flag(rows, images):
    first_with_hash, flags = {}, defaultdict(list)
    for r, sides in zip(rows, touches_edge(images, rows)):
        i = r["index"]
        flags[i] += [f"label_{p}" for p in label_problems(r["text"])]
        if r["ink_fraction"] < 0.01:
            flags[i].append("blank")
        if (r["max_column_ink"] or 0) > 0.9 or has_horizontal_line(images[i], r):
            flags[i].append("ruled_line")
        flags[i] += [f"touches_{s}" for s in sides]
        if first_with_hash.setdefault(r["sha1"], i) != i:
            flags[i].append("duplicate_image")
    return {i: f for i, f in flags.items() if f}


def thumb(image):
    image.thumbnail((230, 70))
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class RawImages:
    def __init__(self, raw_dir):
        self.groups, _ = list_groups(raw_dir)
        self.starts = [g[3] for g in self.groups]

    def load(self, indices):
        by_group, out = defaultdict(list), {}
        for i in indices:
            by_group[bisect.bisect_right(self.starts, i) - 1].append(i)
        for g, members in by_group.items():
            path, number, _, start = self.groups[g]
            column = pq.ParquetFile(path).read_row_group(number, columns=["image"]).column("image")
            for i in members:
                out[i] = decode(column[i - start].as_py()["bytes"])
        return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    cfg = yaml.safe_load(open(parser.parse_args().config))
    processed, report = Path(cfg["processed_dir"]), Path(cfg["report_dir"])
    report.mkdir(parents=True, exist_ok=True)
    rows = pq.read_table(processed / "index.parquet").to_pylist()
    images = np.load(processed / "images.npy", mmap_mode="r")
    rng = random.Random(cfg["seed"])

    # Splits. Labels that differ only in punctuation or sign order stay together.
    keys = [word_key(reorder_signs(r["text"])) or r["text"] for r in rows]
    assignment = split_words(keys, cfg["val_fraction"], cfg["test_fraction"], cfg["seed"])
    split = [assignment[k] for k in keys]
    pq.write_table(pa.table({"index": [r["index"] for r in rows], "split": split,
                             "official_split": [r["official_split"] for r in rows]}),
                   processed / "splits.parquet")

    flags = flag(rows, images)
    with open(report / "flags.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "official_split", "file_id", "text", "reasons", "suggested_text"])
        for i in sorted(flags):
            r = rows[i]
            fixed = reorder_signs(r["text"])
            writer.writerow([i, r["official_split"], r["file_id"], r["text"], " ".join(flags[i]),
                             fixed if fixed != r["text"] and not label_problems(fixed) else ""])

    # Statistics
    words = {r["text"]: split[r["index"]] for r in rows}
    aksharas, features, where = Counter(), Counter(), defaultdict(set)
    for w, s in words.items():
        for a in split_aksharas(w):
            aksharas[a] += 1
            features.update(akshara_features(a))
            where[a].add(s)
    unseen = {a for a, s in where.items() if "train" not in s}
    copies = {sp: Counter(Counter(r["text"] for r in rows if r["official_split"] == sp).values())
              for sp in ("train", "validation", "test")}
    lengths = Counter(len(split_aksharas(w)) for w in words)
    stats = {
        "config": cfg,
        "images": len(rows),
        "distinct_labels": len(words),
        "distinct_word_keys": len(set(keys)),
        "word_length_in_aksharas": dict(sorted(lengths.items())),
        "labels_with": Counter(n for w in words for n in label_notes(w)),
        "distinct_aksharas": len(aksharas),
        "aksharas_in_one_word_only": sum(c == 1 for c in aksharas.values()),
        "most_common_aksharas": aksharas.most_common(40),
        "features_by_akshara_occurrence_in_labels": features.most_common(),
        "copies_per_word_in_official_split": {k: dict(sorted(v.items())) for k, v in copies.items()},
        "images_shrunk_to_fit_width": sum(r["width"] > 4 * r["height"] for r in rows),
        "strongest_shrink_factor": min(r["scale"] * r["height"] / 64 for r in rows),
        "flagged_images": len(flags),
        "flags": Counter(x for f in flags.values() for x in f).most_common(),
        "malformed_labels": sorted(w for w in words if label_problems(w)),
        "split_words": Counter(assignment.values()),
        "split_images": Counter(split),
        "split_by_official_split": {f"{a}/{b}": n for (a, b), n in sorted(
            Counter(zip(split, (r["official_split"] for r in rows))).items())},
        "aksharas_missing_from_train": len(unseen),
        "val_words_with_unseen_akshara": sum(
            s == "val" and bool(unseen & set(split_aksharas(w))) for w, s in words.items()),
        "test_words_with_unseen_akshara": sum(
            s == "test" and bool(unseen & set(split_aksharas(w))) for w, s in words.items()),
    }
    (report / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    # Contact sheet. Test words are left out of the random samples.
    visible = [r for r in rows if split[r["index"]] != "test"]
    sections = [("Random samples", [r["index"] for r in rng.sample(visible, 60)])]
    by_feature = defaultdict(list)
    for r in visible:
        if r["index"] not in flags:
            for name in set().union(*(akshara_features(a) for a in split_aksharas(r["text"]))):
                by_feature[name].append(r["index"])
    for name in ("anusvara", "chandrabindu", "nukta", "reph", "rakar", "conjunct", "visarga", "halant"):
        sections.append((f"Contains {name}", rng.sample(by_feature[name], min(12, len(by_feature[name])))))
    longest = sorted(visible, key=lambda r: r["scale"])
    sections.append(("Most shrunk to fit 4:1", [r["index"] for r in longest[:12]]))
    by_reason = defaultdict(list)
    for i, reasons in flags.items():
        for x in reasons:
            by_reason[x].append(i)
    seen_label = set()
    malformed = [i for i in sorted(flags) if label_problems(rows[i]["text"])
                 and not (rows[i]["text"] in seen_label or seen_label.add(rows[i]["text"]))]
    sections.append(("Flagged: malformed label (one per label)", malformed))
    for name, members in sorted(by_reason.items()):
        if not name.startswith("label_"):
            sections.append((f"Flagged: {name} ({len(members)} images)", rng.sample(members, min(12, len(members)))))

    raw = RawImages(cfg["raw_dir"]).load({i for _, m in sections for i in m})
    parts = ["""<!doctype html><meta charset="utf-8"><title>Data report</title><style>
body{font:15px system-ui,"Nirmala UI",sans-serif;margin:24px;color:#222;background:#fff}
.g{display:flex;flex-wrap:wrap;gap:12px}figure{margin:0;width:235px}
img{border:1px solid #ccc;display:block}figcaption{font-size:18px}small{color:#666}</style>
<h1>IIIT-HW-Hindi data report</h1><p>Label under each image; the number is its index.</p>"""]
    for title, members in sections:
        parts.append(f"<h2>{html.escape(title)}</h2><div class=g>")
        for i in members:
            fixed = reorder_signs(rows[i]["text"])
            note = f" &rarr; {html.escape(fixed)}" if fixed != rows[i]["text"] else ""
            parts.append(f'<figure><img src="{thumb(raw[i])}"><figcaption>{html.escape(rows[i]["text"])}'
                         f"{note} <small>{i}</small></figcaption></figure>")
        parts.append("</div>")
    (report / "report.html").write_text("\n".join(parts), encoding="utf-8")
    show = {k: v for k, v in stats.items() if k not in ("config", "most_common_aksharas")}
    print(json.dumps(show, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
