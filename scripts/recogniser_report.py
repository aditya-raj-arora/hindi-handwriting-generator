"""Where does the recogniser fail on real writing? Reads outputs/recogniser/predictions.json.

Writes error_stats.json and report.html next to it.
"""

import argparse
import html
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

from hhw.data import load_manifest
from hhw.metrics import edit_distance, error_rates
from hhw.text import akshara_features, split_aksharas
from vae_test import picture


def align(a, b):
    """Pairs (from a, from b) of a cheapest alignment; None marks a gap."""
    cost = [[i + j if 0 in (i, j) else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost[i][j] = min(cost[i - 1][j] + 1, cost[i][j - 1] + 1, cost[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    i, j, pairs = len(a), len(b), []
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            i, j = i - 1, j - 1
            pairs.append((a[i], b[j]))
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
            pairs.append((a[i], None))
        else:
            j -= 1
            pairs.append((None, b[j]))
    return pairs[::-1]


def rates(items):
    return error_rates([p["truth"] for p in items], [p["read"] for p in items]) if items else {"n": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/recogniser.yaml")
    cfg = yaml.safe_load(open(parser.parse_args().config))
    out = Path(cfg["out_dir"])
    predictions = json.loads((out / "predictions.json").read_text(encoding="utf-8"))
    unseen = predictions["unseen_words"]
    writer = {r["index"]: r["writer"] for r in load_manifest(cfg["processed_dir"], "val", "recogniser")}
    known = {a for r in load_manifest(cfg["processed_dir"], "train", "recogniser") for a in split_aksharas(r["text"])}

    groups, akshara_total, akshara_wrong = defaultdict(list), Counter(), Counter()
    confusions, characters = Counter(), Counter()
    for p in unseen:
        parts = split_aksharas(p["truth"])
        features = set().union(*(akshara_features(a) for a in parts))
        for name in features or {"no marks or conjuncts"}:
            groups[f"word contains {name}"].append(p)
        groups["has an akshara never seen in training" if set(parts) - known else "all aksharas seen in training"].append(p)
        groups[f"official split {p['official_split']}"].append(p)
        groups[f"length {min(len(parts), 6)}{'+' if len(parts) >= 6 else ''}"].append(p)
        groups["strokes reach the crop edge" if "touches_" in p["flags"] else "inside the crop"].append(p)
        groups[f"writer {writer[p['index']]:02d}"].append(p)
        for a, b in align(parts, split_aksharas(p["read"])):
            for name in akshara_features(a) or {"plain"} if a else ():
                akshara_total[name] += 1
                akshara_wrong[name] += a != b
        for a, b in align(p["truth"], p["read"]):
            characters[a] += a is not None
            if a != b:
                confusions[f"{a or '(nothing)'} -> {b or '(nothing)'}"] += 1

    # How often do all copies of a word fail? That points at the label, not the reader
    by_word = defaultdict(list)
    for p in unseen:
        by_word[p["truth"]].append(p["read"] == p["truth"])
    stats = {
        "overall": {name: rates(items) for name, items in predictions.items()},
        "wrong_by_one_character": sum(edit_distance(p["truth"], p["read"]) == 1 for p in unseen),
        "wrong": sum(p["truth"] != p["read"] for p in unseen),
        "words": len(by_word),
        "words_never_read_correctly": sorted(w for w, ok in by_word.items() if not any(ok)),
        "groups": {name: rates(items) for name, items in sorted(groups.items())},
        "akshara_error_percent": {k: [round(100 * akshara_wrong[k] / n, 2), n] for k, n in akshara_total.most_common()},
        "top_confusions": confusions.most_common(30),
    }
    (out / "error_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")

    images = np.load(Path(cfg["processed_dir"]) / "images_trimmed.npy", mmap_mode="r")
    rng = random.Random(cfg["seed"])
    wrong = [p for p in unseen if p["truth"] != p["read"]]
    parts = ["""<!doctype html><meta charset="utf-8"><title>Recogniser report</title><style>
body{font:15px system-ui,"Nirmala UI",sans-serif;margin:24px;color:#222;background:#fff}
.g{display:flex;flex-wrap:wrap;gap:14px}figure{margin:0;width:260px}img{border:1px solid #ccc}
figcaption{font-size:19px}.no{color:#c22}td,th{padding:2px 12px 2px 0;text-align:left}</style>
<h1>Recogniser on real handwriting, words not seen in training</h1>""",
             "<table><tr><th>Group<th>Images<th>CER %<th>Akshara errors %<th>WER %"]
    for name, r in {**stats["overall"], **stats["groups"]}.items():
        parts.append(f"<tr><td>{html.escape(name)}<td>{r['n']}<td>{r.get('cer', '')}<td>{r.get('aer', '')}<td>{r.get('wer', '')}")
    parts.append("</table>")
    for title, items in (("Random words", rng.sample(unseen, 40)), ("Random mistakes", rng.sample(wrong, min(80, len(wrong))))):
        parts.append(f"<h2>{title}</h2><p>Label, then what the recogniser read if different.</p><div class=g>")
        for p in items:
            miss = "" if p["read"] == p["truth"] else f' <span class=no>{html.escape(p["read"]) or "(empty)"}</span>'
            parts.append(f'<figure><img src="{picture(np.asarray(images[p["index"]]), 256)}">'
                         f'<figcaption>{html.escape(p["truth"])}{miss}</figcaption></figure>')
        parts.append("</div>")
    (out / "report.html").write_text("\n".join(parts), encoding="utf-8")
    print(json.dumps(stats, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
