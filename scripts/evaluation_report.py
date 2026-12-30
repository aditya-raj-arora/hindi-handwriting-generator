"""Evaluation report from the images and readings saved by evaluate.py. Can be rerun freely: it draws nothing new.

Writes stats.json, gallery.html, sheet_*.png, and numbered sheets for judging dots by eye without
knowing which images are real (dots_*.png; the answers are in dots_key.json).
"""

import argparse
import html
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, features
from pytorch_fid.inception import InceptionV3

from hhw.metrics import edit_distance, error_rates
from hhw.text import akshara_features, split_aksharas
from recogniser_report import align
from train_generator import PROCESSED
from train_writer_reader import load_writer_reader, name_writers
from vae_test import picture

KINDS = ("real", "real_vae", "generated")
FONT = "/mnt/c/Windows/Fonts/Nirmala.ttc"  # only for the sheets


def rates(items):
    return {k: error_rates([i["truth"] for i in items], [i[k] for i in items]) for k in KINDS}


def gap(items, a="generated", b="real_vae", draws=5000):
    """a minus b in percent, with a 95% range from resampling whole words."""
    words, at = np.unique([i["truth"] for i in items], return_inverse=True)
    rng = np.random.default_rng(0)
    pick = np.stack([np.bincount(rng.integers(len(words), size=len(words)), minlength=len(words)) for _ in range(draws)])
    out = {}
    for name, score, size in (("cer", edit_distance, [len(i["truth"]) for i in items]), ("wer", lambda t, r: t != r, None)):
        d = np.bincount(at, [float(score(i["truth"], i[a])) - float(score(i["truth"], i[b])) for i in items])
        n = np.bincount(at, size)
        out[name] = [round(100 * d.sum() / n.sum(), 2), *np.percentile(100 * (pick @ d) / (pick @ n), [2.5, 97.5]).round(2).tolist()]
    return out


def by_type(items):
    groups, total, wrong, confusions = defaultdict(list), Counter(), {k: Counter() for k in KINDS}, {k: Counter() for k in KINDS}
    for i in items:
        parts = split_aksharas(i["truth"])
        found = set().union(*(akshara_features(a) for a in parts))
        for name in found or {"no marks or conjuncts"}:
            groups[f"contains {name}"].append(i)
        groups["with a new akshara" if i["new_akshara"] else "known aksharas"].append(i)
        groups[f"length {min(len(parts), 6)}{'+' if len(parts) >= 6 else ''}"].append(i)
        if len(parts) >= 6:
            groups[f"length {'6-7' if len(parts) < 8 else '8+'}, {'with a new akshara' if i['new_akshara'] else 'known aksharas'}"].append(i)
        groups[f"writer {i['writer']:02d}"].append(i)
        for a in parts:
            total.update(akshara_features(a) or {"plain"})
        for k in KINDS:
            for a, b in align(parts, split_aksharas(i[k])):
                if a and a != b:
                    wrong[k].update(akshara_features(a) or {"plain"})
            confusions[k].update(f"{a or '(nothing)'} -> {b or '(nothing)'}" for a, b in align(i["truth"], i[k]) if a != b)
    return {"groups": {g: rates(x) for g, x in sorted(groups.items())},
            "akshara_error_percent": {f: {"n": n} | {k: round(100 * wrong[k][f] / n, 2) for k in KINDS} for f, n in total.most_common()},
            "top_confusions": {k: c.most_common(20) for k, c in confusions.items()}}


@torch.no_grad()
def inception(images):
    net = InceptionV3([3]).cuda().eval()
    out = []
    for x in torch.from_numpy(images).split(128):
        out.append(net(x.cuda().float()[:, None].repeat(1, 3, 1, 1) / 255)[0].flatten(1).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def frechet_distance(a, b):
    """The FID formula: distance between two feature sets seen as bell curves. a, b: numpy (n, features)."""
    a, b = (torch.from_numpy(x).cuda().double() for x in (a, b))
    s1, s2 = torch.cov(a.T), torch.cov(b.T)
    values, vectors = torch.linalg.eigh(s1)
    root = vectors * values.clamp(min=0).sqrt() @ vectors.T
    shared = torch.linalg.eigvalsh(root @ s2 @ root).clamp(min=0).sqrt().sum()
    return ((a.mean(0) - b.mean(0)).square().sum() + s1.trace() + s2.trace() - 2 * shared).item()


def kid(a, b, size=1000, draws=50):
    """Kernel distance x 1000: mean and spread over random subsets."""
    rng, a, b, scores = np.random.default_rng(0), torch.from_numpy(a).cuda(), torch.from_numpy(b).cuda(), []
    size = min(size, len(a), len(b))
    for _ in range(draws):
        x, y = (z[torch.from_numpy(rng.choice(len(z), size, replace=False)).cuda()] for z in (a, b))
        xx, yy, xy = ((p @ q.T / p.shape[1] + 1) ** 3 for p, q in ((x, x), (y, y), (x, y)))
        scores.append(((xx.sum() - xx.trace() + yy.sum() - yy.trace()) / (size * (size - 1)) - 2 * xy.mean()).item())
    return [round(1000 * float(np.mean(scores)), 3), round(1000 * float(np.std(scores)), 3)]


def quality(items, images):
    """Distance to real images. Half of each word's copies are the reference; the other half is compared."""
    seen, second = Counter(), []
    for i in items:
        second.append(seen[i["truth"]] % 2 == 1)
        seen[i["truth"]] += 1
    second = np.array(second)
    reference = inception(images["real"][~second])
    sets = {"other real images (floor)": images["real"][second], "other real images, after VAE": images["real_vae"][second],
            "generated": images["generated"][second]}
    result = {"reference images": int((~second).sum())}
    for name, x in sets.items():
        f = inception(x)
        result[name] = {"n": len(x), "fid": round(frechet_distance(reference, f), 2), "kid_x1000": kid(reference, f)}
    return result


def dot_sheets(items, images, out, each=48, per_sheet=24):
    """Words with a dot that the judge read as correct, real and generated mixed at random."""
    assert features.check("raqm"), "Pillow needs raqm to write Devanagari properly"
    rng, cases = np.random.default_rng(0), []
    for mark in ("anusvara", "nukta"):
        for kind in ("real_vae", "generated"):
            pool = [n for n, i in enumerate(items) if i[kind] == i["truth"]
                    and any(mark in akshara_features(a) for a in split_aksharas(i["truth"]))]
            cases += [{"item": int(n), "kind": kind, "mark": mark, "truth": items[n]["truth"]}
                      for n in rng.choice(pool, min(each, len(pool)), replace=False)]
    cases = [cases[i] for i in rng.permutation(len(cases))]
    for s in range(0, len(cases), per_sheet):
        sheet = Image.new("L", (3 * 540, 8 * 190), 255)
        draw = ImageDraw.Draw(sheet)
        for j, c in enumerate(cases[s : s + per_sheet]):
            x, y = 540 * (j % 3), 190 * (j // 3)
            draw.text((x + 8, y), f"{s + j}: {c['truth']}", font=ImageFont.truetype(FONT, 26), fill=0)
            sheet.paste(Image.fromarray(images[c["kind"]][c["item"]]).resize((512, 128), Image.Resampling.BICUBIC), (x + 8, y + 46))
        sheet.save(out / f"dots_{s // per_sheet}.png")
    (out / "dots_key.json").write_text(json.dumps(cases, ensure_ascii=False, indent=0), encoding="utf-8")


def sheets(items, images, out):
    """PNG sheets, real | generated: random words, random misread words, and the worst ones."""
    rng = np.random.default_rng(1)
    errors = [edit_distance(i["truth"], i["generated"]) for i in items]
    wrong, worst = [n for n, e in enumerate(errors) if e], {}
    for n in sorted(wrong, key=lambda n: -errors[n]):
        worst.setdefault(items[n]["truth"], n)
    for name, chosen in (("random", rng.choice(len(items), 24, replace=False)),
                         ("failures", rng.choice(wrong, 24, replace=False)), ("worst", list(worst.values())[:24])):
        sheet = Image.new("L", (3 * 540, 8 * 122), 255)
        draw = ImageDraw.Draw(sheet)
        for j, n in enumerate(chosen):
            i, x, y = items[n], 540 * (j % 3) + 5, 122 * (j // 3)
            read = "" if i["generated"] == i["truth"] else f"   read: {i['generated'] or '(empty)'}"
            draw.text((x, y), i["truth"] + read, font=ImageFont.truetype(FONT, 22), fill=0)
            sheet.paste(Image.fromarray(np.hstack([images["real"][n], images["generated"][n]])), (x, y + 38))
        sheet.save(out / f"sheet_{name}.png")


def gallery(items, images, out):
    rng = np.random.default_rng(0)
    pick = lambda pool, n: rng.choice(pool, min(n, len(pool)), replace=False).tolist() if len(pool) else []
    wrong = [n for n, i in enumerate(items) if i["generated"] != i["truth"]]
    worst = sorted(wrong, key=lambda n: -edit_distance(items[n]["truth"], items[n]["generated"]) / len(items[n]["truth"]))
    parts = ["""<!doctype html><meta charset="utf-8"><title>Generated words</title><style>
body{font:15px system-ui,"Nirmala UI",sans-serif;margin:24px;color:#222;background:#fff}
.g{display:flex;flex-wrap:wrap;gap:14px}figure{margin:0;width:260px}img{border:1px solid #ccc;display:block}
figcaption{font-size:19px}.no{color:#c22}</style><h1>Generated handwriting, words not seen in training</h1>
<p>Each pair: a real image by that writer, then the generated one. Red: what the recogniser read, if wrong.</p>"""]
    for title, chosen in (("Random words, not selected", pick(range(len(items)), 60)), ("Random misread words", pick(wrong, 60)),
                          ("Most badly misread words", worst[:40]),
                          ("Random words with an akshara not in training", pick([n for n, i in enumerate(items) if i["new_akshara"]], 40))):
        parts.append(f"<h2>{title}</h2><div class=g>")
        for n in chosen:
            i = items[n]
            miss = "" if i["generated"] == i["truth"] else f' <span class=no>{html.escape(i["generated"]) or "(empty)"}</span>'
            parts.append(f'<figure><img src="{picture(np.asarray(images["real"][n]), 256)}"><img src="{picture(images["generated"][n], 256)}">'
                         f'<figcaption>{html.escape(i["truth"])}{miss} <small>writer {i["writer"]}</small></figcaption></figure>')
        parts.append("</div>")
    (out / "gallery.html").write_text("\n".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], required=True)
    out = Path("outputs/evaluation") / parser.parse_args().split
    saved = json.loads((out / "readings.json").read_text(encoding="utf-8"))
    everything = np.load(PROCESSED / "images_trimmed.npy", mmap_mode="r")
    stats, reader = {"settings": saved["settings"]}, load_writer_reader()
    for name in ("unseen_words", "seen_words"):
        items = saved[name]
        images = {"real": everything[np.array([i["index"] for i in items])]} | {
            k: np.load(out / f"{name}_{k}.npy") for k in KINDS[1:]}
        writer = np.array([i["writer"] for i in items])
        named = {k: name_writers(reader, torch.from_numpy(images[k]).cuda()).cpu().numpy() for k in KINDS}
        stats[name] = {"words": len({i["truth"] for i in items}), "rates": rates(items),
                       "generated_minus_real_after_vae": gap(items),
                       "writer_named_right_percent": {k: round(100 * float((v == writer).mean()), 1) for k, v in named.items()},
                       "writer_right_by_writer": {k: {int(w): round(100 * float((v == writer)[writer == w].mean()), 1) for w in np.unique(writer)}
                                                  for k, v in named.items()}}
        if name == "unseen_words":
            new = [i for i in items if i["new_akshara"]]
            stats[name]["gap_known_aksharas"] = gap([i for i in items if not i["new_akshara"]])
            stats[name]["gap_new_aksharas"] = gap(new) if new else None
            stats[name]["both"] = dict(Counter(f"real {'right' if i['real_vae'] == i['truth'] else 'wrong'}, generated "
                                               f"{'right' if i['generated'] == i['truth'] else 'wrong'}" for i in items))
            right = {k: {i["truth"] for i in items if i[k] == i["truth"]} for k in KINDS}
            stats[name]["words_never_read_right"] = {k: stats[name]["words"] - len(v) for k, v in right.items()}
            stats[name] |= by_type(items)
            stats["image_quality"] = quality(items, images)
            dot_sheets(items, images, out)
            sheets(items, images, out)
            gallery(items, images, out)
    (out / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
