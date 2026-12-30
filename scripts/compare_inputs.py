"""Compare finished generators, or saved steps of one, on the same unseen (val) words, writers and noise. Test is not read.

First run with --config for each generator, then with --report to compare them.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from hhw.data import load_manifest
from hhw.generator import Generator
from hhw.metrics import edit_distance, error_rates
from hhw.recogniser import read_words
from hhw.text import split_aksharas
from train_generator import PROCESSED, Judge, pick_eval

OUT, COPIES = Path("outputs/compare_inputs"), 4


def draw_and_read(config, step=None, guidance=None):
    cfg = yaml.safe_load(open(config))
    name = cfg["name"] + (f"_{step:06d}" if step else "") + (f"_g{guidance:g}" if guidance else "")
    cfg["guidance"] = guidance or cfg["guidance"]
    known = {a for r in load_manifest(PROCESSED, "train", "generator") for a in split_aksharas(r["text"])}
    val = [r for r in load_manifest(PROCESSED, "val", "generator") if not r["malformed"]]
    rows = pick_eval(val, len(val), cfg["seed"], per_word=COPIES)
    texts, writer = [r["text"] for r in rows], torch.tensor([r["writer"] for r in rows]).cuda()
    saved = json.loads((PROCESSED / "latents_stats.json").read_text())
    judge = Judge(cfg, [torch.tensor(saved[k]).cuda()[:, None, None] for k in ("mean", "std")], {"val": rows})
    net = Generator(cfg["text_input"], tuple(cfg["channels"]), cfg["c_text"], blocks=cfg["blocks"]).cuda().eval()
    if step:
        weights = torch.load(f"checkpoints/{cfg['name']}_ema/{step:06d}.pt", map_location="cpu")
    else:
        weights = torch.load(f"checkpoints/{cfg['name']}.pt", map_location="cpu", weights_only=False)["objects"]["ema"]
    net.load_state_dict(weights)
    real = torch.from_numpy(np.stack([judge.real[r["index"]] for r in rows]))
    real_read = []
    for part in real.split(64):
        x = part.cuda().float()[:, None].repeat(1, 3, 1, 1) / 127.5 - 1
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            real_read += read_words(judge.reader, judge.vae.to_uint8(judge.vae.encode(x).float()))
    torch.cuda.empty_cache()
    print(len(rows), "real images read", flush=True)
    result = {"config": cfg, "text": texts, "writer": writer.tolist(), "real": real_read,
              "new_akshara": [any(a not in known for a in split_aksharas(t)) for t in texts],
              "read": read_words(judge.reader, judge.draw(net, judge.prepared["val"], writer))}
    print(f"peak VRAM {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False))


def report(names):
    a, b = (json.loads((OUT / f"{n}.json").read_text()) for n in names)
    assert a["text"] == b["text"] and a["writer"] == b["writer"] and a["real"] == b["real"]
    text, new = np.array(a["text"], object), np.array(a["new_akshara"])
    lines = {}
    for group, keep in {"all": new | ~new, "known aksharas": ~new, "with a new akshara": new}.items():
        lines[group] = {name: error_rates(text[keep].tolist(), np.array(read, object)[keep].tolist())
                        for name, read in (("real after VAE", a["real"]), (names[0], a["read"]), (names[1], b["read"]))}
    # Resample whole words, since copies of one word are not independent
    rng = np.random.default_rng(0)
    first, second = np.array(a["read"], object), np.array(b["read"], object)
    for group, keep in {"all": new | ~new, "known aksharas": ~new, "with a new akshara": new}.items():
        truth = text[keep]
        words, at = np.unique(truth.astype(str), return_inverse=True)
        pick = np.stack([np.bincount(rng.integers(len(words), size=len(words)), minlength=len(words)) for _ in range(5000)])
        length = np.bincount(at, [len(t) for t in truth])
        for what, score, size in (("cer", edit_distance, length), ("wer", lambda t, r: t != r, np.bincount(at))):
            gap = np.bincount(at, [float(score(t, x)) - float(score(t, y))
                                   for t, x, y in zip(truth, first[keep], second[keep])])
            d = 100 * (pick @ gap) / (pick @ size)
            lines[f"{what} {names[0]} minus {names[1]}, {group}"] = {
                "gap": round(100 * gap.sum() / size.sum(), 2), "95% range": np.percentile(d, [2.5, 97.5]).round(2).tolist()}
    (OUT / f"report_{names[0]}_{names[1]}.json").write_text(json.dumps(lines, indent=1))
    for k, v in lines.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--step", type=int, help="a kept copy of the averaged weights; default is the last checkpoint")
    parser.add_argument("--guidance", type=float)
    parser.add_argument("--report", nargs=2)
    args = parser.parse_args()
    report(args.report) if args.report else draw_and_read(args.config, args.step, args.guidance)
