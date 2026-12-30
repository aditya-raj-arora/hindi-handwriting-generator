"""Final evaluation: draw and read every word of a split, and keep the images for the report.

  evaluate.py --split val --limit 600   rehearsal
  evaluate.py --split test              the real thing; refuses to run a second time

Real images are read as they are, and again after the VAE (the fair ceiling for generated ones).
Seen words use the images that were held out from the recogniser's training.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from hhw.data import load_manifest
from hhw.generator import Generator
from hhw.metrics import error_rates
from hhw.recogniser import read_words
from hhw.text import split_aksharas
from train_generator import PROCESSED, Judge, pick_eval
from train_recogniser import split_holdout

CHUNK = 2048


def through_vae(judge, images):
    parts = []
    for part in images.split(64):
        x = part.float()[:, None].repeat(1, 3, 1, 1) / 127.5 - 1
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            parts.append(judge.vae.to_uint8(judge.vae.encode(x).float()))
    return torch.cat(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/evaluate.yaml")
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--limit", type=int, help="only this many images per set, for a rehearsal on val")
    args = parser.parse_args()
    ev = yaml.safe_load(open(args.config))
    out = Path(ev["out_dir"]) / args.split
    if args.split == "test":
        assert not args.limit, "The test split is scored whole"
        assert not out.exists(), f"{out} exists: the test split is scored once only"
    cfg = yaml.safe_load(open(ev["generator"])) | {k: ev[k] for k in ("guidance", "sample_steps", "seed")}

    train = load_manifest(PROCESSED, "train", "generator")
    known, trained = {a for r in train for a in split_aksharas(r["text"])}, {r["text"] for r in train}
    unseen = [r for r in load_manifest(PROCESSED, args.split, "generator") if not r["malformed"]]
    assert not trained & {r["text"] for r in unseen}
    rec = yaml.safe_load(open("configs/recogniser.yaml"))
    held = split_holdout(load_manifest(PROCESSED, "train", "recogniser"), rec["seen_holdout"], rec["seed"])[1]
    sets = {"unseen_words": unseen, "seen_words": [r for r in held if r["text"] in trained]}
    if args.limit:
        # A few words with all their copies, as in the full run
        words = sorted({r["text"] for r in unseen})
        words = set(np.random.default_rng(ev["seed"]).choice(words, args.limit // 10, replace=False).tolist())
        sets = {"unseen_words": [r for r in unseen if r["text"] in words],
                "seen_words": pick_eval(sets["seen_words"], args.limit, ev["seed"])}

    saved = json.loads((PROCESSED / "latents_stats.json").read_text())
    judge = Judge(cfg, [torch.tensor(saved[k]).cuda()[:, None, None] for k in ("mean", "std")], sets)
    net = Generator(cfg["text_input"], tuple(cfg["channels"]), cfg["c_text"], blocks=cfg["blocks"]).cuda().eval()
    net.load_state_dict(torch.load(f"checkpoints/{cfg['name']}_ema/{ev['step']:06d}.pt", map_location="cpu"))

    result = {"settings": ev, "generator": cfg}
    images = {}
    for name, rows in sets.items():
        items = [{"index": r["index"], "truth": r["text"], "writer": r["writer"], "ruled_line": r["ruled_line"],
                  "new_akshara": any(a not in known for a in split_aksharas(r["text"]))} for r in rows]
        for s in range(0, len(rows), CHUNK):
            part = rows[s : s + CHUNK]
            real = torch.from_numpy(np.stack([judge.real[r["index"]] for r in part])).cuda()
            writer = torch.tensor([r["writer"] for r in part]).cuda()
            made = {"real": real, "real_vae": through_vae(judge, real),
                    "generated": judge.draw(net, judge.prepared[name][s : s + CHUNK], writer, seed=1 + s // CHUNK)}
            for kind, x in made.items():
                for item, word in zip(items[s:], read_words(judge.reader, x)):
                    item[kind] = word
                if kind != "real":
                    images.setdefault(f"{name}_{kind}", []).append(x.cpu().numpy())
            torch.cuda.empty_cache()
            print(name, s + len(part), "of", len(rows), flush=True)
        result[name] = items
    out.mkdir(parents=True, exist_ok=True)
    for name, parts in images.items():
        np.save(out / f"{name}.npy", np.concatenate(parts))
    (out / "readings.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    for name in sets:
        for kind in ("real", "real_vae", "generated"):
            print(name, kind, error_rates([i["truth"] for i in result[name]], [i[kind] for i in result[name]]))
    print(f"peak VRAM {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
