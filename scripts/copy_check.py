"""Does the generator copy training images? Compares ink overlap with real images of the same word and writer.

Writers often wrote a word more than once. So the natural closeness of two real copies is
the yardstick: a generated image that is much closer to a real one than that is a copy.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from hhw.data import load_manifest
from hhw.generator import Generator
from hhw.recogniser import to_ink
from train_generator import PROCESSED, Judge


def closeness(a, b, reach=3):
    """Best correlation of lightly blurred ink over small shifts. a, b: uint8 (n, 64, 256)."""
    a, b = (F.avg_pool2d(to_ink(x).float().reshape(-1, 1, 64, 256), 3, 1, 1) for x in (a, b))
    norm = lambda x: F.normalize((x - x.mean((2, 3), keepdim=True)).flatten(1), dim=1)
    a, best = norm(a), None
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            score = (a * norm(torch.roll(b, (dy, dx), (2, 3)))).sum(1)
            best = score if best is None else torch.maximum(best, score)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--n", type=int, default=400)
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    groups = defaultdict(list)
    for r in load_manifest(PROCESSED, "train", "generator"):
        groups[r["text"], r["writer"]].append(r)
    groups = [g for _, g in sorted(groups.items()) if len(g) >= 2]
    rng = np.random.default_rng(cfg["seed"])
    groups = [groups[i] for i in rng.choice(len(groups), args.n, replace=False)]
    left_out = [g.pop(rng.integers(len(g))) for g in groups]  # the real image that plays the generated one's part

    saved = json.loads((PROCESSED / "latents_stats.json").read_text())
    judge = Judge(cfg, [torch.tensor(saved[k]).cuda()[:, None, None] for k in ("mean", "std")], {"x": left_out})
    net = Generator(cfg["text_input"], tuple(cfg["channels"]), cfg["c_text"], blocks=cfg["blocks"]).cuda().eval()
    net.load_state_dict(torch.load(f"checkpoints/{cfg['name']}_ema/{args.step:06d}.pt", map_location="cpu"))
    writer = torch.tensor([r["writer"] for r in left_out]).cuda()
    fake, again = (judge.draw(net, judge.prepared["x"], writer, seed=s) for s in (1, 2))
    load = lambda rows: torch.from_numpy(np.stack([judge.real[r["index"]] for r in rows])).cuda()
    real = load(left_out)
    owner = torch.tensor([i for i, g in enumerate(groups) for _ in g]).cuda()
    others = load([r for g in groups for r in g])

    def nearest(images):
        scores = torch.cat([closeness(images[o], b) for o, b in zip(owner.split(256), others.split(256))])
        return torch.full((args.n,), -1.0).cuda().scatter_reduce(0, owner, scores, "amax")

    a, b = nearest(real), nearest(fake)
    c = torch.maximum(b, closeness(fake, real))
    result = {"config": cfg, "step": args.step, "words": args.n}
    limit = a.quantile(0.99)
    for name, x in {"real to nearest other real": a, "generated to nearest of the same real": b,
                    "generated to nearest real, all copies": c, "generated to generated, other noise": closeness(fake, again)}.items():
        q = [round(v, 3) for v in x.quantile(torch.tensor([0.05, 0.5, 0.95, 0.99]).cuda()).tolist()]
        result[name] = {"5/50/95/99%": q, "above real 99% point": round(100 * (x > limit).float().mean().item(), 1)}
        print(name, result[name])
    out = Path("outputs/copy_check")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{cfg['name']}_{args.step:06d}.json").write_text(json.dumps(result, indent=1))
    # The closest cases: nearest real | generated | generated with other noise
    scores = torch.cat([closeness(fake[o], x) for o, x in zip(owner.split(256), others.split(256))])
    rows = []
    for i in c.argsort(descending=True)[:16].tolist():
        mine = (owner == i).nonzero()[:, 0]
        best = others[mine[scores[mine].argmax()]] if scores[mine].max() >= c[i] - 1e-6 else real[i]
        rows.append(torch.cat([best, fake[i], again[i]], 1))
    Image.fromarray(torch.cat(rows).cpu().numpy()).save(out / f"{cfg['name']}_{args.step:06d}_closest.png")


if __name__ == "__main__":
    main()
