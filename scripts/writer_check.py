"""Can writers be told apart by style? The dataset copy has no writer IDs.

A small network learns to pair the left and right halves of one word image among
several copies of that same word, so only style can help. Images are then
clustered by style. Three checks need no writer labels:
  halves_agree   how often both halves of an image land in the same cluster
  same_word      how often two copies of one word share a cluster, against chance.
                 If clusters were writers and each wrote a word once, this is ~0
  official       whether official splits (said to separate writers) use different clusters
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch import nn

from hhw.text import word_key


class StyleNet(nn.Module):
    def __init__(self, dim):
        super().__init__()
        layers, c_in = [], 1
        for c in (32, 64, 128, 256):
            layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
                       nn.Conv2d(c, c, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU()]
            c_in = c
        self.body, self.head = nn.Sequential(*layers), nn.Linear(256, dim)

    def forward(self, x):
        return F.normalize(self.head(self.body(x).mean((2, 3))).float(), dim=1)


def shift_rows(x, limit):
    """Move each image up or down by a random amount, filling with paper."""
    n, h, w = x.shape
    offset = torch.randint(-limit, limit + 1, (n, 1), device=x.device)
    rows = torch.arange(h, device=x.device) + limit + offset
    return F.pad(x, (0, 0, limit, limit)).gather(1, rows[:, :, None].expand(-1, -1, w))


def crops(images, idx, middle, paper, contrast, width, jitter, gap, shift):
    """Left and right halves as (n, 1, 64, width), ink 0..1, equal contrast for all pens.

    A gap between the halves, and separate vertical shifts in training, stop the
    network from matching them by where the headline meets instead of by style.
    """
    x = images[idx].float()
    x = ((paper[idx, None, None] - x) / contrast[idx, None, None]).clamp(0, 1.5)
    x = F.pad(x, (width + gap, width + gap))
    m = middle[idx] + width + gap
    if jitter:
        m = m + torch.randint(-8, 9, m.shape, device=m.device)
    cols = torch.arange(width, device=x.device)
    left = (m[:, None] - gap - width + cols)[:, None, :].expand(-1, x.shape[1], -1)
    right = (m[:, None] + gap + cols)[:, None, :].expand(-1, x.shape[1], -1)
    halves = [x.gather(2, left), x.gather(2, right)]
    if jitter:
        halves = [shift_rows(h, shift) for h in halves]
    return halves[0][:, None], halves[1][:, None]


def kmeans(x, k, seed, restarts=5, iters=50):
    gen = torch.Generator(device=x.device).manual_seed(seed)
    best = None
    for _ in range(restarts):
        c = x[torch.randperm(len(x), generator=gen, device=x.device)[:k]]
        for _ in range(iters):
            a = (x @ c.T).argmax(1)
            sums = torch.zeros_like(c).index_add_(0, a, x)
            c = F.normalize(sums + 1e-6 * c, dim=1)
        score = (x @ c.T).max(1).values.mean().item()
        if best is None or score > best[0]:
            best = (score, c, a)
    return best[1], best[2]


def same_word_rate(labels, groups):
    same = total = 0
    for members in groups:
        counts = np.bincount(labels[members])
        same += (counts * (counts - 1)).sum()
        total += len(members) * (len(members) - 1)
    return float(same / total)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/writer_check.yaml")
    cfg = yaml.safe_load(open(parser.parse_args().config))
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    rows = [r for r in pq.read_table(Path(cfg["processed_dir"]) / "index.parquet").to_pylist()
            if r["ink_fraction"] >= 0.01]
    keep = np.array([r["index"] for r in rows])
    data = np.load(Path(cfg["processed_dir"]) / "images.npy", mmap_mode="r")
    images = torch.empty((len(keep), *data.shape[1:]), dtype=torch.uint8, device="cuda")
    for s in range(0, len(keep), 8192):  # copy in pieces to keep RAM use low
        images[s : s + 8192] = torch.from_numpy(data[keep[s : s + 8192]]).cuda()
    paper = torch.tensor([r["paper"] for r in rows], device="cuda").float()
    ink_gray = torch.tensor([.3 * r["ink_r"] + .59 * r["ink_g"] + .11 * r["ink_b"] for r in rows], device="cuda")
    contrast = (paper - ink_gray).clamp(min=20)
    middle = torch.tensor([round((r["ink_left"] + r["ink_right"]) / 2 * r["scale"]) for r in rows], device="cuda")

    by_word = defaultdict(list)
    for i, r in enumerate(rows):
        by_word[word_key(r["text"])].append(i)
    groups = [np.array(m) for m in by_word.values()]
    big = [g for g in groups if len(g) >= cfg["copies_per_word"]]

    net = StyleNet(cfg["embed_dim"]).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=cfg["steps"])
    start = time.perf_counter()
    for step in range(1, cfg["steps"] + 1):
        chosen = rng.choice(len(big), cfg["words_per_batch"], replace=False)
        idx = np.concatenate([rng.choice(big[g], cfg["copies_per_word"], replace=False) for g in chosen])
        idx = torch.from_numpy(idx).cuda()
        a, b = crops(images, idx, middle, paper, contrast, cfg["crop_width"], True, cfg["gap"], cfg["vertical_shift"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            za, zb = net(torch.cat([a, b])).chunk(2)
        # Compare only copies of the same word, so that content gives nothing away.
        k = cfg["copies_per_word"]
        logits = za.view(-1, k, za.shape[1]) @ zb.view(-1, k, zb.shape[1]).mT / cfg["temperature"]
        target = torch.arange(k, device="cuda").repeat(len(logits))
        loss = (F.cross_entropy(logits.flatten(0, 1), target)
                + F.cross_entropy(logits.mT.flatten(0, 1), target)) / 2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0:
            acc = (logits.argmax(2).flatten() == target).float().mean().item()
            print(f"step {step} loss {loss.item():.3f} match {acc:.3f} {time.perf_counter() - start:.0f}s", flush=True)

    net.eval()
    parts = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(keep), 1024):
            idx = torch.arange(s, min(s + 1024, len(keep)), device="cuda")
            a, b = crops(images, idx, middle, paper, contrast, cfg["crop_width"], False, cfg["gap"], cfg["vertical_shift"])
            parts.append(torch.stack([net(a), net(b)], 1))
    halves = torch.cat(parts)
    whole = F.normalize(halves.sum(1), dim=1)

    official = np.array([r["official_split"] for r in rows])
    report = {"config": cfg, "images": len(rows), "clusters": {}}
    for k in cfg["cluster_counts"]:
        centres, labels = kmeans(whole, k, cfg["seed"])
        la, lb = ((halves[:, j] @ centres.T).argmax(1) for j in (0, 1))
        labels = labels.cpu().numpy()
        share = np.bincount(labels, minlength=k) / len(labels)
        report["clusters"][k] = {
            "halves_agree": round((la == lb).float().mean().item(), 3),
            "same_word_same_cluster": round(same_word_rate(labels, groups), 4),
            "chance": round(float((share**2).sum()), 4),
            "sizes": np.bincount(labels, minlength=k).tolist(),
            "official_share": {s: np.round(np.bincount(labels[official == s], minlength=k)
                                           / (official == s).sum(), 3).tolist()
                               for s in ("train", "validation", "test")},
        }
        if k == cfg["main_cluster_count"]:
            np.savez(out / "clusters.npz", index=keep, cluster=labels)
            sheet = Image.new("L", (6 * 260, k * 70), 255)
            for c in range(k):
                for j, i in enumerate(rng.choice(np.flatnonzero(labels == c), 6)):
                    sheet.paste(Image.fromarray(np.asarray(data[keep[i]])), (j * 260, c * 70))
            sheet.save(out / "clusters.png")
    (out / "report.json").write_text(json.dumps(report, indent=1))
    for k, r in report["clusters"].items():
        print(k, json.dumps(r))


if __name__ == "__main__":
    main()
