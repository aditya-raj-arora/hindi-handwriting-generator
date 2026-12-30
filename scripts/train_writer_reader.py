"""Train a small classifier that names the writer (1 to 12) of a real image.

It judges whether generated words look like the writer that was asked for. It sees
ink only (to_ink removes the paper shade) and learns from real training images.
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch import nn

from hhw.data import load_manifest
from hhw.recogniser import Residual, augment, to_ink
from train_generator import PROCESSED
from train_recogniser import to_gpu

PATH = Path("checkpoints/writer_reader.pt")


def build():
    layers, c = [], 1
    for c_out in (32, 64, 128, 256):
        layers += [Residual(c, c_out), nn.MaxPool2d(2)]
        c = c_out
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(c, 12))


def load_writer_reader():
    net = build()
    net.load_state_dict(torch.load(PATH, map_location="cpu")["net"])
    return net.cuda().eval()


@torch.no_grad()
def name_writers(net, images):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return torch.cat([net(to_ink(x)[:, None]).argmax(1) + 1 for x in images.split(512)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/evaluate.yaml")
    cfg = yaml.safe_load(open(parser.parse_args().config))
    torch.manual_seed(cfg["seed"])
    data = {s: load_manifest(PROCESSED, s, "generator") for s in ("train", "val")}
    x, val = (to_gpu(PROCESSED, rows) for rows in data.values())
    y, y_val = (torch.tensor([r["writer"] for r in rows]).cuda() for rows in data.values())
    net = build().cuda()
    steps, batch = len(x) // 256, 256
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=cfg["writer_epochs"] * steps)
    for epoch in range(cfg["writer_epochs"]):
        net.train()
        start = time.perf_counter()
        for i in torch.randperm(len(x), device="cuda")[: steps * batch].split(batch):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(net(augment(to_ink(x[i]), max_shear=0.03, min_scale=0.95)[:, None]), y[i] - 1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        net.eval()
        right = (name_writers(net, val) == y_val).float().mean().item()
        print(f"epoch {epoch + 1}: val {100 * right:.1f}% right, {time.perf_counter() - start:.0f} s", flush=True)
    torch.save({"net": net.state_dict(), "config": cfg, "val_percent": 100 * right}, PATH)


if __name__ == "__main__":
    main()
