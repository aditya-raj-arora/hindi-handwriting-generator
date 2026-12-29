"""Check the GPU setup: mixed-precision training, peak VRAM, exact resume.

Trains a tiny convolutional denoiser on random images, saves half way, finishes,
then reloads the checkpoint and repeats the second half. Both runs must give
identical losses and weights.
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import yaml
from torch import nn

from hhw.checkpoint import load_checkpoint, save_checkpoint


def make_model(ch):
    return nn.Sequential(
        nn.Conv2d(1, ch, 3, padding=1), nn.GroupNorm(8, ch), nn.SiLU(),
        nn.Conv2d(ch, 2 * ch, 3, stride=2, padding=1), nn.GroupNorm(8, 2 * ch), nn.SiLU(),
        nn.Dropout(0.1),
        nn.Conv2d(2 * ch, 2 * ch, 3, padding=1), nn.GroupNorm(8, 2 * ch), nn.SiLU(),
        nn.ConvTranspose2d(2 * ch, ch, 2, stride=2), nn.SiLU(),
        nn.Conv2d(ch, 1, 3, padding=1),
    ).cuda()


def train(model, opt, cfg, steps):
    losses = []
    for _ in range(steps):
        x = torch.rand(cfg["batch_size"], 1, *cfg["image_size"], device="cuda")
        noise = torch.randn_like(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = nn.functional.mse_loss(model(x + noise).float(), noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/smoke_test.yaml")
    cfg = yaml.safe_load(open(parser.parse_args().config))

    assert torch.cuda.is_available(), "PyTorch cannot see the GPU"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    model = make_model(cfg["channels"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    first = train(model, opt, cfg, cfg["steps_before_save"])
    save_checkpoint(cfg["checkpoint"], step=len(first), config=cfg, model=model, opt=opt)
    start = time.perf_counter()
    straight = train(model, opt, cfg, cfg["steps_after_save"])
    seconds = (time.perf_counter() - start) / cfg["steps_after_save"]

    model2 = make_model(cfg["channels"])
    opt2 = torch.optim.AdamW(model2.parameters(), lr=cfg["lr"])
    step, _ = load_checkpoint(cfg["checkpoint"], model=model2, opt=opt2)
    resumed = train(model2, opt2, cfg, cfg["steps_after_save"])
    same_weights = all(
        torch.equal(a, b) for a, b in zip(model.state_dict().values(), model2.state_dict().values())
    )

    report = {
        "config": cfg,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "seconds_per_step": round(seconds, 4),
        "peak_vram_mib": round(torch.cuda.max_memory_reserved() / 2**20),
        "losses": first + straight,
        "resumed_from_step": step,
        "resumed_losses_identical": straight == resumed,
        "resumed_weights_identical": same_weights,
    }
    Path(cfg["report"]).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg["report"]).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert straight == resumed and same_weights, "Resuming did not reproduce the run"


if __name__ == "__main__":
    main()
