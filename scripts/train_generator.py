"""Train the generator on latents. Resumes from checkpoints/<name>.pt.

With overfit_words > 0 it trains on all images of that many random training words and
is judged on those same words (Phase 4). With 0 it trains on everything and is also
judged on val words. The test split is not read here.
"""

import argparse
import copy
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from hhw.checkpoint import load_checkpoint, save_checkpoint
from hhw.data import load_manifest
from hhw.generator import Generator, flow_loss, sample
from hhw.metrics import error_rates
from hhw.recogniser import load_recogniser, read_words
from hhw.text_encoder import INPUTS
from hhw.vae import VAE

PROCESSED = Path("data/processed")


class Judge:
    """Draws words, reads them with the recogniser, and saves a grid beside real images."""

    def __init__(self, cfg, stats, sets):
        self.cfg, self.sets, self.out = cfg, sets, Path("outputs") / cfg["name"]
        self.mean, self.std = stats
        self.vae = VAE.from_file("checkpoints/pretrained/sd_vae_ft_mse/model.safetensors").cuda()
        self.reader = load_recogniser("configs/recogniser.yaml")
        self.real = np.load(PROCESSED / "images_trimmed.npy", mmap_mode="r")
        self.prepared = {k: INPUTS[cfg["text_input"]].prepare([r["text"] for r in rows]).cuda()
                         for k, rows in sets.items()}

    def draw(self, net, prepared, writer, seed=1, **options):
        options = {"steps": self.cfg["sample_steps"], "guidance": self.cfg["guidance"]} | options
        gen = torch.Generator("cuda").manual_seed(seed)
        parts = [sample(net, p, w, generator=gen, **options)
                 for p, w in zip(prepared.split(256), writer.split(256))]
        return self.vae.to_uint8(torch.cat(parts) * self.std + self.mean)

    def __call__(self, net, step, **options):
        result = {}
        for name, rows in self.sets.items():
            writer = torch.tensor([r["writer"] for r in rows]).cuda()
            images = self.draw(net, self.prepared[name], writer, **options)
            result[name] = error_rates([r["text"] for r in rows], read_words(self.reader, images))
            fake, real = images[:32].cpu().numpy(), self.real[sorted(r["index"] for r in rows[:32])]
            order = np.argsort(np.argsort([r["index"] for r in rows[:32]]))
            pairs = np.concatenate([real[order], fake], 2)  # real on the left, generated on the right
            Image.fromarray(np.vstack([np.hstack(pairs[i : i + 2]) for i in range(0, 32, 2)])).save(
                self.out / f"{name}_{step:06d}.png")
        return result


def pick_eval(rows, n, seed, per_word=1):
    """n rows for judging, at most per_word of each word."""
    order, seen, chosen = np.random.default_rng(seed).permutation(len(rows)), Counter(), []
    for i in order:
        if seen[rows[i]["text"]] < per_word and len(chosen) < n:
            seen[rows[i]["text"]] += 1
            chosen.append(rows[i])
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--benchmark", action="store_true", help="time 60 steps, save nothing")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = True

    rows = load_manifest(PROCESSED, "train", "generator")
    latents = np.load(PROCESSED / "latents.npy", mmap_mode="r")
    assert np.array_equal(np.load(PROCESSED / "latents_index.npy"), [r["index"] for r in rows])
    keep = np.arange(len(rows))
    if cfg["overfit_words"]:
        words = sorted({r["text"] for r in rows})
        chosen = set(np.random.default_rng(cfg["seed"]).choice(words, cfg["overfit_words"], replace=False).tolist())
        keep = np.array([i for i, r in enumerate(rows) if r["text"] in chosen])
        rows = [rows[i] for i in keep]
    stats = json.loads((PROCESSED / "latents_stats.json").read_text())
    mean, std = (torch.tensor(stats[k]).cuda()[:, None, None] for k in ("mean", "std"))
    x = (torch.from_numpy(latents[keep]).cuda().float() - mean) / std
    words = sorted({r["text"] for r in rows})
    number = {w: i for i, w in enumerate(words)}
    prepared = INPUTS[cfg["text_input"]].prepare(words).cuda()
    word = torch.tensor([number[r["text"]] for r in rows]).cuda()
    writer = torch.tensor([r["writer"] for r in rows]).cuda()

    net = Generator(cfg["text_input"], tuple(cfg["channels"]), cfg["c_text"], blocks=cfg["blocks"],
                    dropout=cfg["dropout"]).cuda()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        1, (s + 1) / cfg["warmup"], max(0.05, 2 * (1 - s / cfg["steps"]))))  # flat, then falls over the last half
    print(f"{len(rows)} images, {len(words)} words, {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M weights", flush=True)

    out, path, first, history = Path("outputs") / cfg["name"], Path("checkpoints") / f"{cfg['name']}.pt", 0, []
    if not args.benchmark:
        out.mkdir(parents=True, exist_ok=True)
        sets = {"train_words": pick_eval(rows, cfg["eval_images"], cfg["seed"],
                                         cfg.get("eval_per_word", 1))}
        if not cfg["overfit_words"]:
            sets["unseen_words"] = pick_eval([r for r in load_manifest(PROCESSED, "val", "generator") if not r["malformed"]],
                                             cfg["eval_images"], cfg["seed"])
        judge = Judge(cfg, (mean, std), sets)
        if path.exists():
            first, saved = load_checkpoint(path, net=net, ema=ema, opt=opt, sched=sched)
            assert saved == cfg, "The checkpoint was made with a different config"
            history = [e for e in map(json.loads, open(out / "history.jsonl")) if e["step"] <= first]
            print("Resuming after step", first, flush=True)

    start, total, counted = time.perf_counter(), 0.0, 0
    for step in range(first + 1, cfg["steps"] + 1):
        i = torch.randint(len(x), (cfg["batch_size"],), device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = flow_loss(net, x[i], prepared[word[i]], writer[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"])
        opt.step()
        sched.step()
        decay = min(cfg["ema"], step / (step + 10))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - decay)
        total, counted = total + loss.detach(), counted + 1
        if args.benchmark and step in (10, 60):
            torch.cuda.synchronize()
            if step == 60:
                each = (time.perf_counter() - start) / 50
                print(f"{1000 * each:.0f} ms per step, {each * cfg['steps'] / 60:.1f} min for {cfg['steps']} steps, "
                      f"peak VRAM {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB")
                return
            start = time.perf_counter()
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            entry = {"step": step, "loss": round(total.item() / counted, 4),
                     "seconds": round(time.perf_counter() - start), **judge(ema, step)}
            total, counted = 0.0, 0
            history.append(entry)
            print(json.dumps(entry), flush=True)
            (out / "history.jsonl").write_text("\n".join(map(json.dumps, history)) + "\n")
            if cfg.get("keep_ema"):  # so the best step can be chosen on val words later
                kept = path.with_name(f"{cfg['name']}_ema")
                kept.mkdir(exist_ok=True)
                torch.save(ema.state_dict(), kept / f"{step:06d}.pt")
        if step % cfg.get("save_every", cfg["eval_every"]) == 0 or step == cfg["steps"]:
            save_checkpoint(path, step=step, config=cfg, net=net, ema=ema, opt=opt, sched=sched)


if __name__ == "__main__":
    main()
