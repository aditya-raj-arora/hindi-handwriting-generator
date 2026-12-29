"""Phase 3: train the recogniser on real images only. Resumes from its checkpoint.

Val words never occur in training. The test split is not read here.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from hhw.checkpoint import load_checkpoint, save_checkpoint
from hhw.data import load_manifest
from hhw.metrics import error_rates
from hhw.recogniser import Recogniser, augment, to_ink


def split_holdout(rows, n, seed):
    """Keep n training images aside, at most one per word, so each word stays seen."""
    rng = random.Random(seed)
    by_word = {}
    for r in rows:
        by_word.setdefault(r["text"], []).append(r)
    words = rng.sample(sorted(w for w, m in by_word.items() if len(m) >= 5), n)
    held = {rng.choice(by_word[w])["index"] for w in words}
    return [r for r in rows if r["index"] not in held], [r for r in rows if r["index"] in held]


def to_gpu(processed_dir, rows):
    data = np.load(Path(processed_dir) / "images_trimmed.npy", mmap_mode="r")
    index = np.array([r["index"] for r in rows])
    out = torch.empty((len(rows), *data.shape[1:]), dtype=torch.uint8, device="cuda")
    for s in range(0, len(rows), 8192):
        out[s : s + 8192] = torch.from_numpy(data[index[s : s + 8192]]).cuda()
    return out


@torch.no_grad()
def read_words(net, images, batch_size=512):
    net.eval()
    words = []
    for batch in images.split(batch_size):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            log_probs = net(to_ink(batch))
        words += net.decode(log_probs)
    return words


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/recogniser.yaml")
    parser.add_argument("--benchmark", action="store_true", help="time 150 steps, save nothing")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = True

    train, seen = split_holdout(load_manifest(cfg["processed_dir"], "train", "recogniser"),
                                cfg["seen_holdout"], cfg["seed"])
    val = [r for r in load_manifest(cfg["processed_dir"], "val", "recogniser") if not r["malformed"]]
    assert not {r["text"] for r in train} & {r["text"] for r in val}
    x_train = to_gpu(cfg["processed_dir"], train)
    evals = {"unseen_words": (to_gpu(cfg["processed_dir"], val), [r["text"] for r in val]),
             "seen_words": (to_gpu(cfg["processed_dir"], seen), [r["text"] for r in seen])}

    characters = "".join(sorted({c for r in train for c in r["text"]}))
    net = Recogniser(characters, cfg["hidden"], cfg["dropout"]).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps_per_epoch = len(train) // cfg["batch_size"]
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, cfg["lr"], total_steps=cfg["epochs"] * steps_per_epoch, pct_start=0.1)
    texts = [r["text"] for r in train]
    print(f"{len(train)} training images, {len(val)} unseen-word, {len(seen)} seen-word, "
          f"{len(characters)} characters, {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M weights", flush=True)

    history, first = [], 0
    if not args.benchmark and Path(cfg["checkpoint"]).exists():
        first, saved = load_checkpoint(cfg["checkpoint"], net=net, opt=opt, sched=sched)
        assert saved == cfg, "The checkpoint was made with a different config"
        history = [json.loads(line) for line in open(Path(cfg["out_dir"]) / "history.jsonl")][:first]
        print(f"Resuming after epoch {first}")
    if not args.benchmark:
        Path(cfg["out_dir"]).mkdir(parents=True, exist_ok=True)

    start, warmup = time.perf_counter(), 20
    for epoch in range(first + 1, cfg["epochs"] + 1):
        net.train()
        # The order depends only on seed and epoch, so resuming gives the same batches
        order = np.random.default_rng([cfg["seed"], epoch]).permutation(len(train))
        total = 0.0
        for step in range(steps_per_epoch):
            idx = order[step * cfg["batch_size"] : (step + 1) * cfg["batch_size"]]
            targets, lengths = net.encode([texts[i] for i in idx])
            ink = augment(to_ink(x_train[torch.from_numpy(idx).cuda()]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                log_probs = net(ink)
            steps = torch.full((len(idx),), log_probs.shape[0])
            loss = F.ctc_loss(log_probs, targets.cuda(), steps, lengths, zero_infinity=True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"])
            opt.step()
            sched.step()
            total += loss.detach()
            if args.benchmark and step == warmup - 1:
                torch.cuda.synchronize()
                start = time.perf_counter()
            if args.benchmark and step == 149:
                torch.cuda.synchronize()
                per_step = (time.perf_counter() - start) / (150 - warmup)
                print(f"{1000 * per_step:.0f} ms per step, {per_step * steps_per_epoch:.0f} s per epoch, "
                      f"{per_step * steps_per_epoch * cfg['epochs'] / 60:.1f} min in total, "
                      f"peak VRAM {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB, loss {total.item() / 150:.2f}")
                return
        entry = {"epoch": epoch, "loss": round(total.item() / steps_per_epoch, 4),
                 "seconds": round(time.perf_counter() - start)}
        if epoch % cfg["eval_every"] == 0 or epoch == cfg["epochs"]:
            entry |= {name: error_rates(truth, read_words(net, x)) for name, (x, truth) in evals.items()}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        (Path(cfg["out_dir"]) / "history.jsonl").write_text("\n".join(map(json.dumps, history)) + "\n")
        save_checkpoint(cfg["checkpoint"], step=epoch, config=cfg, net=net, opt=opt, sched=sched)

    # The last model is used as it is: no picking the best epoch on val
    predictions = {}
    for (name, (x, truth)), rows in zip(evals.items(), (val, seen)):
        read = read_words(net, x)
        predictions[name] = [{"index": r["index"], "truth": t, "read": p, "writer": r["writer"],
                              "official_split": r["official_split"], "flags": r["flags"]}
                             for r, t, p in zip(rows, truth, read)]
    result = {"config": cfg, "characters": characters, "train_images": len(train),
              **{name: error_rates([p["truth"] for p in ps], [p["read"] for p in ps])
                 for name, ps in predictions.items()}}
    out = Path(cfg["out_dir"])
    (out / "result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "predictions.json").write_text(json.dumps(predictions, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in evals}))


if __name__ == "__main__":
    main()
