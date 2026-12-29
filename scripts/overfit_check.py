"""Why are some overfit words misread? Tries sampling settings on a finished overfit run.

Uses the same training words as the run's own judging. No val or test words are read.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml

from hhw.checkpoint import load_checkpoint
from hhw.data import load_manifest
from hhw.generator import Generator
from hhw.metrics import edit_distance, error_rates
from hhw.recogniser import read_words
from train_generator import PROCESSED, Judge, pick_eval

TRIALS = [dict(guidance=g, steps=30) for g in (1.0, 1.5, 2.0, 3.0, 4.0)] + [
    dict(guidance=2.0, steps=80), dict(guidance=2.0, steps=30, seed=2), dict(guidance=2.0, steps=30, raw=True)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    cfg = yaml.safe_load(open(parser.parse_args().config))
    rows = load_manifest(PROCESSED, "train", "generator")
    words = sorted({r["text"] for r in rows})
    chosen = set(np.random.default_rng(cfg["seed"]).choice(words, cfg["overfit_words"], replace=False).tolist())
    rows = pick_eval([r for r in rows if r["text"] in chosen], cfg["eval_images"], cfg["seed"],
                     cfg.get("eval_per_word", 1))
    texts, writer = [r["text"] for r in rows], torch.tensor([r["writer"] for r in rows]).cuda()

    saved = json.loads((PROCESSED / "latents_stats.json").read_text())
    stats = [torch.tensor(saved[k]).cuda()[:, None, None] for k in ("mean", "std")]
    judge = Judge(cfg, stats, {"train_words": rows})
    nets = {}
    state = torch.load(Path("checkpoints") / f"{cfg['name']}.pt", map_location="cpu", weights_only=False)
    for name in ("net", "ema"):
        nets[name] = Generator(cfg["text_input"], tuple(cfg["channels"]), cfg["c_text"], blocks=cfg["blocks"]).cuda().eval()
        nets[name].load_state_dict(state["objects"][name] if "objects" in state else state[name])

    real = torch.from_numpy(np.stack([judge.real[r["index"]] for r in rows])).cuda()
    latents = np.load(PROCESSED / "latents.npy", mmap_mode="r")
    at = {int(i): n for n, i in enumerate(np.load(PROCESSED / "latents_index.npy"))}
    z = torch.from_numpy(np.stack([latents[at[r["index"]]] for r in rows])).cuda().float()
    result = {"config": cfg, "real": error_rates(texts, read_words(judge.reader, real)),
              "real after VAE": error_rates(texts, read_words(judge.reader, judge.vae.to_uint8(z)))}
    print({k: v for k, v in result.items() if k != "config"}, flush=True)

    result["trials"], misread = [], Counter()
    for trial in TRIALS:
        options = dict(trial)
        net = nets["net" if options.pop("raw", False) else "ema"]
        read = read_words(judge.reader, judge.draw(net, judge.prepared["train_words"], writer, **options))
        errors = [edit_distance(a, b) for a, b in zip(texts, read)]
        entry = {**trial, **error_rates(texts, read), "wrong by one": sum(e == 1 for e in errors),
                 "wrong": sum(e > 0 for e in errors)}
        if trial == TRIALS[2]:
            entry["misread"] = [(r["writer"], a, b) for r, a, b in zip(rows, texts, read) if a != b]
        misread.update(i for i, e in enumerate(errors) if e)
        result["trials"].append(entry)
        print({k: v for k, v in entry.items() if k != "misread"}, flush=True)
    result["words by number of trials misread"] = dict(sorted(Counter(misread.values()).items()))
    print(result["words by number of trials misread"])
    print(result["trials"][2]["misread"][:60])
    (judge.out / "check.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
