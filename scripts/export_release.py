"""Collect everything the released model needs in release/ (kept out of git)."""

import argparse
import json
import shutil
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file

from hhw.data import load_manifest
from hhw.recogniser import load_recogniser
from hhw.text import split_aksharas

PROCESSED = Path("data/processed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/evaluate.yaml")
    ev = yaml.safe_load(open(parser.parse_args().config))
    cfg = yaml.safe_load(open(ev["generator"]))
    rec = yaml.safe_load(open("configs/recogniser.yaml"))
    out = Path("release")
    out.mkdir(exist_ok=True)
    weights = torch.load(f"checkpoints/{cfg['name']}_ema/{ev['step']:06d}.pt", map_location="cpu")
    save_file({k: v.contiguous() for k, v in weights.items()}, out / "generator.safetensors")
    reader = load_recogniser("configs/recogniser.yaml").cpu()
    save_file({k: v.contiguous() for k, v in reader.state_dict().items()}, out / "recogniser.safetensors")
    stats = json.loads((PROCESSED / "latents_stats.json").read_text())
    config = {
        "generator": {k: cfg[k] for k in ("text_input", "channels", "c_text", "blocks")} | {"training_steps": ev["step"]},
        "guidance": ev["guidance"], "sample_steps": ev["sample_steps"],
        "latents": {k: stats[k] for k in ("mean", "std")},
        "recogniser": {"characters": reader.characters, "hidden": rec["hidden"], "dropout": rec["dropout"]},
        "vae": {"repo": "stabilityai/sd-vae-ft-mse", "revision": "31f26fdeee1355a5c34592e401dd41e45d25a493",
                "files": ["diffusion_pytorch_model.safetensors"]},
        "canine": {"repo": "google/canine-c", "revision": "dc0eaffdff3fa9161613311c7096eeb3e133ee19",
                   "files": ["config.json", "model.safetensors"]},
        "training_aksharas": sorted({a for r in load_manifest(PROCESSED, "train", "generator") for a in split_aksharas(r["text"])}),
    }
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    if Path("docs/model_card.md").exists():
        shutil.copy("docs/model_card.md", out / "README.md")
        shutil.copytree("docs/images", out / "images", dirs_exist_ok=True)
    for f in sorted(out.rglob("*")):
        if f.is_file():
            print(f"{f}  {f.stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
