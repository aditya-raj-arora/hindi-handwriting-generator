"""Encode the generator's training images with the VAE, and measure the VAE's ceiling.

Writes latents.npy (float16, n x 4 x 8 x 32), latents_index.npy (image index of each
row) and latents_stats.json: per-channel mean and std, and how well the recogniser
reads real val images before and after the VAE. No generator can be expected to beat
the second number.
"""

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from hhw.data import load_manifest
from hhw.metrics import error_rates
from hhw.recogniser import load_recogniser, read_words
from hhw.vae import VAE


def main():
    cfg = yaml.safe_load(open("configs/data.yaml"))
    processed = Path(cfg["processed_dir"])
    images = np.load(processed / "images_trimmed.npy", mmap_mode="r")
    vae = VAE.from_file(cfg["vae"]).cuda().to(memory_format=torch.channels_last)

    def encode(index):
        x = torch.from_numpy(images[index]).cuda()[:, None].float() / 127.5 - 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return vae.encode(x).float()

    with torch.no_grad():
        val = [r for r in load_manifest(processed, "val", "recogniser") if not r["malformed"]]
        val = [val[i] for i in np.random.default_rng(cfg["seed"]).choice(len(val), 3000, replace=False)]
        index, truth = np.array([r["index"] for r in val]), [r["text"] for r in val]
        judge = load_recogniser("configs/recogniser.yaml")
        after = torch.cat([vae.to_uint8(encode(i)) for i in np.array_split(index, len(index) // 128)])
        ceiling = {"real": error_rates(truth, read_words(judge, torch.from_numpy(images[index]).cuda())),
                   "real after VAE": error_rates(truth, read_words(judge, after))}
        print(json.dumps(ceiling), flush=True)

        index = np.array([r["index"] for r in load_manifest(processed, "train", "generator")])
        parts = []
        for n, i in enumerate(np.array_split(index, len(index) // 128)):
            parts.append(encode(i).half().cpu())
            if n % 100 == 0:
                print(n * 128, "of", len(index), flush=True)
    z = torch.cat(parts)
    stats = {"mean": z.float().mean((0, 2, 3)).tolist(), "std": z.float().std((0, 2, 3)).tolist(), "ceiling": ceiling}
    np.save(processed / "latents.npy", z.numpy())
    np.save(processed / "latents_index.npy", index)
    (processed / "latents_stats.json").write_text(json.dumps(stats, indent=1))
    print("saved", tuple(z.shape), stats["mean"], stats["std"])


if __name__ == "__main__":
    main()
