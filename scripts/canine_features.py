"""Save frozen google/canine-c features for every distinct label (needs transformers).

Writes canine.npz: words, and features (words x characters x 768, zero = padding).
Only labels are read here, so including val and test words leaks nothing.
"""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import yaml
from transformers import CanineModel

CLS, SEP = 0xE000, 0xE001


def main():
    cfg = yaml.safe_load(open("configs/data.yaml"))
    processed = Path(cfg["processed_dir"])
    words = sorted(set(pq.read_table(processed / "manifest.parquet", columns=["text"]).column("text").to_pylist()))
    net = CanineModel.from_pretrained("checkpoints/pretrained/canine_c").cuda().eval()
    longest = max(map(len, words))
    out = np.zeros((len(words), longest, 768), dtype=np.float16)
    for s in range(0, len(words), 256):
        batch = words[s : s + 256]
        ids = torch.zeros(len(batch), 64, dtype=torch.long)
        for i, w in enumerate(batch):
            ids[i, : len(w) + 2] = torch.tensor([CLS, *map(ord, w), SEP])
        ids = ids.cuda()
        with torch.no_grad():
            h = net(input_ids=ids, attention_mask=(ids > 0).long()).last_hidden_state
        for i, w in enumerate(batch):
            out[s + i, : len(w)] = h[i, 1 : len(w) + 1].float().cpu().numpy()
    assert np.isfinite(out).all()
    np.savez(processed / "canine.npz", words=np.array(words), features=out)
    print(out.shape, "std", out[out != 0].astype(np.float32).std())


if __name__ == "__main__":
    main()
