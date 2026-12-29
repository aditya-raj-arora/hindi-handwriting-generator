"""Which images and labels to use, after the decisions made at the Phase 1 gate."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from torch.utils.data import Dataset

from hhw.text import label_problems, reorder_signs

# Signs typed in the wrong order, but reordering does not give the intended word (करोड़).
KEEP_MALFORMED = {"करो़ड"}


def clean_label(text: str) -> tuple[str, bool]:
    """(label to use, still malformed). Only the order of typed signs is corrected."""
    fixed = reorder_signs(text)
    if text in KEEP_MALFORMED or label_problems(fixed):
        return text, True
    return fixed, False


def load_manifest(processed_dir, split: str, purpose: str) -> list[dict]:
    """Rows of one split, for purpose 'recogniser' or 'generator'.

    Blank images are never used. Malformed labels are left out of training but stay
    marked in val and test. Images with printed lines are left out of generator training.
    """
    if purpose not in ("recogniser", "generator"):
        raise ValueError(purpose)
    rows = pq.read_table(Path(processed_dir) / "manifest.parquet").to_pylist()
    return [
        r for r in rows
        if r["split"] == split and not r["blank"]
        and not (split == "train" and r["malformed"])
        and not (split == "train" and purpose == "generator" and r["ruled_line"])
    ]


class WordImages(Dataset):
    """Items: 1x64x256 trimmed float image in [-1, 1], label, writer (1 to 12)."""

    def __init__(self, processed_dir, split, purpose):
        self.rows = load_manifest(processed_dir, split, purpose)
        self.images = np.load(Path(processed_dir) / "images_trimmed.npy", mmap_mode="r")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        image = self.images[row["index"]][None].astype(np.float32) / 127.5 - 1
        return image, row["text"], row["writer"]
