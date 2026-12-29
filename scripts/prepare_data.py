"""Decode every raw image once: save fixed-size images, measurements and labels.

Writes, in processed_dir:
  images.npy     uint8 array, one 64x256 image per row
  index.parquet  one row per image, in the same order
"""

import argparse
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from hhw.images import decode, fit_image, measure
from hhw.text import normalise, split_aksharas

SPLITS = ("train", "validation", "test")


def list_groups(raw_dir):
    """Every row group as (file, group number, official split, first row in our order)."""
    groups, start = [], 0
    for split in SPLITS:
        for path in sorted(Path(raw_dir).glob(f"{split}-*.parquet")):
            meta = pq.ParquetFile(path).metadata
            for g in range(meta.num_row_groups):
                groups.append((str(path), g, split, start))
                start += meta.row_group(g).num_rows
    return groups, start


def process(job):
    (path, group, split, start), images_path, size, threshold = job
    images = np.load(images_path, mmap_mode="r+")
    records = []
    for i, row in enumerate(pq.ParquetFile(path).read_row_group(group).to_pylist()):
        data = row["image"]["bytes"]
        rgb = decode(data)
        images[start + i], scale = fit_image(rgb.convert("L"), size)
        text = normalise(row["text"])
        records.append({
            "index": start + i,
            "official_split": split,
            "file_id": int(Path(row["image"]["path"]).stem),
            "text": text,
            "raw_text_changed": text != row["text"],
            "n_aksharas": len(split_aksharas(text)),
            "scale": scale,
            "sha1": hashlib.sha1(data).hexdigest(),
            **measure(rgb, threshold),
        })
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    cfg = yaml.safe_load(open(parser.parse_args().config))
    out = Path(cfg["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    size = tuple(cfg["image_size"])

    groups, total = list_groups(cfg["raw_dir"])
    tmp = out / "images.tmp.npy"
    np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(total, *size)).flush()
    jobs = [(g, tmp, size, cfg["ink_threshold"]) for g in groups]
    start = time.perf_counter()
    records = []
    with ProcessPoolExecutor(cfg["workers"]) as pool:
        for n, part in enumerate(pool.map(process, jobs), 1):
            records += part
            if n % 100 == 0:
                print(f"{len(records)}/{total} images, {time.perf_counter() - start:.0f}s", flush=True)
    assert [r["index"] for r in records] == list(range(total))
    keys = list(dict.fromkeys(k for r in records for k in r))
    table = pa.table({k: [r.get(k) for r in records] for k in keys})
    pq.write_table(table, out / "index.parquet")
    tmp.rename(out / "images.npy")
    print(f"Saved {total} images to {out}")


if __name__ == "__main__":
    main()
