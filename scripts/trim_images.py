"""Build images_trimmed.npy: blank margins removed, then fitted to 64x256.

This is the version chosen at the Phase 2 gate for training. images.npy keeps the
untrimmed version, which data_report.py and writer_check.py need.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

from hhw.images import decode, fit_image
from hhw.marks import trim_box
from prepare_data import list_groups


def process(job):
    (path, group, _, start), out_path, size, margin = job
    images = np.load(out_path, mmap_mode="r+")
    shrunk = 0
    rows = pq.ParquetFile(path).read_row_group(group, columns=["image"]).column("image").to_pylist()
    for i, row in enumerate(rows):
        gray = decode(row["bytes"]).convert("L")
        t, b, l, r = trim_box(np.asarray(gray), margin)
        images[start + i], _ = fit_image(gray.crop((l, t, r, b)), size)
        shrunk += (r - l) * size[0] > (b - t) * size[1]
    return shrunk


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    cfg = yaml.safe_load(open(parser.parse_args().config))
    out, size = Path(cfg["processed_dir"]), tuple(cfg["image_size"])
    groups, total = list_groups(cfg["raw_dir"])
    tmp = out / "images_trimmed.tmp.npy"
    np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(total, *size)).flush()
    start = time.perf_counter()
    with ProcessPoolExecutor(cfg["workers"]) as pool:
        shrunk = sum(pool.map(process, [(g, tmp, size, cfg["trim_margin"]) for g in groups]))
    tmp.rename(out / "images_trimmed.npy")
    print(f"{total} images in {time.perf_counter() - start:.0f}s; {shrunk} limited by width")


if __name__ == "__main__":
    main()
