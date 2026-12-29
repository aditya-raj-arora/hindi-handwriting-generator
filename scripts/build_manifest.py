"""Combine labels, splits, flags and writers into processed_dir/manifest.parquet.

Needs prepare_data.py, data_report.py and get_writer_ids.py to have run.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from hhw.data import clean_label, load_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    cfg = yaml.safe_load(open(parser.parse_args().config))
    processed = Path(cfg["processed_dir"])
    index = pq.read_table(processed / "index.parquet", columns=["index", "text"]).to_pylist()
    splits = pq.read_table(processed / "splits.parquet").to_pylist()
    with open(Path(cfg["report_dir"]) / "flags.csv", encoding="utf-8") as f:
        flags = {int(r["index"]): r["reasons"].split() for r in csv.DictReader(f)}
    writers = {r["index"]: r["writer"] for r in pq.read_table(processed / "writers.parquet").to_pylist()}

    rows = []
    for r, s in zip(index, splits, strict=True):
        i = r["index"]
        assert i == s["index"]
        text, malformed = clean_label(r["text"])
        reasons = flags.get(i, [])
        rows.append({"index": i, "text": text, "relabelled": text != r["text"], "malformed": malformed,
                     "blank": "blank" in reasons, "ruled_line": "ruled_line" in reasons,
                     "flags": " ".join(reasons), "writer": writers[i],
                     "split": s["split"], "official_split": s["official_split"]})
    pq.write_table(pa.Table.from_pylist(rows), processed / "manifest.parquet")
    for key in ("relabelled", "malformed", "blank", "ruled_line"):
        print(key, sum(r[key] for r in rows), dict(Counter(r["split"] for r in rows if r[key])))
    for purpose in ("recogniser", "generator"):
        print(purpose, {s: len(load_manifest(processed, s, purpose)) for s in ("train", "val", "test")})


if __name__ == "__main__":
    main()
