"""Get the true writer of every image from IIIT's official archives.

The archives store images as images/<writer>/<form>/<box>.jpg. Our mirror dropped
those paths but kept the order of the ground-truth files. This reads only the
archive indexes and text files over the network, not the images, and checks that
each of our images has the size and CRC-32 that the official archive lists.

Writes data/raw/iiit_official/*_gt.txt and processed_dir/writers.parquet.
"""

import argparse
import io
import urllib.request
import zipfile
import zlib
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from hhw.text import normalise
from prepare_data import list_groups

BASE = ("https://ilocr.iiit.ac.in/public/handwritten/phase-0/v0.5/hindi/"
        "IIIT-INDIC-HW-WORDS-Devanagari/")
NAMES = {"train": "train", "validation": "val", "test": "test"}


class RemoteFile(io.RawIOBase):
    """A file on a web server that can be read in pieces, as zipfile needs."""

    def __init__(self, url):
        with self._get(url, "0-0") as r:
            self.url, self.size = r.geturl(), int(r.headers["Content-Range"].split("/")[1])
        self.position = 0

    @staticmethod
    def _get(url, byte_range):
        request = urllib.request.Request(url, headers={"Range": f"bytes={byte_range}"})
        return urllib.request.urlopen(request, timeout=60)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def readinto(self, buffer):
        if self.position >= self.size:
            return 0
        end = min(self.size, self.position + len(buffer)) - 1
        with self._get(self.url, f"{self.position}-{end}") as r:
            data = r.read()
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    cfg = yaml.safe_load(open(parser.parse_args().config))
    folder = Path("data/raw/iiit_official")
    folder.mkdir(parents=True, exist_ok=True)

    official = {}
    for split, name in NAMES.items():
        archive = zipfile.ZipFile(io.BufferedReader(RemoteFile(f"{BASE}{name}.zip"), 1 << 20))
        infos = {i.filename: (i.file_size, i.CRC) for i in archive.infolist()}
        text = archive.read(f"{name}/{name}_gt.txt").decode("utf-8")
        (folder / f"{name}_gt.txt").write_text(text, encoding="utf-8")
        lines = [line.split("\t") for line in text.splitlines()]
        official[split] = [(path, label, infos.get(f"{name}/{path}")) for path, label in lines]
        print(name, len(lines), "lines", flush=True)

    rows, problems = [], Counter()
    groups, _ = list_groups(cfg["raw_dir"])
    for path, group, split, start in groups:
        for i, row in enumerate(pq.ParquetFile(path).read_row_group(group).to_pylist()):
            number, data = int(Path(row["image"]["path"]).stem), row["image"]["bytes"]
            name, label, listed = official[split][number - 1]
            problems["image differs"] += listed != (len(data), zlib.crc32(data))
            problems["label differs"] += normalise(label) != normalise(row["text"])
            _, writer, form, box = name.split("/")
            rows.append({"index": start + i, "writer": int(writer), "form": int(form), "box": int(Path(box).stem)})
    print("checked", len(rows), dict(problems))
    assert not any(problems.values()), "The mirror and the official files do not match"
    pq.write_table(pa.Table.from_pylist(rows), Path(cfg["processed_dir"]) / "writers.parquet")
    print("images per writer", dict(sorted(Counter(r["writer"] for r in rows).items())))


if __name__ == "__main__":
    main()
