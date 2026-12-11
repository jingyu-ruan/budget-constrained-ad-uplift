"""Retrieve and proportionally sample the four public Criteo v2.1 shards."""

import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .predict import FEATURES

DATASET = "criteo/criteo-uplift"
DATASET_REVISION = "2424920019e49d52d72c13ac1143ec5d53af276b"
SHARD_BASE = "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/refs%2Fconvert%2Fparquet/default/train"
CHECKSUMS = (
    "5fd12ccdfc1aa084b4c22b2a7b13655a56812cf2018d04c27a3cadb8a4f28fee",
    "59364d8791d04e4ff1408a2720b75555cf184be7e1b779cb7eb82db50ad58771",
    "ad6295daa66c680d82cefd422cd95e78cd186215cd8e8ea09f9c07110efc90da",
    "7c8c947589319b770338a640699ff1c5fce1bbcb5d049b7baec1311099b1b6af",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_sample(samples, directory, seed):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, checksum in enumerate(CHECKSUMS):
        path = directory / f"criteo-{i:04d}.parquet"
        if not path.is_file():
            partial = path.with_suffix(".part")
            urlretrieve(f"{SHARD_BASE}/{i:04d}.parquet", partial)
            if digest(partial) != checksum:
                raise ValueError(f"Download checksum differs for shard {i}.")
            partial.replace(path)
        if digest(path) != checksum:
            raise ValueError(f"Checksum differs for local file {path}.")
        paths.append(path)
    sizes = np.array([pq.ParquetFile(path).metadata.num_rows for path in paths])
    if not 1000 <= samples <= sizes.sum():
        raise ValueError(f"Sample size must be between 1,000 and {sizes.sum():,}.")
    desired = samples * sizes / sizes.sum()
    counts = np.floor(desired).astype(int)
    counts[np.argsort(-(desired - counts), kind="stable")[:samples - counts.sum()]] += 1

    rng = np.random.default_rng(seed)
    parts = []
    for path, size, count in zip(paths, sizes, counts):
        positions = np.sort(rng.choice(size, size=count, replace=False))
        shard = pq.read_table(path, columns=FEATURES + ["treatment", "visit"])
        parts.append(shard.take(positions).to_pandas())
    return pd.concat(parts, ignore_index=True), sizes.tolist(), counts.tolist()
