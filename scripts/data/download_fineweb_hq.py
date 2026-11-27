"""
Download a random subset of FineWeb-HQ parquet files, keeping only the
columns we need (the embeddings column is ~75% of each file). Each raw
file is deleted once its slim copy is written.

HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 python scripts/data/download_fineweb_hq.py
"""

import os

os.environ["HF_HUB_OFFLINE"] = "0"  # must be set before importing huggingface_hub

import random
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

from src.utils import paths

REPO = "epfml/FineWeb-HQ"
N_FILES = 280  # ~265M tokens/file -> ~74B tokens, margin for the fineweb-edu overlap filter
COLUMNS = ["text", "id", "token_count", "dump"]
SAVE_DIR = paths.DATA_DIR / "raw/fineweb-hq-sample"

files = sorted(
    f.path
    for f in HfApi().list_repo_tree(REPO, repo_type="dataset", path_in_repo="data", recursive=True)
    if f.path.endswith(".parquet")
)
files = random.Random(0).sample(files, N_FILES)


def download(path):
    out = SAVE_DIR / path.removeprefix("data/").replace("/", "__")
    if out.exists():
        return
    # whole-file download is much faster than column range reads through the proxy
    raw = hf_hub_download(REPO, path, repo_type="dataset", local_dir=SAVE_DIR / "_raw")
    table = pq.read_table(raw, columns=COLUMNS)
    pq.write_table(table, out.with_suffix(".tmp"))
    out.with_suffix(".tmp").rename(out)
    os.remove(raw)


SAVE_DIR.mkdir(parents=True, exist_ok=True)
with ThreadPoolExecutor(max_workers=16) as pool:
    futures = [pool.submit(download, f) for f in files]
    for fut in tqdm(as_completed(futures), total=len(files)):
        fut.result()
