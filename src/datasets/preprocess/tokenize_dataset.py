"""
Intended for tokenizing large datasets stored either as json files
or hf datasets.
Splits the source dataset into shards, and creates one job per shard
that a pool of workers processes.

This only makes sense for large datasets and it is expected that
one shard is large enough to contain many dataset samples.

The script generates .npy files per shard and then merges them.
Large read and write operations in numpy are done with memmap to
avoid memory issues.
"""

import concurrent
import concurrent.futures
import json
import os
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from datasets import load_dataset, load_from_disk
from src.datasets.preprocess import encodings
from src.tokenizers.BPE import BytePairEncoding
from src.utils import paths


@dataclass
class Config:
    max_docs: int | None = None  # debug cap; None = whole corpus

    source: str = "json"  # json or hf
    n_shards: int = 500
    n_workers: int = 35
    encoder: str = "classla_hr"  # classla fineweb_en fineweb_hr macocu
    rm_lang_tag: bool = False  # remove language tags at the beginning of each document
    tokenizer_path: Path = paths.EXPERIMENTS_DIR / "gpt2-test-large/BPE_vocab_48007_hr_en"
    dataset_path: Path = paths.DATA_DIR / "raw/classla-web-hr-v2/CLASSLA-web.hr.2.0.jsonl"
    save_path: Path = paths.DATA_DIR / "processed/classla_hr_v2_48007_tok"


def load_config(argv: list[str] | None = None) -> Config:
    OmegaConf.register_new_resolver("paths", lambda name: str(getattr(paths, name)))
    cli = OmegaConf.from_cli(argv)  # defaults from dataclass
    cfg_path = cli.pop("config", None)
    cfg = OmegaConf.structured(Config)
    if cfg_path:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(cfg_path))
    cfg = OmegaConf.merge(cfg, cli)  # external file overrides
    return OmegaConf.to_object(cfg)


ENCODERS_REGISTRY = {
    ### v2
    "encode_simple": encodings.encode_simple,
    "encode_hr_en": encodings.encode_hr_en,
    "encode_bs_en": encodings.encode_bs_en,
    ### v1
    "classla_hr": encodings.encode_classla_hr,
    "classla_bs": encodings.encode_classla_bs,
    "macocu_hr_en": encodings.encode_macocu_hr_en,
    "macocu_bs_en": encodings.encode_macocu_bs_en,
    "fineweb_en": encodings.encode_fineweb_en,
    "fineweb_hr": encodings.encode_fineweb_hr,
    "fineweb_bs": encodings.encode_fineweb_bs,


}


def json_worker(shard, cfg, encode_fn, tokenizer, output_path, dtype=np.uint32):

    start_byte, end_byte = shard

    tokens = []
    with open(cfg.dataset_path, mode="rb") as file:
        curr_byte = file.seek(start_byte)

        while curr_byte < end_byte:
            line = json.loads(file.readline())
            line_tokens = encode_fn(line, tokenizer)
            if line_tokens is not None:
                tokens.extend(line_tokens)
            curr_byte = file.tell()

    np.save(output_path, np.array(tokens, dtype=dtype))


def json_shards(cfg):
    n_bytes = os.path.getsize(cfg.dataset_path)

    if cfg.max_docs is not None:
        with open(cfg.dataset_path, mode="rb") as file:
            for _ in range(cfg.max_docs):
                if not file.readline():
                    break
            n_bytes = file.tell()

    shard_len = n_bytes // cfg.n_shards
    offsets = [0]

    with open(cfg.dataset_path, mode="rb") as file:
        for i in range(1, cfg.n_shards):
            file.seek(shard_len * i)
            file.readline()
            offsets.append(file.tell())

    offsets.append(n_bytes)
    return list(zip(offsets[:-1], offsets[1:], strict=True))


def hf_worker(shard, cfg, encode_fn, tokenizer, output_path, dtype=np.uint32):
    ds = load_dataset(str(cfg.dataset_path), split="train")
    ds = ds.shard(num_shards=cfg.n_shards, index=shard, contiguous=True)
    tokens = []
    docs = 0
    for line in ds:
        line_tokenized = encode_fn(line, tokenizer)
        if line_tokenized is not None:
            tokens.extend(line_tokenized)
        docs += 1

        if cfg.max_docs is not None and docs >= cfg.max_docs:
            break
    np.save(output_path, np.array(tokens, dtype=dtype))


def hf_shards(cfg):
    return list(range(cfg.n_shards))


SOURCES_REGISTRY = {"json": (json_worker, json_shards), "hf": (hf_worker, hf_shards)}


def main():

    cfg = load_config()
    print(cfg)
    print("\n[INFO] Loaded configuration:")
    print(OmegaConf.to_yaml(cfg))

    tokenizer = BytePairEncoding.from_file(cfg.tokenizer_path)

    if tokenizer.vocab_size <= 65535:
        np_dtype = np.uint16
    else:
        np_dtype = np.uint32

    cfg.save_path.mkdir(parents=True, exist_ok=True)
    worker, make_shards = SOURCES_REGISTRY[cfg.source]

    # If the worker is hf_worker, load the dataset now
    # to avoid having each worker having to prepare it independently
    if worker is hf_worker:
        load_dataset(str(cfg.dataset_path), split="train")
    encoder = ENCODERS_REGISTRY[cfg.encoder]

    shards = make_shards(cfg)
    shard_paths = [cfg.save_path / f"{i}.npy" for i in range(len(shards))]

    with concurrent.futures.ProcessPoolExecutor(max_workers=cfg.n_workers) as executor:
        futures = []
        for i, shard in enumerate(shards):
            futures.append(
                executor.submit(
                    worker,
                    shard,
                    cfg,
                    encoder,
                    tokenizer,
                    cfg.save_path / f"{i}.npy",
                    np_dtype,
                )
            )
        print("All tasks submitted", flush=True)
        from tqdm import tqdm

        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Processing shards"):
            try:
                future.result()
                # print("A shard completed", flush=True)
            except Exception:
                traceback.print_exc()
                executor.shutdown(cancel_futures=True)

                raise

    print("[INFO] Gathering shard lengths...", flush=True)
    lens = []
    for i in range(len(shards)):
        path = cfg.save_path / f"{i}.npy"
        lens.append(np.load(path, mmap_mode="r").shape[0])
    print(f"[INFO] Collected lengths for {len(shards)} shards.", flush=True)

    print("[INFO] Creating final array and merging shards...", flush=True)
    data = np.lib.format.open_memmap(
        cfg.save_path / "tokenized.npy",
        mode="w+",
        dtype=np_dtype,
        shape=(sum(lens),),
    )
    off = 0
    for i in range(len(shards)):
        shard = np.load(
            file=cfg.save_path / f"{i}.npy",
            mmap_mode="r",
        )
        data[off : off + shard.shape[0]] = shard
        off += len(shard)
    print("[INFO] All shards merged.", flush=True)

    data.flush()
    print("[INFO] Removing shard files...", flush=True)
    for i in range(len(shards)):
        (cfg.save_path / f"{i}.npy").unlink()
    print("[INFO] Merging and cleanup complete.", flush=True)


if __name__ == "__main__":
    main()
