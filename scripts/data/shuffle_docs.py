import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.utils import paths


def shuffle_documents(input_path, output_path, eos=2, seed=42, block=1 << 26, group=1 << 28):
    """
    Shuffles documents of npy array. Assumes documents are separated
    by the 'eos' token.
    """
    x = np.load(input_path) #if it fits in ram, otherwise mmap 
    #x = np.load(input_path, mmap_mode="r")
    ends = np.concatenate([np.flatnonzero(x[s : s + block] == eos) + s + 1 for s in range(0, len(x), block)])

    # Include final document if it doesn't end with EOS
    ends = np.concatenate(([0], ends, [len(x)]))
    ends = np.unique(ends)

    order = np.random.default_rng(seed).permutation(len(ends) - 1)
    out = np.lib.format.open_memmap(output_path, mode="w+", dtype=x.dtype, shape=x.shape)

    pos = 0
    buf, buf_len = [], 0
    for i in order:
        doc = x[ends[i] : ends[i + 1]]
        buf.append(doc)
        buf_len += len(doc)
        if buf_len >= group:  # flush ~group tokens at once
            out[pos : pos + buf_len] = np.concatenate(buf)
            pos += buf_len
            buf, buf_len = [], 0
    if buf:
        out[pos : pos + buf_len] = np.concatenate(buf)

    out.flush()

def shuffle_dataset(dataset):
    dst = dataset.parent / "tokenized_shuffled.npy"
    shuffle_documents(dataset, dst, eos=2, seed=42)
    return dataset


if __name__ == "__main__":

    DST_ROOT = paths.DATA_DIR / "processed/1B-model-vocab-48000-revised"

    datasets = [
        DST_ROOT / "classla-web-bs-v1/tokenized.npy",
        DST_ROOT / "classla-web-bs-v2/tokenized.npy",
        DST_ROOT / "fineweb-2-bos/tokenized.npy",
        DST_ROOT / "classla-web-hr-v1/tokenized.npy",
        DST_ROOT / "classla-web-hr-v2/tokenized.npy",
        DST_ROOT / "riznica/tokenized.npy",
        DST_ROOT / "fineweb-2-hrv/tokenized.npy",
        DST_ROOT / "fineweb-edu-10BT/tokenized.npy",
        DST_ROOT / "fineweb-hq-60BT/tokenized.npy",
        DST_ROOT / "macocu-bs-en-sent/tokenized.npy",
        DST_ROOT / "settimes-bs-en-v2/tokenized.npy",
        DST_ROOT / "settimes-en-hr-v2/tokenized.npy",
        DST_ROOT / "dgt-en-hr-v2021/tokenized.npy",
        DST_ROOT / "macocu-en-hr-sent/tokenized.npy",
        DST_ROOT / "finepdfs-bos/tokenized.npy",
        DST_ROOT / "finepdfs-hrv/tokenized.npy",
        DST_ROOT / "finepdfs-eng/tokenized.npy",
        DST_ROOT / "hplt-bos_Latn-10/tokenized.npy",
        DST_ROOT / "hplt-bos_Latn-9/tokenized.npy",
        DST_ROOT / "hplt-bos_Latn-8/tokenized.npy",
        DST_ROOT / "hplt-hrv_Latn-10/tokenized.npy",
        DST_ROOT / "hplt-hrv_Latn-9/tokenized.npy",
        DST_ROOT / "hplt-hrv_Latn-8/tokenized.npy",
        DST_ROOT / "wikipedia-hr-20231101/tokenized.npy",
        DST_ROOT / "wikipedia-bs-20231101/tokenized.npy",
        DST_ROOT / "wikipedia-en-20231101/tokenized.npy",
    ]

    only = sys.argv[1:]  # dataset folder names to run; empty = all
    selected = [d for d in datasets if not only or d.parent.name in only]
    with ProcessPoolExecutor(max_workers=len(selected)) as pool:  # one process per dataset
        futures = [pool.submit(shuffle_dataset, dataset) for dataset in selected]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Shuffling datasets"):
            print(f"Done: {future.result()}")
