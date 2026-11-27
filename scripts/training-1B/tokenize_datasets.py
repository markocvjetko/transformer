import subprocess
import sys

from src.utils import paths

ROOT = paths.DATA_DIR
DST_ROOT = paths.DATA_DIR / "processed/1B-model-vocab-48000-revised"

config = {
    "max_docs": None,  # debug cap; None = whole corpus
    "tokenizer_path": paths.EXPERIMENTS_DIR / "1B-model/hr_en_bs_tokenizer_48000_revised",
    "n_workers": 180,
    "n_shards": 500,
}
datasets = {
    ## BOSNIAN
    "classla-web-bs-v1": {
        "input": ROOT / "interim/classla-web-bs-v1/MaCoCu-Genre-DEDUPLICATED.bs.jsonl",
        "output": DST_ROOT / "classla-web-bs-v1/",
        "encoder": "encode_simple",
        "type": "json",
    },
    "classla-web-bs-v2": {
        "input": ROOT / "raw/classla-web-bs-v2/CLASSLA-web.bs.2.0.jsonl",
        "output": DST_ROOT / "classla-web-bs-v2/",
        "encoder": "encode_simple",
        "type": "json",
    },
    "fineweb-2-bos": {
        "input": ROOT / "raw/fineweb-2-bos/data/bos_Latn/",
        "output": DST_ROOT / "fineweb-2-bos/",
        "encoder": "encode_simple",
        "type": "hf",
    },
    ### CROATIAN
    "classla-web-hr-v1": {
        "input": ROOT / "interim/classla-web-hr-v1/MaCoCu-Genre-DEDUPLICATED.hr.jsonl",
        "output": DST_ROOT / "classla-web-hr-v1/",
        "encoder": "encode_simple",
        "type": "json",
    },
    "classla-web-hr-v2": {
        "input": ROOT / "raw/classla-web-hr-v2/CLASSLA-web.hr.2.0.jsonl",
        "output": DST_ROOT / "classla-web-hr-v2/",
        "encoder": "encode_simple",
        "type": "json",
    },
    "riznica": {
        "input": ROOT / "interim/riznica/riznica.jsonl",
        "output": DST_ROOT / "riznica/",
        "encoder": "encode_simple",
        "type": "json",
    },
    "fineweb-2-hrv": {
        "input": ROOT / "raw/fineweb-2-hrv/data/hrv_Latn/",
        "output": DST_ROOT / "fineweb-2-hrv/",
        "encoder": "encode_simple",
        "type": "hf",
    },
    ### ENGLISH
    "fineweb_edu": {
        "input": ROOT / "raw/fineweb-edu-10BT/sample/10BT",
        "output": DST_ROOT / "fineweb-edu-10BT/",
        "encoder": "encode_simple",
        "type": "hf",
    },
    "fineweb_hq": {
        "input": ROOT / "raw/fineweb-hq-60BT",
        "output": DST_ROOT / "fineweb-hq-60BT/",
        "encoder": "encode_simple",
        "type": "hf",
    },
    ### BOSNIAN-ENGLISH
    "macocu-bs-en-sent": {
        "input": ROOT / "interim/macocu-bs-en-sent/MacoCu-bs-en.jsonl",
        "output": DST_ROOT / "macocu-bs-en-sent/",
        "encoder": "encode_bs_en",
        "type": "json",
    },
    "settimes-bs-en-v2": {
        "input": ROOT / "interim/settimes-bs-en-v2/SETIMES-bs-en.jsonl",
        "output": DST_ROOT / "settimes-bs-en-v2/",
        "encoder": "encode_bs_en",
        "type": "json",
    },
    ### CROATIAN-ENGLISH
    "settimes-en-hr-v2": {
        "input": ROOT / "interim/settimes-en-hr-v2/SETIMES-en-hr.jsonl",
        "output": DST_ROOT / "settimes-en-hr-v2/",
        "encoder": "encode_hr_en",
        "type": "json",
    },
    "dgt-en-hr-v2021": {
        "input": ROOT / "interim/dgt-en-hr-v2021/DGT-en-hr.jsonl",
        "output": DST_ROOT / "dgt-en-hr-v2021/",
        "encoder": "encode_hr_en",
        "type": "json",
    },
    "macocu-en-hr-sent": {
        "input": ROOT / "interim/macocu-en-hr-sent/MacoCu-en-hr.jsonl",
        "output": DST_ROOT / "macocu-en-hr-sent/",
        "encoder": "encode_hr_en",
        "type": "json",
    },

    ################
    ### FINEPDFs ###
    "finepdfs-bs": {
        "input": ROOT / "raw/finepdfs-bos/data/bos_Latn/",
        "output": DST_ROOT / "finepdfs-bos/",
        "encoder": "encode_simple",
        "type": "hf",
    },
    "finepdfs-hr": {
        "input": ROOT / "raw/finepdfs-hrv/data/hrv_Latn/",
        "output": DST_ROOT / "finepdfs-hrv/",
        "encoder": "encode_simple",
        "type": "hf",
    },

    "finepdfs-en": {
        "input": ROOT / "raw/finepdfs-eng/data/eng_Latn/",
        "output": DST_ROOT / "finepdfs-eng/",
        "encoder": "encode_simple",
        "type": "hf",
    },

    ##############
    ### HPLT #####
    "hplt-bs-10": {
        "input": ROOT / "raw/hplt/bos_Latn/10_1.jsonl",
        "output": DST_ROOT / "hplt-bos_Latn-10/",
        "encoder": "encode_simple",
        "type": "json",
    },
    "hplt-bs-9": {
        "input": ROOT / "raw/hplt/bos_Latn/9_1.jsonl",
        "output": DST_ROOT / "hplt-bos_Latn-9/",
        "encoder": "encode_simple",
        "type": "json",
    },
    "hplt-bs-8": {
        "input": ROOT / "raw/hplt/bos_Latn/8_1.jsonl",
        "output": DST_ROOT / "hplt-bos_Latn-8/",
        "encoder": "encode_simple",
        "type": "json",
    },

    "hplt-hr-10": {
        "input": ROOT / "raw/hplt/hrv_Latn/10_1.jsonl",
        "output": DST_ROOT / "hplt-hrv_Latn-10/",
        "encoder": "encode_simple",
        "type": "json",
    },
    "hplt-hr-9": {
        "input": ROOT / "raw/hplt/hrv_Latn/9_1.jsonl",
        "output": DST_ROOT / "hplt-hrv_Latn-9/",
        "encoder": "encode_simple",
        "type": "json",
    },
    "hplt-hr-8": {
        "input": ROOT / "raw/hplt/hrv_Latn/8_1.jsonl",
        "output": DST_ROOT / "hplt-hrv_Latn-8/",
        "encoder": "encode_simple",
        "type": "json",
    },

    #############
    ## EVALS ####
    "wikipedia-hr": {
        "input": ROOT / "raw/wikipedia-hr-20231101/20231101.hr",
        "output": DST_ROOT / "wikipedia-hr-20231101",
        "encoder": "encode_simple",
        "type": "hf",
    },
    "wikipedia-bs": {
        "input": ROOT / "raw/wikipedia-bs-20231101/20231101.bs",
        "output": DST_ROOT / "wikipedia-bs-20231101",
        "encoder": "encode_simple",
        "type": "hf",
    },
    "wikipedia-en": {
        "input": ROOT / "raw/wikipedia-en-20231101/20231101.en",
        "output": DST_ROOT / "wikipedia-en-20231101",
        "encoder": "encode_simple",
        "type": "hf",
    },
}


def main():
    only = sys.argv[1:]  # dataset names to run; empty = all
    for name, d in datasets.items():
        if only and name not in only:
            continue
        print(f"=== {name} ===", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.datasets.preprocess.tokenize_dataset",
                f"max_docs={'null' if config['max_docs'] is None else config['max_docs']}",
                f"n_shards={config['n_shards']}",
                f"n_workers={config['n_workers']}",
                f"dataset_path={d['input']}",
                f"save_path={d['output']}",
                f"encoder={d['encoder']}",
                f"source={d['type']}",
                f"tokenizer_path={config['tokenizer_path']}",
            ],
            check=True,
            cwd=paths.ROOT,
        )

if __name__ == "__main__":
    main()
