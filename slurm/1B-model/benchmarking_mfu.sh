#!/usr/bin/env bash
# One line per benchmark: "<variant> <overrides...>"
set -euo pipefail

CONFIG=scripts/training-1B/config_1B_mfu_bench.yaml
COMMON=(
    trainer.max_tokens=100000000
    trainer.log_every_n_steps=10
    trainer.val_check_interval=1.0
    trainer.limit_val_batches=2
    checkpoint.enabled=false
    train_dataset.batch_size=12 # baseline of the bs12 batch; variants below override it
)

BENCHMARKS=(
    "worker2 train_dataset.num_workers=2"
    "worker4 train_dataset.num_workers=4"
    "worker8 train_dataset.num_workers=8"
    "bs4 train_dataset.batch_size=4"
    "bs6 train_dataset.batch_size=6"
    "bs8 train_dataset.batch_size=8"
    "bs13 train_dataset.batch_size=13"
    "bs14 train_dataset.batch_size=14"
    "bs15 train_dataset.batch_size=15"
    "bs16 train_dataset.batch_size=16"
    "autotune model.compile_mode=max-autotune-no-cudagraphs"
    "fusedce model.fused_ce=true"
    "bs13-fusedce train_dataset.batch_size=13 model.fused_ce=true"
    "bs14-fusedce train_dataset.batch_size=14 model.fused_ce=true"
    "bs15-fusedce train_dataset.batch_size=15 model.fused_ce=true"
    "planned_access train_dataset.type=planned"
    "doc-mask model.intra_doc_mask=true"
    "compile-loss-false model.compile_loss=false"
    "use-torch-sdpa-false model.use_torch_sdpa=false"
    "gqa_factor2 model.use_gqa=true model.gqa_factor=2"
    "gqa_factor4 model.use_gqa=true model.gqa_factor=4"
    "baseline"
    "accum1 trainer.accumulate_grad_batches=1"
    "accum4 trainer.accumulate_grad_batches=4"
    "accum8 trainer.accumulate_grad_batches=8"
    "no-compile model.compile_model=false"
    "no-clip trainer.gradient_clip_val=null"
)

for bench in "${BENCHMARKS[@]}"; do
    read -r variant overrides <<< "$bench"
    python3 slurm/new_submit.py --cluster adastra --batch 1B-model-adastra-mfu-bs12 --variant "$variant" \
    src.scripts.gpt2-test-large.train nodes=1 gpus_per_node=8 tasks_per_node=8 timeout_min=60 -- \
    "$CONFIG" "${COMMON[@]}" $overrides
done
