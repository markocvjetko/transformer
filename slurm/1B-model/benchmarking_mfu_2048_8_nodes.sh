#!/usr/bin/env bash
# One line per benchmark: "<variant> <overrides...>"
set -euo pipefail

CONFIG=scripts/training-1B/config_1B_mfu_bench_2048_no_doc_mask.yaml
COMMON=(
    trainer.max_tokens=1000000000
    trainer.num_nodes=8
    trainer.log_every_n_steps=10

)  

BENCHMARKS=(

    "8-node-bs4 train_dataset.batch_size=4"
    "8-node-bs6 train_dataset.batch_size=6"
    "8-node-bs7 train_dataset.batch_size=7"
    "8-node-bs8 train_dataset.batch_size=8"

   # grad accum_2
    "8-node-bs4-accum2 train_dataset.batch_size=4 trainer.accumulate_grad_batches=2"
    "8-node-bs6-accum2 train_dataset.batch_size=6 trainer.accumulate_grad_batches=2"
    "8-node-bs7-accum2 train_dataset.batch_size=7 trainer.accumulate_grad_batches=2"
    "8-node-bs8-accum2 train_dataset.batch_size=8 trainer.accumulate_grad_batches=2"

   # grad accum_4   
    "8-node-bs4-accum4 train_dataset.batch_size=4 trainer.accumulate_grad_batches=4"
    "8-node-bs6-accum4 train_dataset.batch_size=6 trainer.accumulate_grad_batches=4"
    "8-node-bs7-accum4 train_dataset.batch_size=7 trainer.accumulate_grad_batches=4"
    "8-node-bs8-accum4 train_dataset.batch_size=8 trainer.accumulate_grad_batches=4"

   # grad accum_8
    "8-node-bs4-accum8 train_dataset.batch_size=4 trainer.accumulate_grad_batches=8"
    "8-node-bs6-accum8 train_dataset.batch_size=6 trainer.accumulate_grad_batches=8"
    "8-node-bs7-accum8 train_dataset.batch_size=7 trainer.accumulate_grad_batches=8"
    "8-node-bs8-accum8 train_dataset.batch_size=8 trainer.accumulate_grad_batches=8"
)



for bench in "${BENCHMARKS[@]}"; do
    read -r variant overrides <<< "$bench"
    python3 slurm/new_submit.py --cluster adastra --batch 1B-model-adastra-mfu-2048-seq-len --variant "$variant" \
    src.scripts.gpt2-test-large.train nodes=8 gpus_per_node=8 tasks_per_node=8 timeout_min=120 -- \
    "$CONFIG" "${COMMON[@]}" $overrides
done
