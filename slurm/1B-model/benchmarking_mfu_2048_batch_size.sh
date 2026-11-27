#!/usr/bin/env bash
# One line per benchmark: "<variant> <overrides...>"
set -euo pipefail

CONFIG=scripts/training-1B/config_1B_mfu_bench_2048_no_doc_mask.yaml
COMMON=()

#batchsizes from 1 to 10
BENCHMARKS=(
    "bs1 train_dataset.batch_size=1"
    "bs2 train_dataset.batch_size=2"
    "bs3 train_dataset.batch_size=3"
    "bs4 train_dataset.batch_size=4"
    "bs5 train_dataset.batch_size=5"
    "bs6 train_dataset.batch_size=6"
    "bs7 train_dataset.batch_size=7"
    "bs8 train_dataset.batch_size=8"
    "bs9 train_dataset.batch_size=9"
    "bs10 train_dataset.batch_size=10"
    #same but with grad accum
    "bs1-accum2 train_dataset.batch_size=1 trainer.accumulate_grad_batches=2"
    "bs2-accum2 train_dataset.batch_size=2 trainer.accumulate_grad_batches=2"
    "bs3-accum2 train_dataset.batch_size=3 trainer.accumulate_grad_batches=2"
    "bs4-accum2 train_dataset.batch_size=4 trainer.accumulate_grad_batches=2"
    "bs5-accum2 train_dataset.batch_size=5 trainer.accumulate_grad_batches=2"
    "bs6-accum2 train_dataset.batch_size=6 trainer.accumulate_grad_batches=2"
    "bs7-accum2 train_dataset.batch_size=7 trainer.accumulate_grad_batches=2"
    "bs8-accum2 train_dataset.batch_size=8 trainer.accumulate_grad_batches=2"
    "bs9-accum2 train_dataset.batch_size=9 trainer.accumulate_grad_batches=2"
    "bs10-accum2 train_dataset.batch_size=10 trainer.accumulate_grad_batches=2"

    #grad accum_4   
    "bs1-accum4 train_dataset.batch_size=1 trainer.accumulate_grad_batches=4"
    "bs2-accum4 train_dataset.batch_size=2 trainer.accumulate_grad_batches=4"
    "bs3-accum4 train_dataset.batch_size=3 trainer.accumulate_grad_batches=4"
    "bs4-accum4 train_dataset.batch_size=4 trainer.accumulate_grad_batches=4"
    "bs5-accum4 train_dataset.batch_size=5 trainer.accumulate_grad_batches=4"
    "bs6-accum4 train_dataset.batch_size=6 trainer.accumulate_grad_batches=4"
    "bs7-accum4 train_dataset.batch_size=7 trainer.accumulate_grad_batches=4"
    "bs8-accum4 train_dataset.batch_size=8 trainer.accumulate_grad_batches=4"
    "bs9-accum4 train_dataset.batch_size=9 trainer.accumulate_grad_batches=4"
    "bs10-accum4 train_dataset.batch_size=10 trainer.accumulate_grad_batches=4"

    #grad accum_8
    "bs1-accum8 train_dataset.batch_size=1 trainer.accumulate_grad_batches=8"
    "bs2-accum8 train_dataset.batch_size=2 trainer.accumulate_grad_batches=8"
    "bs3-accum8 train_dataset.batch_size=3 trainer.accumulate_grad_batches=8"
    "bs4-accum8 train_dataset.batch_size=4 trainer.accumulate_grad_batches=8"
    "bs5-accum8 train_dataset.batch_size=5 trainer.accumulate_grad_batches=8"
    "bs6-accum8 train_dataset.batch_size=6 trainer.accumulate_grad_batches=8"
    "bs7-accum8 train_dataset.batch_size=7 trainer.accumulate_grad_batches=8"
    "bs8-accum8 train_dataset.batch_size=8 trainer.accumulate_grad_batches=8"
    "bs9-accum8 train_dataset.batch_size=9 trainer.accumulate_grad_batches=8"
    "bs10-accum8 train_dataset.batch_size=10 trainer.accumulate_grad_batches=8"
)

for bench in "${BENCHMARKS[@]}"; do
    read -r variant overrides <<< "$bench"
    python3 slurm/new_submit.py --cluster adastra --batch 1B-model-adastra-mfu-2048-seq-len --variant "$variant" \
    src.scripts.gpt2-test-large.train nodes=1 gpus_per_node=8 tasks_per_node=8 timeout_min=120 -- \
    "$CONFIG" "${COMMON[@]}" $overrides
done
