#!/usr/bin/env bash
# Hyperparameter studies around the 500B run's setup (config weights, lr 6.2e-4). Same 8-node / 8B-token
# protocol as lr_study.sh: NODES x ACCUM = 64 keeps the 64-node global batch. Compare against
# lr-6.2e-4 in the LR study; the seed runs give the noise floor for every comparison. Adastra routes
# <=32-node jobs to debug only if <=1 h; these land in small.
#
#   bash slurm/1B-model/hparam_study.sh
set -euo pipefail

NODES=${NODES:-8}
ACCUM=$((64 / NODES))
TOKENS=${TOKENS:-8000000000}
VAL=${VAL:-0.2}
BATCH=${BATCH:-1B-model-hparam-study-$((TOKENS / 1000000000))B}

CONFIG=scripts/training-1B/config_1B_2048_seq.yaml
COMMON=(
    trainer.devices=8
    trainer.strategy=ddp_tuned_fp32
    trainer.accumulate_grad_batches=$ACCUM
    trainer.max_tokens=$TOKENS
    trainer.val_check_interval=$VAL
    trainer.log_every_n_steps=10
    lr_scheduler.kwargs.warmup_ratio=0.03  # as in the mixture ablation, so all 8B studies share one baseline
)

# "<variant> <timeout_min> <overrides...>"
STUDIES=(
    # noise floor: seed sets both init and data plan
    "seed-1 270 train_dataset.seed=1"
    "seed-2 270 train_dataset.seed=2"
    # decay to 0 instead of 10% of peak
    "min-lr-0 270 lr_scheduler.kwargs.min_lr_ratio=0.0"
    # cooldown length (config: 0.15)
    "decay-0.10 270 lr_scheduler.kwargs.decay_ratio=0.10"
    "decay-0.25 270 lr_scheduler.kwargs.decay_ratio=0.25"
    # quality cost of dropping the intra-document mask; slower per step, so more time
    "doc-mask 360 model.intra_doc_mask=true"
)

for study in "${STUDIES[@]}"; do
    read -r variant timeout overrides <<< "$study"
    python3 slurm/new_submit.py --cluster adastra --batch "$BATCH" --variant "$variant" \
    src.scripts.gpt2-test-large.train nodes=$NODES gpus_per_node=8 tasks_per_node=8 timeout_min=$timeout -- \
    "$CONFIG" "${COMMON[@]}" $overrides
done
