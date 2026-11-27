#!/usr/bin/env bash
# Peak-LR study on the 500B run's mixture (config weights). NODES x ACCUM is kept at 64 so the global batch
# matches the 64-node run (NODES x 8 GCDs x bs 4 x ACCUM = 2048 seqs, ~4.2M tokens per optimizer step).
# LRs on a sqrt(2) grid around the 500B run's 6.2e-4; same seed and data plan in every run, so only the LR
# differs. Compare final val loss after the decay. Adastra routes <=32-node jobs to debug only if <=1 h;
# these land in small.
#
#   bash slurm/1B-model/lr_study.sh                          # 8 nodes, accum 8, 8B tokens, 4.5 h
#   LRS="8.8e-4 1.24e-3" bash slurm/1B-model/lr_study.sh     # a subset
set -euo pipefail

NODES=${NODES:-8}
ACCUM=$((64 / NODES))
TOKENS=${TOKENS:-8000000000}
VAL=${VAL:-0.2}
TIMEOUT=${TIMEOUT:-270}
LRS=${LRS:-4.4e-4 6.2e-4 8.8e-4 1.24e-3}
BATCH=${BATCH:-1B-model-lr-study-$((TOKENS / 1000000000))B}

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

for lr in $LRS; do
    python3 slurm/new_submit.py --cluster adastra --batch "$BATCH" --variant "lr-$lr" \
    src.scripts.gpt2-test-large.train nodes=$NODES gpus_per_node=8 tasks_per_node=8 timeout_min=$TIMEOUT -- \
    "$CONFIG" "${COMMON[@]}" optimizer.kwargs.lr="$lr"
done
