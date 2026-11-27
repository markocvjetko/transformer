#!/usr/bin/env bash
# The real run: 1B model, 500B tokens, 64 nodes x 8 GCDs, 24 h per job.
#
#   bash slurm/1B-model/train_1B_500B.sh                      # fresh start
#   bash slurm/1B-model/train_1B_500B.sh <run_dir>/last.ckpt  # continue in a new job
#   STRATEGY=auto bash slurm/1B-model/train_1B_500B.sh        # override the DDP strategy
#   AFTER=<jobid> bash slurm/1B-model/train_1B_500B.sh <run_dir of jobid>/last.ckpt
#                                    # queue the next job now; starts when <jobid> ends (any state)
#   TIMEOUT=2160 bash slurm/1B-model/train_1B_500B.sh         # one 36 h job: over 24 h needs QOS long
#   NODES=32 BS=8 bash slurm/1B-model/train_1B_500B.sh        # fewer nodes, same 2048 seqs (4.19M tokens) per step
#
# Resuming rotates the data plan by global_step * world_size * batch, so NODES, devices,
# batch size and accumulation must stay the same across all jobs of this run.
set -euo pipefail

CONFIG=scripts/training-1B/config_1B_2048_seq.yaml
NODES=${NODES:-64}
BS=${BS:-4}  # per GCD; accumulation fills the rest of the 2048-sequence global batch
ACCUM=$((2048 / (NODES * 8 * BS)))
[ $((NODES * 8 * BS * ACCUM)) -eq 2048 ] || { echo "NODES*8*BS must divide 2048" >&2; exit 1; }
STRATEGY=${STRATEGY:-ddp_tuned_fp32}  # ddp_tuned | ddp_tuned_fp32 | auto
VARIANT=1B-2048-FULL-$STRATEGY
[ "$NODES" -eq 64 ] || VARIANT+=-${NODES}n-bs${BS}x${ACCUM}
RESUME=${1:-}
AFTER=${AFTER:-}
TIMEOUT=${TIMEOUT:-1440}  # minutes

COMMON=(
    trainer.devices=8
    trainer.strategy="$STRATEGY"
    trainer.log_every_n_steps=25
    train_dataset.batch_size=$BS
    trainer.accumulate_grad_batches=$ACCUM
)
CLUSTER=()
if [ -n "$RESUME" ]; then
    # with AFTER the checkpoint is written by that job, so only its folder has to exist yet
    [ -f "$RESUME" ] || { [ -n "$AFTER" ] && [ -d "$(dirname "$RESUME")" ]; } || { echo "checkpoint not found: $RESUME" >&2; exit 1; }
    COMMON+=(trainer.resume_from="$(realpath "$RESUME")")
fi
if [ -n "$AFTER" ]; then
    CLUSTER+=(dependency=afterany:"$AFTER")  # afterany: job 1 ends by timeout, which afterok would not accept
fi

python3 slurm/new_submit.py --cluster adastra --batch 1B-model-500B --variant "$VARIANT" \
src.scripts.gpt2-test-large.train nodes=$NODES gpus_per_node=8 tasks_per_node=8 timeout_min=$TIMEOUT "${CLUSTER[@]}" -- \
"$CONFIG" "${COMMON[@]}"
