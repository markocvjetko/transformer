#!/usr/bin/env bash
# Data-mixture ablation. NODES x ACCUM is kept at 64 so the global batch matches the 64-node run
# (NODES x 8 GCDs x bs 4 x ACCUM = 2048 seqs, ~4.2M tokens per optimizer step). Same seed and data plan
# seed in every run, so only the weights differ. sbatch may not request a QOS; Adastra routes
# <=32-node jobs to debug only if <=1 h (150-node cap, cluster-wide), so these land in small.
#
#   bash slurm/1B-model/mixture_ablation.sh                  # 8 nodes, accum 8, 1B tokens, 1 h
#   NODES=64 TOKENS=50000000000 VAL=0.1 TIMEOUT=300 bash slurm/1B-model/mixture_ablation.sh
set -euo pipefail

NODES=${NODES:-8}
ACCUM=$((64 / NODES))
TOKENS=${TOKENS:-1000000000}
VAL=${VAL:-0.25}
TIMEOUT=${TIMEOUT:-60}
BATCH=${BATCH:-1B-model-mixture-ablation-$((TOKENS / 1000000000))B}

CONFIG=scripts/training-1B/config_1B_2048_seq.yaml
COMMON=(
    trainer.devices=8
    trainer.strategy=ddp_tuned_fp32
    trainer.accumulate_grad_batches=$ACCUM
    trainer.max_tokens=$TOKENS
    trainer.val_check_interval=$VAL
    trainer.log_every_n_steps=10
)

# Weights in config order (23 datasets). "hand" keeps the config's hand-picked weights.
NATURAL="[0.013887,0.026196,0.048817,0.000751,0.066058,0.000435,0.042876,0.054837,0.004547,0.008831,0.071863,0.034591,0.000434,0.031622,0.055282,0.055896,0.324361,0.152468,0.003317,0.000275,0.001887,0.000584,0.000185]"
# natural weights with hr/bs scaled up so en = 0.5 and hr + bs + translation = 0.5
NATURAL_50="[0.014873,0.028055,0.052282,0.000804,0.070747,0.000466,0.045919,0.058729,0.004870,0.009458,0.076964,0.037046,0.000465,0.033867,0.059206,0.052462,0.304436,0.143102,0.003317,0.000275,0.001887,0.000584,0.000185]"
# hand weights with all hplt at 0; the other hr/bs sets scaled up so en = 0.5 and hr + bs + translation = 0.5
NO_HPLT="[0.031008,0.058492,0.102189,0.002096,0.129060,0.000000,0.000000,0.000000,0.006346,0.012324,0.100287,0.048272,0.000000,0.000000,0.000000,0.055648,0.322920,0.121432,0.005271,0.000436,0.002998,0.000928,0.000294]"

MIXES=(
    "mix-natural train_dataset.weights=$NATURAL"
    "mix-natural-50 train_dataset.weights=$NATURAL_50"
    "mix-hand"
    "mix-hand-no-hplt train_dataset.weights=$NO_HPLT"
)

for mix in "${MIXES[@]}"; do
    read -r variant overrides <<< "$mix"
    python3 slurm/new_submit.py --cluster adastra --batch "$BATCH" --variant "$variant" \
    src.scripts.gpt2-test-large.train nodes=$NODES gpus_per_node=8 tasks_per_node=8 timeout_min=$TIMEOUT -- \
    "$CONFIG" "${COMMON[@]}" $overrides
done
