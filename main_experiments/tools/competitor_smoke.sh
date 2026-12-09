#!/bin/bash
#SBATCH --job-name=competitor_smoke
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --partition=faculty
#SBATCH --qos=gtqos
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# Smoke test of the competitor reimplementations on another backbone: Recent-6, StreamScout (zero-shot), WRWS and
# OASIS (paper setting) on 20 questions each of StreamingBench and OVO-Bench, one GPU, one run after another.
#   sbatch --export=ALL,QA_MODEL=Qwen/Qwen3.5-0.8B main_experiments/tools/competitor_smoke.sh
# Each run gets its own result dir (job id + run number); the summary at the end prints each run's accuracy.
set -uo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$REPO_ROOT"
: "${QA_MODEL:?set QA_MODEL, e.g. Qwen/Qwen3.5-0.8B}"
export QA_MODEL NUM_PROCESSES=1 MAX_SAMPLES="${MAX_SAMPLES:-20}" PROGRESSIVE_ARBITRATION_TMP_ROOT="/tmp/$USER"
export PYTHONPATH="$REPO_ROOT/.pydeps/mobileclip" MINICPM_PSM_CLIP_MODEL=open_clip:MobileCLIP-S2:datacompdr
export OASIS_EMBEDDING_MODEL="${OASIS_EMBEDDING_MODEL:-$(ls -d "$REPO_ROOT"/.hf_home/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots/* | head -1)}"
WHOLE="PRISM_VOI_REACH=100000 PRISM_VOI_HORIZON=100000 PRISM_VOI_MIN_GAP=0"
JOB=$SLURM_JOB_ID
n=0
for bench in streamingbench ovo; do
  d=main_experiments/minicpm_v46/$bench
  for run in "recent6|PRISM_BASELINE=1|$d/submit_progressive_arbitration_exact_recent_amd.sh" \
             "streamscout|PRISM_VOI_METHOD=streamscout $WHOLE|$d/submit_prism_voi_amd.sh" \
             "wrws|PRISM_VOI_METHOD=wrws $WHOLE|$d/submit_prism_voi_amd.sh" \
             "oasis|PRISM_OASIS=paper|$d/submit_oasis_paper_amd.sh"; do
    IFS='|' read -r name vars launcher <<< "$run"
    n=$((n + 1))
    echo "=== $bench $name (run $n) with $QA_MODEL"
    env SLURM_JOB_ID="${JOB}${n}" $vars bash "$launcher" > "logs/competitor_smoke-$JOB-$bench-$name.log" 2>&1
    echo "exit $? ; log logs/competitor_smoke-$JOB-$bench-$name.log"
    grep -E "RESULT_DIR=|Overall|Total|Traceback|Error" "logs/competitor_smoke-$JOB-$bench-$name.log" | tail -4
  done
done
