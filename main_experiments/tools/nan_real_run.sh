#!/bin/bash
#SBATCH --job-name=nan_real_run
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --partition=faculty
#SBATCH --qos=gtqos
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Find the cause of invalid (NaN) replies with the real evaluator: the PRISM run on Qwen3.5-4B that failed, on its first
# SAMPLES StreamingBench questions, once per setting. Every failure is repeated on the spot (lib/minicpm/nan_trace.py).
#   sbatch main_experiments/tools/nan_real_run.sh
set -uo pipefail
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
export QA_MODEL="${QA_MODEL:-Qwen/Qwen3.5-4B}" NUM_PROCESSES=4 MAX_SAMPLES="${SAMPLES:-120}" PRISM_VOI_LAM=0 PA_NAN_TRACE=1
export PROGRESSIVE_ARBITRATION_TMP_ROOT="/tmp/$USER" PYTHONPATH="$PWD/.pydeps/mobileclip"
export MINICPM_PSM_CLIP_MODEL=open_clip:MobileCLIP-S2:datacompdr
JOB=$SLURM_JOB_ID
n=0
for setting in "as_before|PA_DETERMINISM=fill" "no_nan_fill|PA_DETERMINISM=" "determinism_off|PA_DETERMINISM=off" \
               "plain_attention|PA_DETERMINISM= PA_SDPA=math" "no_memory_reuse|PA_DETERMINISM= PYTORCH_NO_CUDA_MEMORY_CACHING=1"; do
  n=$((n + 1))
  name=${setting%%|*} log="logs/nan_real_run-$JOB-${setting%%|*}.log"
  SECONDS=0
  # shellcheck disable=SC2086  # the settings are a list of VAR=value words
  env SLURM_JOB_ID="${JOB}$n" ${setting#*|} bash main_experiments/minicpm_v46/streamingbench/submit_prism_voi_amd.sh > "$log" 2>&1
  code=$?
  dir=$(grep -m1 '^RESULT_DIR=' "$log" | cut -d= -f2)
  rows=$(cat "$dir"/rank_*/results_incremental.jsonl 2>/dev/null | wc -l)
  invalid=$(cat "$dir"/rank_*/results_incremental.jsonl 2>/dev/null | grep -c -E 'Invalid (option )?logits|!{16}')
  echo "=== $name: $invalid invalid of $rows answers (exit $code, ${SECONDS}s)"
  grep -h '\[nan-trace\]' "$log" | head -8
  (( rows > 0 )) || tail -15 "$log"
done
echo "REAL RUN TEST DONE"
