#!/bin/bash
#SBATCH --job-name=nan_fix_check
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --partition=faculty
#SBATCH --qos=gtqos
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Does the split patch layer fix the invalid (NaN) answers? Exit 0 only if (1) the layer matches a CPU reference at every
# size for all three Qwen models, and (2) the real PRISM run on the 120 StreamingBench questions that gave 31 invalid
# answers (job 684126) now gives none. rerun_after_nan_fix.sh submits this and makes the reruns wait for it.
set -uo pipefail
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
for env in "${CONDA_ENV_PATH:-none}" "$PWD/.conda/envs/stream35" "$HOME/miniconda3/envs/stream35" "$HOME/.conda/envs/stream35"; do
  [[ -x "$env/bin/python" ]] && { PY="$env/bin/python"; break; }
done
export HF_HOME="${HF_HOME:-$PWD/.hf_home}" ROCM_HOME="${ROCM_HOME:-/opt/rocm}" PYTHONNOUSERSITE=1
(
  export PATH="$ROCM_HOME/bin:$PATH" LD_LIBRARY_PATH="$ROCM_HOME/lib:$ROCM_HOME/lib64:${LD_LIBRARY_PATH:-}"
  export MIOPEN_USER_DB_PATH="/tmp/$USER/patch_check_$SLURM_JOB_ID" MIOPEN_CUSTOM_CACHE_DIR="/tmp/$USER/patch_check_$SLURM_JOB_ID"
  mkdir -p "$MIOPEN_USER_DB_PATH"
  "$PY" main_experiments/tools/patch_embed_check.py Qwen/Qwen3.5-4B Qwen/Qwen3.5-0.8B Qwen/Qwen3-VL-8B-Instruct
)
layer=$?

export QA_MODEL=Qwen/Qwen3.5-4B NUM_PROCESSES=4 MAX_SAMPLES=120 PRISM_VOI_LAM=0 PA_NAN_TRACE=1
export PROGRESSIVE_ARBITRATION_TMP_ROOT="/tmp/$USER" PYTHONPATH="$PWD/.pydeps/mobileclip"
export MINICPM_PSM_CLIP_MODEL=open_clip:MobileCLIP-S2:datacompdr
log="logs/nan_fix_check-$SLURM_JOB_ID-run.log"
env SLURM_JOB_ID="${SLURM_JOB_ID}1" bash main_experiments/minicpm_v46/streamingbench/submit_prism_voi_amd.sh > "$log" 2>&1
dir=$(grep -m1 '^RESULT_DIR=' "$log" | cut -d= -f2)
rows=$(cat "$dir"/rank_*/results_incremental.jsonl 2>/dev/null | wc -l)
invalid=$(cat "$dir"/rank_*/results_incremental.jsonl 2>/dev/null | grep -c -E 'Invalid (option )?logits|!{16}')
long=$(cat "$dir"/rank_*/results_incremental.jsonl 2>/dev/null | grep -c -E '"num_frames": ?([89]|1[0-9])\b')
echo "=== real run: $invalid invalid of $rows answers (was 31 of 120); $long answers used 8+ frames"
grep -h '\[nan-trace\]' "$log" | head -4
(( rows >= 115 )) || tail -20 "$log"
if (( layer == 0 && invalid == 0 && rows >= 115 )); then
  if [[ -s reports/worker/after_check.txt ]]; then  # runs for the held nodes that had to wait for this check
    ( flock 9; cat reports/worker/after_check.txt >> reports/worker/tasks.txt; : > reports/worker/after_check.txt ) 9>reports/worker/tasks.txt.lock
  fi
  echo "FIX CHECK PASSED"
else echo "FIX CHECK FAILED"; exit 1; fi
