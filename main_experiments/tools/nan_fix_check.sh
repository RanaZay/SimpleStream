#!/bin/bash
#SBATCH --job-name=nan_fix_check
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --partition=faculty
#SBATCH --qos=gtqos
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# One GPU, minutes: are questions that gave invalid (NaN) replies valid now? Fails unless they are (nan_fix_check.py).
#   sbatch --export=ALL,QA_MODEL=Qwen/Qwen3.5-4B,RUN=reports/progressive_arbitration/ovo/prism_voi_679743 main_experiments/tools/nan_fix_check.sh
set -euo pipefail
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
for env in "${CONDA_ENV_PATH:-none}" "$PWD/.conda/envs/stream35" "$HOME/miniconda3/envs/stream35" "$HOME/.conda/envs/stream35"; do
  [[ -x "$env/bin/python" ]] && { PY="$env/bin/python"; break; }
done
export ROCM_HOME="${ROCM_HOME:-/opt/rocm}" PYTHONNOUSERSITE=1 PYTHONFAULTHANDLER=1 HF_HOME="${HF_HOME:-$PWD/.hf_home}"
export PATH="$ROCM_HOME/bin:$PATH" LD_LIBRARY_PATH="$ROCM_HOME/lib:$ROCM_HOME/lib64:${LD_LIBRARY_PATH:-}"
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1 HF_DEACTIVATE_ASYNC_LOAD=1 ATTN_IMPLEMENTATION=sdpa MINICPM_SEED=42
export MIOPEN_USER_DB_PATH="/tmp/$USER/nan_fix_check_$SLURM_JOB_ID" MIOPEN_CUSTOM_CACHE_DIR="/tmp/$USER/nan_fix_check_$SLURM_JOB_ID"
mkdir -p "$MIOPEN_USER_DB_PATH"
exec "$PY" main_experiments/tools/nan_fix_check.py --model "${QA_MODEL:?}" --run "${RUN:?}"
