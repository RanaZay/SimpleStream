#!/bin/bash
# Judge many saved StreamBench runs on one held node, one LLaMA-3 judge per GPU (e.g. answers copied from the other account).
#   bash main_experiments/tools/judge_batch.sh <run result dir> ...      # as a gpu_worker.sh task or inside a GPU job
# Output: reports/streambench_judging/<run dir name>/. Judged runs are skipped, so the same command continues after a stop.
set -uo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$REPO_ROOT"
export REPO_ROOT
GPUS=${GPUS:-4}
RUNS=("$@")
mkdir -p logs
judge_every() {  # gpu: judges runs gpu, gpu + GPUS, ...
  local g=$1 i name failed=0
  sleep $((g * ${STAGGER:-20}))  # one model load after the other
  for ((i = g; i < ${#RUNS[@]}; i += GPUS)); do
    name=$(basename "${RUNS[i]}")
    if [[ -f reports/streambench_judging/$name/summary.md ]]; then echo "$name: already judged"; continue; fi
    if SLURM_JOB_ID=${SLURM_JOB_ID:-local}_$i HIP_VISIBLE_DEVICES=$g CUDA_VISIBLE_DEVICES=$g JUDGE_OUT=reports/streambench_judging/$name \
        bash main_experiments/minicpm_v46/streambench_v03/judge_partial_amd.sh "${RUNS[i]}" prism > "logs/judge_batch-$name.log" 2>&1; then
      echo "$name: judged"
    else echo "$name: FAILED, see logs/judge_batch-$name.log"; failed=1; fi
  done
  return $failed
}
pids=() failed=0
for ((g = 0; g < GPUS; g++)); do judge_every $g & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || failed=1; done
for run in "${RUNS[@]}"; do
  name=$(basename "$run")
  echo "$name: $(grep -m1 'Overall' "reports/streambench_judging/$name/summary.md" 2>/dev/null || echo 'no score')"
done
exit $failed
