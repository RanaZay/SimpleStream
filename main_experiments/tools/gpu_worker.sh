#!/bin/bash
#SBATCH --job-name=sw_worker
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --partition=faculty
#SBATCH --qos=gtqos
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
# A worker that keeps one node and runs our experiments back to back from a task file, so a new run starts as soon
# as the previous one ends instead of waiting in the queue again. It releases the node by itself when the task file
# stays empty for IDLE_MINUTES (default 20), so it never sits on idle GPUs.
#
#   sbatch main_experiments/tools/gpu_worker.sh                       # tasks from reports/worker/tasks.txt
#   sbatch --export=ALL,TASKS=reports/worker/b.txt main_experiments/tools/gpu_worker.sh   # a second worker, own list
#
# Add a task (any time, also while the worker runs): one line  label|VAR=value VAR=value|launcher
#   echo "r6_ovo|PRISM_BASELINE=1|main_experiments/minicpm_v46/ovo/submit_progressive_arbitration_exact_recent_amd.sh" >> reports/worker/tasks.txt
# Each task runs as `env SLURM_JOB_ID=<worker job><2-digit run> VARS bash launcher`, so it gets its own result dir
# (e.g. recent6_68000103). Done tasks move to tasks.done with their exit code; logs go to logs/worker-<job>-<label>.log.
set -uo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$REPO_ROOT"
TASKS="${TASKS:-reports/worker/tasks.txt}"
IDLE_MINUTES="${IDLE_MINUTES:-20}"
mkdir -p "$(dirname "$TASKS")" logs
touch "$TASKS"
export NUM_PROCESSES="${NUM_PROCESSES:-4}" PROGRESSIVE_ARBITRATION_TMP_ROOT="/tmp/$USER"
export PYTHONPATH="${PYTHONPATH:-$REPO_ROOT/.pydeps/mobileclip}"
export MINICPM_PSM_CLIP_MODEL="${MINICPM_PSM_CLIP_MODEL:-open_clip:MobileCLIP-S2:datacompdr}"
JOB=$SLURM_JOB_ID
n=0
idle=0
echo "worker $JOB on $(hostname), tasks from $TASKS, releases the node after $IDLE_MINUTES idle minutes"

next_task() {
  # Pop the first non-empty line under a lock, so two workers on one file never take the same task.
  ( flock 9
    line=$(grep -m1 -v '^[[:space:]]*$' "$TASKS" || true)
    if [[ -n "$line" ]]; then
      awk -v l="$line" 'found || $0 != l { print; next } { found = 1 }' "$TASKS" > "$TASKS.tmp" && mv "$TASKS.tmp" "$TASKS"
    fi
    printf '%s' "$line"
  ) 9>"$TASKS.lock"
}

while true; do
  task=$(next_task)
  if [[ -z "$task" ]]; then
    if (( idle >= IDLE_MINUTES )); then
      echo "$(date '+%F %T') no task for $IDLE_MINUTES minutes: releasing the node"
      break
    fi
    sleep 60
    idle=$((idle + 1))
    continue
  fi
  idle=0
  n=$((n + 1))
  IFS='|' read -r label vars launcher <<< "$task"
  run_id="${JOB}$(printf '%02d' "$n")"
  log="logs/worker-$JOB-$label.log"
  echo "$(date '+%F %T') start $label (run id $run_id): $vars $launcher"
  # shellcheck disable=SC2086  # vars is a list of VAR=value words
  env SLURM_JOB_ID="$run_id" $vars bash $launcher > "$log" 2>&1
  code=$?
  echo "$(date '+%F %T') end $label exit $code; $(grep -m1 '^RESULT_DIR=' "$log" || echo 'no result dir'); log $log"
  printf '%s\texit %s\trun %s\t%s\n' "$(date '+%F %T')" "$code" "$run_id" "$task" >> "${TASKS%.txt}.done"
done
