#!/bin/bash
# Resume the 2026-11-29 EfficientStream-tricks OVO-Bench / StreamingBench runs that hit their 4 h limit, in their own
# result dirs (RESUME_DIR; the evaluators skip questions in their per-process checkpoints, so NUM_PROCESSES stays 4).
# Runs that already timed out are resumed now; runs still going get a resume that starts only if they do not finish.
#   bash main_experiments/tools/queue_ovo_sb_resumes.sh [hours, default 6]
# Chaining a further resume behind earlier resumes: CHAIN="<run>=<resume job> ..." makes each listed run's resume wait
# for that job to end without finishing (time-out); unlisted runs are skipped.
#   CHAIN="563823=567268 563824=567269" bash main_experiments/tools/queue_ovo_sb_resumes.sh 6
set -euo pipefail
cd "$(dirname "$0")/../.."
R=$PWD
HOURS="${1:-6}"
declare -A AFTER=()
for pair in ${CHAIN:-}; do AFTER[${pair%%=*}]=${pair#*=}; done
BASE="ALL,NUM_PROCESSES=4,PROGRESSIVE_ARBITRATION_TMP_ROOT=/tmp/$USER,PYTHONPATH=$R/.pydeps/mobileclip,MINICPM_PSM_CLIP_MODEL=open_clip:MobileCLIP-S2:datacompdr,PRISM_VOI_REACH=100000,PRISM_VOI_HORIZON=100000,PRISM_VOI_MIN_GAP=0"
TRICKS="$BASE,PRISM_VOI_RANKING=es,PRISM_VOI_CAPTIONS=1,PRISM_VOI_HIRES=1"
declare -A RUN=(
  [563823]="ovo|$TRICKS,PRISM_VOI_LAM=0"
  [563824]="ovo|$TRICKS,PRISM_VOI_LAM=1000"
  [563825]="streamingbench|$TRICKS,PRISM_VOI_LAM=0"
  [563826]="streamingbench|$TRICKS,PRISM_VOI_LAM=1000"
  [564060]="ovo|$BASE,PRISM_VOI_RANKING=es,PRISM_VOI_LAM=0,PRISM_VOI_CAPTIONS=1"
  [564061]="streamingbench|$BASE,PRISM_VOI_RANKING=es,PRISM_VOI_LAM=0"
  [564062]="streamingbench|$BASE,PRISM_VOI_RANKING=es,PRISM_VOI_LAM=0,PRISM_VOI_CAPTIONS=1"
)
for job in 563823 563824 563825 563826 564060 564061 564062; do
  bench="${RUN[$job]%%|*}"; vars="${RUN[$job]#*|}"
  dir=reports/progressive_arbitration/$bench/prism_voi_$job
  [[ -d $dir ]] || { echo "no dir for $job ($dir)"; continue; }
  if [[ -n "${CHAIN:-}" ]]; then
    [[ -n "${AFTER[$job]:-}" ]] || continue
    id=$(sbatch --parsable --qos=gtqos --time="$HOURS:00:00" --dependency=afternotok:${AFTER[$job]} \
      --job-name="resume2_$job" --export="$vars,RESUME_DIR=$dir" "main_experiments/minicpm_v46/$bench/submit_prism_voi_amd.sh")
    echo "$job ($bench) second resume $id after ${AFTER[$job]}"
    continue
  fi
  state=$(sacct -j "$job" -X -n -o State | head -1 | tr -d ' ')
  case "$state" in
    COMPLETED) echo "$job completed; nothing to resume"; continue ;;
    RUNNING|PENDING) dep="--dependency=afternotok:$job" ;;
    *) dep="" ;;
  esac
  id=$(sbatch --parsable --qos=gtqos --time="$HOURS:00:00" $dep --job-name="resume_$job" \
    --export="$vars,RESUME_DIR=$dir" "main_experiments/minicpm_v46/$bench/submit_prism_voi_amd.sh")
  echo "$job ($bench, $state) resume $id"
done
