#!/bin/bash
# Queue, for each EfficientStream-tricks StreamBench run (2026-11-29 batch), a resume that starts only if the run did
# not finish (time-out or failure), then a judge of all 1838 questions once the resume completes.
# Each resume reuses the run's result dir (RESUME_DIR) with the run's exact settings, so answered questions are kept.
#   bash main_experiments/tools/queue_streambench_resumes.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
R=$PWD
BASE="ALL,PROGRESSIVE_ARBITRATION_TMP_ROOT=/tmp/$USER,PYTHONPATH=$R/.pydeps/mobileclip,MINICPM_PSM_CLIP_MODEL=open_clip:MobileCLIP-S2:datacompdr,PRISM_VOI_REACH=100000,PRISM_VOI_HORIZON=100000,PRISM_VOI_MIN_GAP=0"
TRICKS="$BASE,PRISM_VOI_RANKING=es,PRISM_VOI_CAPTIONS=1,PRISM_VOI_HIRES=1"
declare -A RUN=(
  [563827]="$TRICKS,PRISM_VOI_LAM=0"
  [563828]="$TRICKS,PRISM_VOI_LAM=1000"
  [563884]="$TRICKS,STREAMBENCH_ANSWER_STYLE=sentence,PRISM_VOI_LAM=0"
  [563885]="$TRICKS,STREAMBENCH_ANSWER_STYLE=sentence,PRISM_VOI_LAM=1000"
  [564055]="$BASE,PRISM_VOI_RANKING=es,PRISM_VOI_LAM=0"
  [564056]="$BASE,PRISM_VOI_RANKING=es,PRISM_VOI_LAM=0,PRISM_VOI_CAPTIONS=1"
  [564057]="$TRICKS,PRISM_VOI_LAM=0.1"
  [564058]="$BASE,PRISM_VOI_METHOD=streamscout,STREAMBENCH_ANSWER_STYLE=sentence"
)
for job in 563827 563828 563884 563885 564055 564056 564057 564058; do
  dir=reports/progressive_arbitration/streambench_v03/prism_voi_$job
  [[ -d $dir ]] || { echo "no dir for $job"; continue; }
  resume=$(sbatch --parsable --qos=gtqos --time=10:00:00 --dependency=afternotok:$job --job-name=resume_$job \
    --export="${RUN[$job]},RESUME_DIR=$dir" main_experiments/minicpm_v46/streambench_v03/submit_prism_voi_amd.sh)
  judge=$(sbatch --parsable --dependency=afterok:$resume --job-name=judge_full_$job \
    --export=ALL,JUDGE_OUT=reports/streambench_judging/full_prism_voi_$job \
    main_experiments/minicpm_v46/streambench_v03/judge_partial_amd.sh "$dir")
  echo "$job resume $resume judge $judge"
done
