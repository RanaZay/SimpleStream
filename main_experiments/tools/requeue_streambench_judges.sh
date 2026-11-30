#!/bin/bash
# Replace the 2026-11-29 StreamBench judge jobs, which were queued with a judge_partial_amd.sh that pre-created the
# judge's output dir (FileExistsError), and drop the resumes of runs that finished on their own.
#   bash main_experiments/tools/requeue_streambench_judges.sh
# Partial judges: now for runs already stopped, after the run for runs still going. Full judges: after each resume.
set -euo pipefail
cd "$(dirname "$0")/../.."
J=main_experiments/minicpm_v46/streambench_v03/judge_partial_amd.sh
S=reports/progressive_arbitration/streambench_v03
# Stale judges (old script) and the never-needed resume + judge of the completed runs 564055 and 564058.
scancel 565374 565375 565455 565457 565459 565461 565462 565463 565465 565467 565468 565469 2>/dev/null || true
for job in 563827 563828 563884 563885 564056 564057; do
  state=$(sacct -j "$job" -X -n -o State | head -1 | tr -d ' ')
  dep=""; [[ $state == RUNNING || $state == PENDING ]] && dep="--dependency=afterany:$job"
  id=$(sbatch --parsable $dep --job-name="judge_$job" $J "$S/prism_voi_$job")
  echo "$job ($state) partial judge $id"
done
declare -A RESUME=([563827]=565454 [563828]=565456 [563884]=565458 [563885]=565460 [564056]=565464 [564057]=565466)
for job in 563827 563828 563884 563885 564056 564057; do
  id=$(sbatch --parsable --dependency=afterok:${RESUME[$job]} --job-name="judge_full_$job" \
    --export=ALL,JUDGE_OUT=reports/streambench_judging/full_prism_voi_$job $J "$S/prism_voi_$job")
  echo "$job full judge $id (after resume ${RESUME[$job]})"
done
