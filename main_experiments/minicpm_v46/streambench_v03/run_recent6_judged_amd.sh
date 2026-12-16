#!/bin/bash
# Recent-6 on StreamBench, then the author LLaMA-3-8B judge, in one go (for gpu_worker.sh tasks; the other methods
# have their own *_judged_amd.sh launchers). Needs SLURM_JOB_ID and PRISM_BASELINE=1 from the caller.
set -euo pipefail
export REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$REPO_ROOT"
D=main_experiments/minicpm_v46/streambench_v03
bash $D/submit_progressive_arbitration_exact_recent_amd.sh || echo "Inference exited nonzero; judging saved answers anyway"
JUDGE_OUT="reports/streambench_judging/recent6_$SLURM_JOB_ID" \
    bash $D/judge_partial_amd.sh "reports/progressive_arbitration/streambench_v03/recent6_$SLURM_JOB_ID" prism
