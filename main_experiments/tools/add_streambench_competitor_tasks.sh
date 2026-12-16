#!/bin/bash
# Add the StreamBench competitor runs (one-sentence answers, judged) to the held nodes' task list (gpu_worker.sh).
#   bash main_experiments/tools/add_streambench_competitor_tasks.sh                    # Qwen3.5-0.8B and -4B, 4 methods
#   bash main_experiments/tools/add_streambench_competitor_tasks.sh Qwen/Qwen3.5-4B    # one backbone
# Same settings as queue_competitors.sh. A task already waiting or done is skipped, so running this twice is safe.
# OASIS goes last: it is by far the slowest. Nothing is added unless the backbones, the judge and the embedder are local.
set -euo pipefail
cd "$(dirname "$0")/../.."
TASKS="${TASKS:-reports/worker/tasks.txt}"
HUB="${HF_HOME:-$PWD/.hf_home}/hub"
MODELS=("$@"); (( $# )) || MODELS=(Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-4B)
snapshot() { ls -d "$HUB/models--${1//\//--}"/snapshots/* 2>/dev/null | head -1 || true; }
missing=0
for m in "${MODELS[@]}" meta-llama/Meta-Llama-3-8B-Instruct Qwen/Qwen3-Embedding-0.6B; do
  [[ -n "$(snapshot "$m")" ]] || { echo "NOT DOWNLOADED: $m (looked in $HUB)" >&2; missing=1; }
done
(( missing == 0 )) || { echo "Nothing added." >&2; exit 2; }
EMB=$(snapshot Qwen/Qwen3-Embedding-0.6B)
D=main_experiments/minicpm_v46/streambench_v03
SB="STREAMBENCH_SHARDS=4 STREAMBENCH_ANSWER_STYLE=sentence"
WHOLE="PRISM_VOI_REACH=100000 PRISM_VOI_HORIZON=100000 PRISM_VOI_MIN_GAP=0"
mkdir -p "$(dirname "$TASKS")"; touch "$TASKS"
add() {  # label vars launcher; under the worker's lock, because the worker rewrites the file when it takes a task
  ( flock 9
    if grep -qs -F "$1|" "$TASKS" "${TASKS%.txt}.done"; then echo "skip  $1 (already listed or done)"; else
      printf '%s|%s|%s\n' "$1" "$2" "$3" >> "$TASKS"; echo "added $1"; fi ) 9>"$TASKS.lock"
}
for method in recent6 streamscout wrws oasis; do
  for m in "${MODELS[@]}"; do
    label="sb_$(basename "$m" | tr 'A-Z.' 'a-z_')_$method"
    case $method in
      recent6) add "$label" "QA_MODEL=$m $SB PRISM_BASELINE=1" $D/run_recent6_judged_amd.sh ;;
      oasis) add "$label" "QA_MODEL=$m $SB PRISM_OASIS=paper OASIS_EMBEDDING_MODEL=$EMB" $D/submit_oasis_paper_judged_amd.sh ;;
      *) add "$label" "QA_MODEL=$m $SB PRISM_VOI_METHOD=$method $WHOLE" $D/submit_prism_voi_judged_amd.sh ;;
    esac
  done
done
echo "--- waiting in $TASKS:"; cut -d'|' -f1 "$TASKS"
