#!/bin/bash
# StreamBench on Qwen3.5 (held nodes, gpu_worker.sh): hold back every run whose context can be long enough to give
# invalid (NaN) logits, and line up PRISM's own runs with them. One-sentence answers, as for the competitors.
#   bash main_experiments/tools/park_streambench_tasks.sh park      # move/add them to reports/worker/parked.txt
#   bash main_experiments/tools/park_streambench_tasks.sh release   # once the NaN fix is in: back to the live list
# PRISM runs per backbone: r6tricks (Recent-6 + all EfficientStream tricks, the baseline), prismtricks (PRISM + all
# tricks, as MiniCPM run 563884) and gatepropose (top-5 captions behind the gate, captions may propose an answer).
# Both commands can be repeated safely: a task already waiting, parked or done is not added twice.
set -euo pipefail
cd "$(dirname "$0")/../.."
MODE="${1:?park or release}"
TASKS="${TASKS:-reports/worker/tasks.txt}"
PARKED="${TASKS%tasks.txt}parked.txt"
[[ "$PARKED" != "$TASKS" ]] || PARKED="$TASKS.parked"
mkdir -p "$(dirname "$TASKS")"; touch "$TASKS" "$PARKED" "${TASKS%.txt}.done"
exec 9>"$TASKS.lock"; flock 9  # the worker rewrites the list under this lock when it takes a task
known() { grep -qs -F "$1|" "$TASKS" "$PARKED" "${TASKS%.txt}.done"; }
case $MODE in
  park)
    LAUNCH=main_experiments/minicpm_v46/streambench_v03/submit_prism_voi_judged_amd.sh
    TRICKS="STREAMBENCH_SHARDS=4 STREAMBENCH_ANSWER_STYLE=sentence PRISM_VOI_REACH=100000 PRISM_VOI_HORIZON=100000 PRISM_VOI_MIN_GAP=0 PRISM_VOI_RANKING=es PRISM_VOI_CAPTIONS=1 PRISM_VOI_HIRES=1"
    GATE="PRISM_VOI_CAPTION_TOPK=5 PRISM_VOI_CAPTION_NOTE=1 PRISM_VOI_CAPTION_GATE=1 PRISM_VOI_CAPTION_PROPOSE=1"
    for m in Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-4B; do
      t="sb_$(basename "$m" | tr 'A-Z.' 'a-z_')"
      for run in "r6tricks|PRISM_VOI_LAM=1000" "prismtricks|PRISM_VOI_LAM=0" "gatepropose|PRISM_VOI_LAM=0 $GATE"; do
        label="${t}_${run%%|*}"
        known "$label" || printf '%s|%s|%s\n' "$label" "QA_MODEL=$m $TRICKS ${run#*|}" "$LAUNCH" >> "$PARKED"
      done
    done
    grep -E '^sb_qwen3_5-[^|]*_(streamscout|oasis)\|' "$TASKS" >> "$PARKED" || true
    grep -vE '^sb_qwen3_5-[^|]*_(streamscout|oasis)\|' "$TASKS" | awk '!seen[$0]++' > "$TASKS.new" || true
    mv "$TASKS.new" "$TASKS" ;;
  release)
    cat "$PARKED" >> "$TASKS"
    awk '!seen[$0]++' "$TASKS" > "$TASKS.new" && mv "$TASKS.new" "$TASKS"
    : > "$PARKED" ;;
  *) echo "park or release" >&2; exit 2 ;;
esac
echo "--- live ($TASKS):"; cut -d'|' -f1 "$TASKS"
echo "--- parked ($PARKED):"; cut -d'|' -f1 "$PARKED"
