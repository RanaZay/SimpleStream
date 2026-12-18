#!/bin/bash
# Tables for the runs made after the NaN fix (salman.khan): every method against Recent-6 on Qwen3.5-4B, Qwen3.5-0.8B,
# MiniCPM StreamingBench on salman's question file and the uniform baseline on Qwen3-VL-8B. For each table: accuracy
# (OVO: groups and Total only), paired comparison with Recent-6, mean seconds per answer, and invalid-reply counts.
#   bash main_experiments/tools/qwen_tables.sh            # all tables
#   bash main_experiments/tools/qwen_tables.sh 4b         # only tables whose title contains "4b"
set -uo pipefail
cd "$(dirname "$0")/../.."
P=reports/progressive_arbitration T=main_experiments/tools ONLY=${1:-}
# OVO scoring imports PIL: use the run environment's python (salman: ~/miniconda3, fahad: repo .conda), not the system one
for PY in "${PY:-}" ~/miniconda3/envs/stream35/bin/python .conda/envs/stream35/bin/python python3; do
  [[ -n $PY ]] && command -v "$PY" >/dev/null && break
done
d() { ls -d "$P/$1"/*_"$2" 2>/dev/null | head -1; }

table() {  # title benchmark label=job ...
  local title=$1 b=$2; shift 2
  [[ -z $ONLY || $title == *$ONLY* ]] || return 0
  echo; echo "##### $title"
  local args=() x dir
  for x in "$@"; do
    dir=$(d "$b" "${x#*=}")
    if [[ -n $dir ]]; then args+=(--run "${x%%=*}=$dir"); else echo "  (${x%%=*}: no result dir for job ${x#*=})"; fi
  done
  ((${#args[@]})) || return 0
  $PY $T/benchmark_tables.py --benchmark "$b" --dedupe "${args[@]}" 2>&1 | awk -F'|' -v b="$b" '
    /^## .*latency/ {lat=1}
    /^$/ || /statistically supported/ {next}
    lat && !/^##/ && !/^\| (Component|Algorithmic E2E \(|Memory upkeep|Frames in|Questions timed)/ {next}
    NF>12 && b=="ovo" {printf "|%s|%s|%s|%s|%s|%s|\n", $2, $(NF-5), $(NF-4), $(NF-3), $(NF-2), $(NF-1); next}
    NF>12 {printf "|%s|%s|\n", $2, $(NF-1); next}
    {print}'
  echo "  invalid replies:"
  $PY $T/count_broken_replies.py --benchmark "$b" "${args[@]}" 2>&1 | grep -E "answers,|rror|no such" | sed 's/^/   /'
}

if [[ -z $ONLY || $ONLY == ovo ]]; then
  echo "##### Failed OVO runs: last error lines and end of log (python: $PY)"
  for j in 684439 684446; do
    for f in logs/*"$j"*; do
      [[ -f $f ]] || continue
      echo "== $f"; grep -hE "Error|Traceback|Abort|signal|Killed|CANCELLED|out of memory|Exception" "$f" \
        | grep -v "NAL units" | tail -n 4 | cut -c1-220
      echo "-- last lines:"; tail -n 4 "$f" | cut -c1-220
    done
  done
fi
table "Qwen3.5-4B ovo" ovo Recent-6=645714 PRISM=684437 StreamScout=684440 CapGate=684444 WRWS=645718 OASIS=68442203
table "Qwen3.5-4B streamingbench" streamingbench Recent-6=645715 PRISM=684438 StreamScout=684441 CapGate=684445 WRWS=645719 OASIS=68442103
table "Qwen3.5-0.8B ovo" ovo Recent-6=645722 PRISM=684439 StreamScout=684442 CapGate=684446 WRWS=645726 OASIS=68442202
table "Qwen3.5-0.8B streamingbench" streamingbench Recent-6=645723 PRISM=679749 StreamScout=684443 CapGate=684447 WRWS=645727 OASIS=68442102
table "MiniCPM streamingbench (salman file)" streamingbench Recent-6=679728 PRISM-lam0=68442101 PRISM-lam0.1=68442201
table "Qwen3-VL-8B ovo uniform" ovo Uniform=684448
table "Qwen3-VL-8B streamingbench uniform" streamingbench Uniform=684449
