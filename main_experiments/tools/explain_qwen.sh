#!/bin/bash
# Runs explain_qwen_prism.py on salman.khan's finished runs: why PRISM is slow on Qwen3.5 (cost), and why the caption
# gate helps Qwen3.5-0.8B but hurts Qwen3.5-4B (captions). Saved runs only, no GPU.
#   bash main_experiments/tools/explain_qwen.sh [cost|captions]
set -uo pipefail
cd "$(dirname "$0")/../.."
P=reports/progressive_arbitration T=main_experiments/tools/explain_qwen_prism.py WHAT=${1:-}
for PY in "${PY:-}" ~/miniconda3/envs/stream35/bin/python .conda/envs/stream35/bin/python python3; do
  [[ -n $PY ]] && command -v "$PY" >/dev/null && break
done
d() { ls -d "$P/$1"/*_"$2" 2>/dev/null | head -1; }
run() {  # what benchmark label=job ...
  local what=$1 b=$2; shift 2
  [[ -z $WHAT || $WHAT == "$what" ]] || return 0
  local args=() x
  for x in "$@"; do args+=(--run "${x%%=*}=$(d "$b" "${x#*=}")"); done
  $PY $T "$what" --benchmark "$b" "${args[@]}" 2>&1
}
run cost streamingbench "Recent-6 4B=645715" "PRISM 4B=684438" "Recent-6 0.8B=645723" "PRISM 0.8B=679749" \
    "Recent-6 MiniCPM=679728" "PRISM MiniCPM=68442101"
run cost ovo "Recent-6 4B=645714" "PRISM 4B=684437" "Recent-6 0.8B=645722" "PRISM 0.8B=684439"
run captions streamingbench "Recent-6 4B=645715" "CapGate 4B=684445" "Recent-6 0.8B=645723" "CapGate 0.8B=684447"
run captions ovo "Recent-6 4B=645714" "CapGate 4B=684444" "Recent-6 0.8B=645722" "CapGate 0.8B=684446"
run logits streamingbench "PRISM 4B=684438" "CapGate 4B=684445" "PRISM 0.8B=679749" "CapGate 0.8B=684447" \
    "PRISM MiniCPM=68442101"
run logits ovo "PRISM 4B=684437" "CapGate 4B=684444" "PRISM 0.8B=684439" "CapGate 0.8B=684446"
