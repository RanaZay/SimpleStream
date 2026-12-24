#!/bin/bash
# "Not confident" analysis (selective_answering.py) on every finished PRISM-VoI λ=0 run of this account. Saved runs only,
# no GPU. A model whose runs are on the other account is skipped with a note.
#   bash main_experiments/tools/selective_answering.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
for PY in "${PY:-}" ~/miniconda3/envs/stream35/bin/python .conda/envs/stream35/bin/python python3; do
  [[ -n $PY ]] && command -v "$PY" >/dev/null && "$PY" -c 'import numpy' 2>/dev/null && break
done
d() { [[ -z $2 ]] || ls -d reports/progressive_arbitration/"$1"/*_"$2" 2>/dev/null | head -1; }
run() {  # title benchmark prism recent6 [wrws]
  local p r w args; p=$(d "$2" "$3"); r=$(d "$2" "$4"); w=$(d "$2" "${5:-}")
  if [[ -z $p || -z $r ]]; then echo "skipped $1 $2: run $3 or $4 is not on this account"; return 0; fi
  args=(); [[ -z $w ]] || args=(--wrws "$w")
  $PY main_experiments/tools/selective_answering.py --title "$1, $2" --benchmark "$2" --prism "$p" --recent6 "$r" "${args[@]}" 2>&1
}
run "MiniCPM" ovo 349368 289856 396217
run "MiniCPM" streamingbench 68442101 679728
run "Qwen3.5-4B" ovo 684437 645714 645718
run "Qwen3.5-4B" streamingbench 684438 645715 645719
run "Qwen3.5-0.8B" ovo 684439 645722 645726
run "Qwen3.5-0.8B" streamingbench 679749 645723 645727
