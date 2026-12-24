#!/bin/bash
# PRISM as a controller (controller_replay.py) on the finished Qwen3.5 runs of salman.khan. Saved runs only, no GPU.
# OASIS here is OUR port; the official-code runs must confirm the result.
#   bash main_experiments/tools/controller_replay.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
for PY in "${PY:-}" ~/miniconda3/envs/stream35/bin/python .conda/envs/stream35/bin/python python3; do
  [[ -n $PY ]] && command -v "$PY" >/dev/null && "$PY" -c 'import numpy' 2>/dev/null && break
done
d() { ls -d reports/progressive_arbitration/"$1"/*_"$2" 2>/dev/null | head -1; }
run() {  # title benchmark prism recent6 Name=job ...
  local t=$1 b=$2 p r x s args=(); p=$(d "$2" "$3"); r=$(d "$2" "$4"); shift 4
  if [[ -z $p || -z $r ]]; then echo "skipped $t $b: runs are not on this account"; return 0; fi
  for x in "$@"; do s=$(d "$b" "${x#*=}"); if [[ -n $s ]]; then args+=(--strong "${x%%=*}=$s"); else echo "$t $b: no run ${x#*=}"; fi; done
  [[ ${#args[@]} -gt 0 ]] || return 0
  $PY main_experiments/tools/controller_replay.py --title "$t, $b" --benchmark "$b" --prism "$p" --recent6 "$r" "${args[@]}" 2>&1
}
run "Qwen3.5-4B" ovo 684437 645714 OASIS=68442203 StreamScout=684440
run "Qwen3.5-4B" streamingbench 684438 645715 OASIS=68442103 StreamScout=684441
run "Qwen3.5-0.8B" ovo 684439 645722 OASIS=68442202 StreamScout=684442
run "Qwen3.5-0.8B" streamingbench 679749 645723 OASIS=68442102 StreamScout=684443
