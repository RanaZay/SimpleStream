#!/bin/bash
# One report of everything that matters for the final tables; run it on each account, it finds what is there.
# Reads only (no GPU, submits nothing). Unfinished runs are listed with their state and are NOT scored.
#   bash main_experiments/tools/final_status.sh | tee reports/final_status.txt
# After the short official-OASIS tests pass, the full runs of the models that passed (and only those):
#   bash main_experiments/tools/final_status.sh submit-oasis
set -uo pipefail
cd "$(dirname "$0")/../.."
for PY in "${PY:-}" ~/miniconda3/envs/stream35/bin/python .conda/envs/stream35/bin/python python3; do
  [[ -n $PY ]] && command -v "$PY" >/dev/null && "$PY" -c 'import numpy' 2>/dev/null && break
done
P=reports/progressive_arbitration T=main_experiments/tools O=reports/oasis_official
OASIS=$T/oasis_official/oasis_official.sh
OURS='sw_hold|sw_worker|c_qwen|c_minicpm|oasis_official|judge|sb_partial_judge'
QUEUE=$(squeue --me -h -o "%i|%j|%T|%M|%S" 2>/dev/null) || QUEUE=
d() { ls -d "$P/$1"/*_"$2" 2>/dev/null | head -1; }
model() { case $1 in qwen3_5-4b) echo Qwen/Qwen3.5-4B ;; qwen3_5-0_8b) echo Qwen/Qwen3.5-0.8B ;; minicpm) echo openbmb/MiniCPM-V-4.6 ;; esac; }

smoke() {  # tag -> passed / a reason; passed = at least 3 of the 4 questions scored, no errors,
         # right model class (a shard that crashes while loading is started again in the full runs)
  local out=$O/ovo_$1_smoke score want=Qwen3_5
  [[ $1 != minicpm ]] || want=MiniCPM
  [[ -d $out ]] || { echo "not on this account"; return; }
  if grep -q "|oasis_official_ovo_$1_smoke|" <<< "$QUEUE"; then echo "still waiting or running"; return; fi
  score=$(MODEL=$(model "$1") LIMIT=1 bash $OASIS score ovo 2>&1 | head -1)
  if [[ $score == [34]" of "*"(0 errors)"* ]] && grep -aqh "\[backbone change\] $want" $out/shard0.log; then echo passed
  else echo "NOT passed: $score"; grep -ahE "Error" $out/shard?.log | sort | uniq -c | sort -rn | head -3 | cut -c1-200; fi
}

if [[ ${1:-} == submit-oasis ]]; then
  for t in qwen3_5-4b qwen3_5-0_8b minicpm; do
    s=$(smoke $t); echo "$t short test: $s"; [[ $s == passed ]] || continue
    for b in ovo streamingbench streambench; do
      n=oasis_official_${b}_$t
      if grep -q "|$n|" <<< "$QUEUE" || [[ -d $O/${b}_$t ]]; then echo "  $b: already submitted or run, skipped"; continue; fi
      echo "  $b: job $(TIME=48:00:00 MODEL=$(model $t) bash $OASIS submit $b)"
    done
  done
  exit 0
fi

echo "##### 1. Our jobs (other people's jobs on this account are not shown)"
echo "job|name|state|time used|start"
grep -E "^[^|]*\|($OURS)" <<< "$QUEUE" || echo "none"
echo; echo "##### 2. Task lists of the held nodes"
echo "waiting:"; cut -d'|' -f1 reports/worker/*.txt 2>/dev/null | grep . | sed 's/^/  /'
echo "done, newest last:"; tail -qn 12 reports/worker/*.done 2>/dev/null | cut -c1-130 | sed 's/^/  /'

echo; echo "##### 3. Official OASIS code"
for t in qwen3_5-4b qwen3_5-0_8b minicpm; do echo "short test $t: $(smoke $t)"; done
for dir in $O/*/; do
  n=$(basename "$dir"); [[ $n != *_smoke && $n != *_timing && $n != crash_* && $n != '*' ]] || continue
  b=${n%%_*}; t=${n#"$b"}; t=${t#_}; m=$(model "$t")
  state=ended; if grep -q "|oasis_official_$n|" <<< "$QUEUE"; then state="waiting or running"; fi
  echo "== $n ($state)"
  if [[ $b != streambench ]]; then MODEL=${m:-Qwen/Qwen3-VL-8B-Instruct} bash $OASIS score "$b" 2>&1 | head -1
  else ls -d "$dir"judge_input 2>/dev/null || echo "answers not complete yet"; fi
done

echo; echo "##### 4. StreamBench: judged in the last 3 days"
for f in $(find reports/streambench_judging -maxdepth 2 -name summary.md -mtime -3 2>/dev/null | sort); do
  echo "== $f"; grep . "$f" | head -14 | cut -c1-200
done

table() {  # title benchmark label=job ...
  local title=$1 b=$2 x id dir args=(); shift 2
  echo; echo "##### 5. $title, $b"
  for x in "$@"; do
    id=${x#*=}; dir=$(d "$b" "$id")
    if grep -q "^$id|" <<< "$QUEUE"; then
      echo "${x%%=*} ($id): $(grep "^$id|" <<< "$QUEUE" | cut -d'|' -f3-5), not scored yet"
    elif [[ -z $dir ]]; then echo "${x%%=*} ($id): no result folder"
    else args+=(--run "${x%%=*}=$dir"); fi
  done
  ((${#args[@]})) || return 0
  "$PY" $T/rescore_verbose_replies.py --benchmark "$b" "${args[@]}" 2>&1 | grep . | tail -n 25
  "$PY" - "${args[@]}" <<'PYEOF' 2>&1 | tail -n 12
import sys
from pathlib import Path
sys.path.insert(0, '.')
from main_experiments.tools.benchmark_tables import latency
from main_experiments.tools.summarize_progressive_arbitration import records
print('mean seconds per question: question to answer / with memory upkeep')
for arg in sys.argv[2::2]:
    label, _, path = arg.partition('=')
    t = latency(records(Path(path), dedupe=True))
    a, b = t.get('PRISM_end_to_end_latency_ms'), t.get('with_upkeep')
    print(f'  {label}: ' + ('no timing stored' if a is None else f'{a / 1000:.2f} / {b / 1000:.2f}'))
PYEOF
}
if [[ -n $(d ovo 684437) ]]; then  # the account that holds the Qwen runs
  table "Qwen3-VL-8B" ovo Recent-6=739678 PRISM=739680 PRISM-fast=744483 WRWS=739684 StreamScout=744089 Uniform=684448
  table "Qwen3-VL-8B" streamingbench Recent-6=739679 PRISM=739681 PRISM-fast=744484 WRWS=739685 StreamScout=744090 Uniform=684449
  table "Qwen3.5-4B" ovo Recent-6=645714 PRISM=684437 PRISM-fast=744140
  table "Qwen3.5-4B" streamingbench Recent-6=645715 PRISM=684438 PRISM-fast=744141
  table "Qwen3.5-0.8B" ovo Recent-6=645722 PRISM=684439 PRISM-fast=744142
  table "Qwen3.5-0.8B" streamingbench Recent-6=645723 PRISM=679749 PRISM-fast=744143
fi
