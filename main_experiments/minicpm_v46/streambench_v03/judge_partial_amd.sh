#!/bin/bash
#SBATCH --job-name=sb_partial_judge
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --partition=faculty
#SBATCH --qos=gtqos
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# Judge the questions a StreamBench run answered before it stopped (e.g. a 10 h time-out), from its per-question
# checkpoint. Results are paired with other runs on the shared questions; the run itself can still be resumed with
# RESUME_DIR to finish all 1838.
#   sbatch --dependency=afterany:<run job> judge_partial_amd.sh reports/progressive_arbitration/streambench_v03/prism_voi_<run job>
# Output: reports/streambench_judging/partial_<run dir name>/
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$REPO_ROOT"
RUN="${1:?usage: judge_partial_amd.sh <run result dir> [method]}"
METHOD="${2:-prism}"
export HF_HOME="${HF_HOME:-$REPO_ROOT/.hf_home}"
STREAMCHAT_SOURCE="${STREAMCHAT_SOURCE:-$REPO_ROOT/.cache/streamchat_judge}"
JUDGE_MODEL="${JUDGE_MODEL:-$(ls -d "$HF_HOME"/hub/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/* 2>/dev/null | head -1)}"
PYTHON_BIN="${PYTHON_BIN:-${CONDA_ENV_PATH:-$REPO_ROOT/.conda/envs/stream35}/bin/python}"
OUT="${JUDGE_OUT:-reports/streambench_judging/partial_$(basename "$RUN")}"
# The judge creates OUT itself; a leftover OUT without a summary is a failed earlier attempt.
if [[ -d "$OUT" && ! -f "$OUT/summary.md" ]]; then rm -rf "$OUT"; fi
[[ -d "$OUT" ]] && { echo "$OUT is already judged"; exit 1; }
ANSWERS="reports/streambench_judging/answers/$(basename "$OUT").json"
mkdir -p "$(dirname "$ANSWERS")"
# Answered questions, without errors, from the checkpoint (a finished run's results file is used as is).
COUNT=$("$PYTHON_BIN" - "$RUN" "$ANSWERS" <<'EOF'
import json, sys
from pathlib import Path
run, out = Path(sys.argv[1]), Path(sys.argv[2])
final = run / 'streambench_v0_3_smoke_results.json'
if final.exists():
    rows = json.loads(final.read_text())['results']
else:
    seen = {}
    # A sharded run (STREAMBENCH_SHARDS) keeps one checkpoint per shard folder.
    parts = [p for p in [run / 'results_incremental.jsonl', *sorted(run.glob('shard_*/results_incremental.jsonl'))] if p.exists()]
    if not parts:
        raise SystemExit(f'no results_incremental.jsonl in {run} or its shard_* folders')
    lines = [line for p in parts for line in p.read_text().splitlines()]
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue  # blank, or a line a resumed run is still writing
        if not any(m.get('error') for m in row.get('methods', [])):
            seen[(row['video_index'], row['breakpoint_index'])] = row
    rows = [seen[k] for k in sorted(seen)]
out.write_text(json.dumps(dict(config=dict(partial_of=str(run)), results=rows), ensure_ascii=False))
print(len(rows))
EOF
)
echo "Judging $COUNT answered questions from $RUN"
export TMPDIR="/tmp/$USER/sb_partial_judge_${SLURM_JOB_ID:-local}"
mkdir -p "$TMPDIR"
bash main_experiments/minicpm_v46/streambench_v03/submit_author_judge_amd.sh \
    --results "$ANSWERS" --method "$METHOD" --source "$STREAMCHAT_SOURCE" \
    --judge-model "$JUDGE_MODEL" --output-dir "$OUT" --expected "$COUNT" --allow-inference-errors
cat "$OUT/summary.md"
