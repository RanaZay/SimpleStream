#!/bin/bash
#SBATCH --job-name=sb_first_sentence
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --partition=faculty
#SBATCH --qos=gtqos
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# StreamBench: is StreamScout's lead more than longer answers? Cut every method's saved answers to the first sentence,
# judge them with the same LLaMA-3 judge (1 GPU, no video, no new answers) and compare with the scores of the whole answers.
#   sbatch main_experiments/tools/first_sentence_check.sh        # the MiniCPM one-sentence runs on fahad.khan
#   RUNS="Label=<run dir name> ..." sbatch ...                   # other runs, judged before under the same name
# A finished part is kept, so after a time-out the same command continues. The runs and their old scores are only read.
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$REPO_ROOT"
export REPO_ROOT HF_HOME="${HF_HOME:-$REPO_ROOT/.hf_home}"
RUNS="${RUNS:-StreamScout=prism_voi_67980206 PRISM+tricks=prism_voi_67980302 Recent-6+tricks=prism_voi_67980205 Recent-6=recent6_67980202}"
PY="${PYTHON_BIN:-${CONDA_ENV_PATH:-$REPO_ROOT/.conda/envs/stream35}/bin/python}"
S=reports/progressive_arbitration/streambench_v03
J=reports/streambench_judging
JUDGE_MODEL="${JUDGE_MODEL:-$(ls -d "$HF_HOME"/hub/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/* | head -1)}"
FULL=() CUT=()
for pair in $RUNS; do  # Everything is checked before the first judge starts.
  label=${pair%%=*} run=${pair#*=}
  for f in "$S/$run/streambench_v0_3_smoke_results.json" "$J/$run/summary.json" "$J/$run/judge/judged.json"; do
    [[ -f "$f" ]] || { echo "missing $f" >&2; exit 2; }
  done
  FULL+=("$label=$J/$run") CUT+=("$label=$J/first_sentence_$run")
done
[[ "${1:-}" != --check ]] || { echo "all inputs found; judge $JUDGE_MODEL"; exit 0; }
export TMPDIR="/tmp/$USER/sb_first_sentence_${SLURM_JOB_ID:-local}"
mkdir -p "$TMPDIR" logs
for pair in $RUNS; do
  run=${pair#*=} out=$J/first_sentence_${pair#*=}
  if [[ -f "$out/summary.json" ]]; then echo "$out is already judged"; continue; fi
  rm -rf "$out"  # Ours only: a part of this check that stopped before its summary.
  "$PY" main_experiments/tools/first_sentence.py cut --run "$S/$run" --out "$J/answers/first_sentence_$run.json"
  bash main_experiments/minicpm_v46/streambench_v03/submit_author_judge_amd.sh \
    --results "$J/answers/first_sentence_$run.json" --method prism --source "$REPO_ROOT/.cache/streamchat_judge" \
    --judge-model "$JUDGE_MODEL" --output-dir "$out" --allow-inference-errors
done
"$PY" main_experiments/tools/first_sentence.py report --full "${FULL[@]}" --cut "${CUT[@]}" | tee "$J/first_sentence_report.md"
