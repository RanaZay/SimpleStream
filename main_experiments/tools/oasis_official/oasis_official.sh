#!/bin/bash
# The authors' OASIS code (github.com/Solus-sano/OASIS at dbd342c), run as released on Qwen3-VL-8B-Instruct: their
# eval.py, config defaults, prompts, question files (metadata/) and scorer. The only changes are the AMD ones printed by
# run_official.py (sdpa instead of FlashAttention-2, ROCm patch-layer fix) and a PyTorch built for ROCm.
#   bash main_experiments/tools/oasis_official/oasis_official.sh setup            # clone, environment, links, checks
#   bash main_experiments/tools/oasis_official/oasis_official.sh submit ovo        # or streamingbench; re-run = resume
#   bash main_experiments/tools/oasis_official/oasis_official.sh score  ovo        # their accuracy, all shards together
# Other backbones (the authors released Qwen3-VL-8B only): set MODEL, e.g. MODEL=Qwen/Qwen3.5-4B, with every step. The
# OASIS files stay unedited; run_official.py --backbone swaps the model (see there). Benchmark `streambench` is judged by
# our StreamBench judge, because their code does not score open-ended answers. `run` is `submit` inside a held node.
# PARTS=2 submits two jobs that share the videos (8 parts, 4 GPUs each); not for streambench, which is judged at the end.
# ONLY_PART=1 (with PARTS=2) resumes just the second one.
# A shard that crashes is started again (up to 3 times, the last on the next GPU) and continues after its last video.
# LIMIT=1 runs only the first video of each shard into a separate *_smoke folder (another folder ending: SUFFIX=_timing).
#   bash main_experiments/tools/oasis_official/oasis_official.sh latency ovo     # mean seconds per answer, all shards
# The question file is split into SHARDS parts by video (their streams stay whole), one GPU each; nothing in the
# questions or answers changes. Their eval.py resumes by video index from its own output file.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONNOUSERSITE=1  # in setup too: pip must not count packages in ~/.local, which the GPU jobs do not see
R=$PWD
COMMIT=dbd342c
REPO=$R/third_party/OASIS
MODEL=${MODEL:-Qwen/Qwen3-VL-8B-Instruct}
case $MODEL in
  Qwen/Qwen3-VL-8B-Instruct) BACKBONE=qwen3-vl; VENV=$R/third_party/oasis_venv; TAG= ;;
  Qwen/Qwen3.5-*) BACKBONE=qwen3.5; VENV=$R/third_party/oasis_venv_hf; TAG=_$(basename "$MODEL" | tr 'A-Z.' 'a-z_') ;;
  openbmb/MiniCPM-V-4*) BACKBONE=minicpm; VENV=$R/third_party/oasis_venv_hf; TAG=_minicpm ;;
  *) echo "MODEL $MODEL is not supported" >&2; exit 2 ;;
esac
DS=$REPO/datasets
OUT=$R/reports/oasis_official
GPUS=4 PARTS=${PARTS:-1} PART=${PART:-0}
SHARDS=$((GPUS * PARTS))
[[ -z ${LIMIT:-} ]] || TAG+=${SUFFIX:-_smoke}
SELF=main_experiments/tools/oasis_official/oasis_official.sh
STREAMBENCH_VIDEOS=${STREAMBENCH_VIDEOS:-$R/data/streambench_v0_3}
OVO_VIDEOS=${OVO_VIDEOS:-$R/data/ovo_bench/chunked_videos}
SB_VIDEOS=${SB_VIDEOS:-$R/data/streamingbench/videos}
SB_QUESTIONS=${SB_QUESTIONS:-$R/data/streamingbench/questions_real.json}
for BASEPY in "${BASEPY:-}" ~/miniconda3/envs/stream35/bin/python $R/.conda/envs/stream35/bin/python; do
  [[ -n $BASEPY && -x $BASEPY ]] && break
done
meta() { case $1 in ovo) echo metadata/eval_ovo_bench.json ;;
                    streamingbench) echo metadata/StreamingBench/Real_Time_Visual_Understanding.json ;;
                    streambench) echo metadata/eval_streambench.json ;;
                    *) echo "benchmark: ovo, streamingbench or streambench" >&2; exit 2 ;; esac; }
snapshot() { ls -d $R/.hf_home/hub/models--${1//\//--}/snapshots/* 2>/dev/null | head -1; }

videos() {
  "$VENV/bin/python" "$R/main_experiments/tools/oasis_official/link_streamingbench.py" "$REPO/$(meta streamingbench)" \
    "$SB_QUESTIONS" "$SB_VIDEOS" "$DS"
  local benches="ovo streamingbench"
  if [[ -d $STREAMBENCH_VIDEOS ]]; then
    "$VENV/bin/python" "$R/main_experiments/tools/oasis_official/streambench.py" link "$REPO/$(meta streambench)" "$STREAMBENCH_VIDEOS" "$DS"
    benches+=" streambench"
  else echo "streambench: no $STREAMBENCH_VIDEOS on this account, skipped"; fi
  # Their eval.py silently skips missing videos, which would score fewer questions: every video must exist.
  for b in $benches; do
    "$VENV/bin/python" - "$REPO/$(meta $b)" "$DS" "$b" <<'EOF'
import json, os, sys
items = json.load(open(sys.argv[1]))
missing = [i['info']['video_path'] for i in items if not os.path.exists(os.path.join(sys.argv[2], i['info']['video_path']))]
n = sum(len(i['breakpoint']) for i in items)
print(f"{sys.argv[3]}: {len(items)} videos, {n} questions, {len(missing)} videos missing" + (f"; first: {missing[:3]}" if missing else ''))
EOF
  done
}

case ${1:?setup, videos, submit, run, score or latency} in
setup)
  mkdir -p third_party
  [[ -d $REPO/.git ]] || git clone -q https://github.com/Solus-sano/OASIS "$REPO"
  git -C "$REPO" fetch -q origin && git -C "$REPO" checkout -q $COMMIT
  echo "OASIS at $(git -C "$REPO" rev-parse --short HEAD); local edits: $(git -C "$REPO" status --porcelain | grep -v '^?? \(datasets\|models\)' | wc -l)"
  # Their pins on top of our ROCm PyTorch (their CUDA 12.1 build cannot run on these GPUs).
  echo "environment: $VENV (from $BASEPY, keeps its ROCm PyTorch)"
  [[ -x $VENV/bin/python ]] || "$BASEPY" -m venv --system-site-packages "$VENV"
  "$VENV/bin/python" -c "import torch; assert torch.version.hip, 'base PyTorch is not a ROCm build'; print('base torch', torch.__version__, 'hip', torch.version.hip)"
  if [[ $BACKBONE == qwen3-vl ]]; then pins=("transformers==4.57.6" "accelerate==1.10.1")
  else  # Qwen3.5 and MiniCPM-V 4.6 need the newer transformers of our own runs; keep exactly that version.
    pins=("transformers==$("$BASEPY" -c 'import transformers; print(transformers.__version__)' 2>/dev/null)" accelerate)
  fi
  "$VENV/bin/pip" install --progress-bar off "${pins[@]}" "qwen-vl-utils[decord]" opencv-python pydantic sentence-transformers 2>&1 | grep -E "^(Collecting|Successfully|ERROR)" || true
  "$VENV/bin/python" -c "import torch; assert torch.version.hip, 'pip replaced the ROCm PyTorch'"
  mkdir -p "$DS/OVO-Bench" "$DS/StreamingBench" "$REPO/models"
  ln -sfn "$OVO_VIDEOS" "$DS/OVO-Bench/chunked_videos"
  for m in ${MODELS:-$MODEL} Qwen/Qwen3-Embedding-0.6B; do
    s=$(snapshot "$m"); [[ -n $s ]] || { echo "missing model $m under .hf_home/hub" >&2; exit 1; }
    ln -sfn "$s" "$REPO/models/$(basename "$m")"
  done
  "$VENV/bin/python" -c "import torch, transformers, sentence_transformers, qwen_vl_utils, scipy, cv2, decord, pydantic; from transformers import AutoProcessor, GenerationMixin, Qwen3VLForConditionalGeneration; print('torch', torch.__version__, 'hip', torch.version.hip, '| transformers', transformers.__version__)"
  videos ;;
videos)  # only the video links and the check, without the installs
  videos ;;
submit)
  b=${2:?ovo, streamingbench or streambench}; meta $b > /dev/null; mkdir -p logs
  [[ $b != streambench || $PARTS == 1 ]] || { echo "streambench: PARTS=1 only" >&2; exit 2; }
  for part in ${ONLY_PART:-$(seq 0 $((PARTS - 1)))}; do sbatch --parsable --job-name=oasis_official_$b$TAG --partition=faculty --qos=${QOS:-gtqos} --nodes=1 --gres=gpu:$GPUS \
    --cpus-per-task=32 --mem=360G --time=${TIME:-24:00:00} --output=logs/%x-%j.out --export=ALL,MODEL="$MODEL",PARTS=$PARTS,PART=$part \
    --wrap "cd $R && bash $SELF run $b"; done ;;
run)  # inside a GPU job
  b=${2:?ovo, streamingbench or streambench}; m=$(meta $b); D=$OUT/$b$TAG; mkdir -p "$D"
  export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HOME=$R/.hf_home
  # transformers 5 reads weights with several threads; all our launchers turn that off on this cluster.
  export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1 HF_DEACTIVATE_ASYNC_LOAD=1
  echo "RESULT_DIR=$D"; echo "model $MODEL, $("$VENV/bin/python" -c 'import transformers; print("transformers", transformers.__version__)')"
  "$VENV/bin/python" - "$REPO/$m" "$D" "$SHARDS" "${LIMIT:-0}" "$PART" "$GPUS" <<'EOF'
import json, sys
items, out, k, limit = json.load(open(sys.argv[1])), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
part_no, gpus = int(sys.argv[5]), int(sys.argv[6])
for s in range(part_no * gpus, (part_no + 1) * gpus):  # contiguous blocks of videos
    part = [it for i, it in enumerate(items) if i * k // len(items) == s]
    part = part[:limit] if limit else part
    json.dump(part, open(f'{out}/shard{s}.json', 'w'))
    print(f'shard {s}: {len(part)} videos, {sum(len(i["breakpoint"]) for i in part)} questions')
EOF
  export PYTHONFAULTHANDLER=1  # a segmentation fault leaves its stack in the shard log
  run_shard() {  # shard gpu
    local s=$1 g=$2 try code
    : > "$D/shard$s.log"
    sleep $((g * ${STAGGER:-20}))  # one model load after the other
    for try in 1 2 3; do
      (( try < 3 )) || g=$(((g + 1) % GPUS))
      code=0
      HIP_VISIBLE_DEVICES=$g CUDA_VISIBLE_DEVICES=$g "$VENV/bin/python" main_experiments/tools/oasis_official/run_official.py \
        --oasis "$REPO" --backbone $BACKBONE -- --metadata "$D/shard$s.json" --dataset_root "$DS" --output_dir "$D/shard$s" \
        --mllm_path "$REPO/models/$(basename "$MODEL")" >> "$D/shard$s.log" 2>&1 || code=$?
      (( code )) || return 0
      echo "shard $s, try $try on GPU $g of $(hostname): exit code $code"
      sleep ${STAGGER:-20}
    done
    return 1
  }
  pids=()
  for g in $(seq 0 $((GPUS - 1))); do
    run_shard $((PART * GPUS + g)) $g &
    pids+=($!)
  done
  failed=0; for p in "${pids[@]}"; do wait $p || failed=1; done
  if (( failed )); then
    echo "a shard failed:"; grep -ahE "Error" "$D"/shard?.log | sort | uniq -c | sort -rn | head -5 | cut -c1-250 || true; exit 1
  fi
  if [[ $b != streambench ]]; then bash $SELF score $b
  elif [[ -z ${LIMIT:-} ]]; then
    "$VENV/bin/python" main_experiments/tools/oasis_official/streambench.py export "$REPO/$m" "$D" "$D/judge_input"
    if [[ -z $(snapshot meta-llama/Meta-Llama-3-8B-Instruct) ]]; then
      echo "no judge model on this account: judge $D/judge_input on the other one"; exit 0
    fi
    REPO_ROOT=$R HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 JUDGE_OUT=reports/streambench_judging/oasis_official$TAG \
      bash main_experiments/minicpm_v46/streambench_v03/judge_partial_amd.sh "$D/judge_input" prism
  fi ;;
score)
  b=${2:?ovo or streamingbench}
  "$VENV/bin/python" - "$OUT/$b$TAG" "$REPO/$(meta $b)" <<'EOF'
import collections, glob, json, sys
expected = sum(len(i['breakpoint']) for i in json.load(open(sys.argv[2])))
total = correct = errors = 0
tasks = collections.defaultdict(lambda: [0, 0])
for path in sorted(glob.glob(f'{sys.argv[1]}/shard*/*_output.json')):
    for item in json.load(open(path))['results']:
        for bp in item['breakpoint']:
            errors += 'error' in bp
            if 'correct' in bp:  # their judge_answer: exact match of the <answer> letter
                t = tasks[bp.get('task', bp.get('class', 'unknown'))]
                t[0] += 1; t[1] += bool(bp['correct'])
                total += 1; correct += bool(bp['correct'])
print(f'{total} of {expected} questions scored ({errors} errors); their accuracy (correct / scored): '
      f'{100 * correct / max(total, 1):.2f}' + ('' if total == expected else '  [incomplete]'))
for name, (n, c) in sorted(tasks.items()):
    print(f'  {name}: {c}/{n} = {100 * c / n:.2f}')
EOF
  ;;
latency)
  b=${2:?ovo, streamingbench or streambench}
  python3 - "$OUT/$b$TAG" <<'EOF'
import glob, json, sys
rows = [json.loads(l) for p in glob.glob(f'{sys.argv[1]}/shard*/latency.jsonl') for l in open(p) if l.strip()]
if not rows:
    raise SystemExit(f'{sys.argv[1]}: no timing stored')
mean = lambda k: sum(r[k] for r in rows) / len(rows)
print(f"{sys.argv[1]}: {len(rows)} answers, {mean('answer_s'):.1f} s per answer, {mean('upkeep_s'):.1f} s of memory upkeep per question")
EOF
  ;;
*) echo "setup, videos, submit, run, score or latency" >&2; exit 2 ;;
esac
