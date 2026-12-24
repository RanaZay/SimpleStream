#!/bin/bash
# The authors' OASIS code (github.com/Solus-sano/OASIS at dbd342c), run as released on Qwen3-VL-8B-Instruct: their
# eval.py, config defaults, prompts, question files (metadata/) and scorer. The only changes are the AMD ones printed by
# run_official.py (sdpa instead of FlashAttention-2, ROCm patch-layer fix) and a PyTorch built for ROCm.
#   bash main_experiments/tools/oasis_official/oasis_official.sh setup            # clone, environment, links, checks
#   bash main_experiments/tools/oasis_official/oasis_official.sh submit ovo        # or streamingbench; re-run = resume
#   bash main_experiments/tools/oasis_official/oasis_official.sh score  ovo        # their accuracy, all shards together
# The question file is split into SHARDS parts by video (their streams stay whole), one GPU each; nothing in the
# questions or answers changes. Their eval.py resumes by video index from its own output file.
set -euo pipefail
cd "$(dirname "$0")/../../.."
R=$PWD
COMMIT=dbd342c
REPO=$R/third_party/OASIS
VENV=$R/third_party/oasis_venv
DS=$REPO/datasets
OUT=$R/reports/oasis_official
SHARDS=${SHARDS:-4}
OVO_VIDEOS=${OVO_VIDEOS:-$R/data/ovo_bench/chunked_videos}
SB_VIDEOS=${SB_VIDEOS:-$R/data/streamingbench/videos}
SB_QUESTIONS=${SB_QUESTIONS:-$R/data/streamingbench/questions_real.json}
for BASEPY in "${BASEPY:-}" ~/miniconda3/envs/stream35/bin/python $R/.conda/envs/stream35/bin/python; do
  [[ -n $BASEPY && -x $BASEPY ]] && break
done
meta() { case $1 in ovo) echo metadata/eval_ovo_bench.json ;;
                    streamingbench) echo metadata/StreamingBench/Real_Time_Visual_Understanding.json ;;
                    *) echo "benchmark: ovo or streamingbench" >&2; exit 2 ;; esac; }
snapshot() { ls -d $R/.hf_home/hub/models--Qwen--$1/snapshots/* 2>/dev/null | head -1; }

videos() {
  "$VENV/bin/python" "$R/main_experiments/tools/oasis_official/link_streamingbench.py" "$REPO/$(meta streamingbench)" \
    "$SB_QUESTIONS" "$SB_VIDEOS" "$DS"
  # Their eval.py silently skips missing videos, which would score fewer questions: every video must exist.
  for b in ovo streamingbench; do
    "$VENV/bin/python" - "$REPO/$(meta $b)" "$DS" "$b" <<'EOF'
import json, os, sys
items = json.load(open(sys.argv[1]))
missing = [i['info']['video_path'] for i in items if not os.path.exists(os.path.join(sys.argv[2], i['info']['video_path']))]
n = sum(len(i['breakpoint']) for i in items)
print(f"{sys.argv[3]}: {len(items)} videos, {n} questions, {len(missing)} videos missing" + (f"; first: {missing[:3]}" if missing else ''))
EOF
  done
}

case ${1:?setup, videos, submit or score} in
setup)
  mkdir -p third_party
  [[ -d $REPO/.git ]] || git clone -q https://github.com/Solus-sano/OASIS "$REPO"
  git -C "$REPO" fetch -q origin && git -C "$REPO" checkout -q $COMMIT
  echo "OASIS at $(git -C "$REPO" rev-parse --short HEAD); local edits: $(git -C "$REPO" status --porcelain | grep -v '^?? \(datasets\|models\)' | wc -l)"
  # Their pins on top of our ROCm PyTorch (their CUDA 12.1 build cannot run on these GPUs).
  echo "environment: $VENV (from $BASEPY, keeps its ROCm PyTorch)"
  [[ -x $VENV/bin/python ]] || "$BASEPY" -m venv --system-site-packages "$VENV"
  "$VENV/bin/python" -c "import torch; assert torch.version.hip, 'base PyTorch is not a ROCm build'; print('base torch', torch.__version__, 'hip', torch.version.hip)"
  "$VENV/bin/pip" install --progress-bar off "transformers==4.57.6" "accelerate==1.10.1" "qwen-vl-utils[decord]" opencv-python pydantic sentence-transformers 2>&1 | grep -E "^(Collecting|Successfully|ERROR)" || true
  "$VENV/bin/python" -c "import torch; assert torch.version.hip, 'pip replaced the ROCm PyTorch'"
  mkdir -p "$DS/OVO-Bench" "$DS/StreamingBench" "$REPO/models"
  ln -sfn "$OVO_VIDEOS" "$DS/OVO-Bench/chunked_videos"
  for m in Qwen3-VL-8B-Instruct Qwen3-Embedding-0.6B; do
    s=$(snapshot $m); [[ -n $s ]] || { echo "missing model $m under .hf_home/hub" >&2; exit 1; }
    ln -sfn "$s" "$REPO/models/$m"
  done
  "$VENV/bin/python" -c "import torch, transformers, sentence_transformers, qwen_vl_utils; print('torch', torch.__version__, 'hip', torch.version.hip, '| transformers', transformers.__version__)"
  videos ;;
videos)  # only the video links and the check, without the installs
  videos ;;
submit)
  b=${2:?ovo or streamingbench}; m=$(meta $b); mkdir -p "$OUT/$b" logs
  "$VENV/bin/python" - "$REPO/$m" "$OUT/$b" "$SHARDS" <<'EOF'
import json, sys
items, out, k = json.load(open(sys.argv[1])), sys.argv[2], int(sys.argv[3])
for s in range(k):  # contiguous blocks of videos, balanced by question count
    part = [it for i, it in enumerate(items) if i * k // len(items) == s]
    json.dump(part, open(f'{out}/shard{s}.json', 'w'))
    print(f'shard {s}: {len(part)} videos, {sum(len(i["breakpoint"]) for i in part)} questions')
EOF
  sbatch --parsable --job-name=oasis_official_$b --partition=faculty --qos=${QOS:-gtqos} --nodes=1 --gres=gpu:$SHARDS \
    --cpus-per-task=32 --mem=360G --time=${TIME:-24:00:00} --output=logs/%x-%j.out --wrap "
    export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
    for s in \$(seq 0 $((SHARDS - 1))); do
      HIP_VISIBLE_DEVICES=\$s CUDA_VISIBLE_DEVICES=\$s $VENV/bin/python $R/main_experiments/tools/oasis_official/run_official.py \
        --oasis $REPO -- --metadata $OUT/$b/shard\$s.json --dataset_root $DS --output_dir $OUT/$b/shard\$s \
        > $OUT/$b/shard\$s.log 2>&1 &
    done
    wait" ;;
score)
  b=${2:?ovo or streamingbench}
  "$VENV/bin/python" - "$OUT/$b" "$REPO/$(meta $b)" <<'EOF'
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
*) echo "setup, videos, submit or score" >&2; exit 2 ;;
esac
