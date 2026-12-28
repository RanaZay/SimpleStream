#!/bin/bash
# Queue the competitor runs on one backbone: each method on OVO-Bench, StreamingBench and StreamBench (judged).
#   bash main_experiments/tools/queue_competitors.sh Qwen/Qwen3.5-0.8B                 # recent6 streamscout wrws oasis
#   bash main_experiments/tools/queue_competitors.sh Qwen/Qwen3-VL-8B-Instruct uniform # the papers' uniform baseline
# Methods: recent6 (newest 6 frames), prism (PRISM frames only, lambda 0), prism_fast (lambda 0.1), prism_extra (prism + recorded second steps), streamscout (zero-shot cascade), wrws, oasis (paper setting), uniform (0.5 fps over
# the whole stream, at most 64 frames), recent16 (newest 16 frames), prism_tricks (PRISM + EfficientStream's captions,
# ranking and high-resolution newest frame, whole-stream memory). StreamScout, WRWS and uniform search the whole stream. StreamBench uses
# one-sentence answers for every method and runs on 4 GPUs in shards. Every job is appended to reports/competitor_jobs.tsv.
# STYLE=short asks every method on StreamBench for at most 25 words (default: sentence).
# BENCHES limits the benchmarks (e.g. BENCHES="ovo streamingbench" on an account without the StreamBench judge model);
# JUDGE=0 only writes the StreamBench answers (account without the judge model); judge them elsewhere with judge_partial_amd.sh.
# TIME sets the time limit of OVO-Bench and StreamingBench runs (default 12:00:00).
# QOS picks the Slurm QOS (default gtqos).
set -euo pipefail
cd "$(dirname "$0")/../.."
R=$PWD
MODEL="${1:?usage: queue_competitors.sh <hf model id> [methods...]}"; shift
METHODS="${*:-recent6 streamscout wrws oasis}"
TAG=$(basename "$MODEL" | tr 'A-Z.' 'a-z_' | sed 's/-instruct//')
EMB=$(ls -d "$R"/.hf_home/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots/* | head -1)
BASE="ALL,QA_MODEL=$MODEL,NUM_PROCESSES=4,PROGRESSIVE_ARBITRATION_TMP_ROOT=/tmp/$USER,PYTHONPATH=$R/.pydeps/mobileclip,MINICPM_PSM_CLIP_MODEL=open_clip:MobileCLIP-S2:datacompdr,OASIS_EMBEDDING_MODEL=$EMB"
WHOLE="PRISM_VOI_REACH=100000,PRISM_VOI_HORIZON=100000,PRISM_VOI_MIN_GAP=0"
SB="STREAMBENCH_SHARDS=4,STREAMBENCH_ANSWER_STYLE=${STYLE:-sentence}"
BENCHES="${BENCHES:-ovo streamingbench streambench}"
QOS="${QOS:-gtqos}"
GPU4="--qos=$QOS --gres=gpu:4 --cpus-per-task=32 --mem=200G"
M=main_experiments/minicpm_v46
log() { printf '%s\t%s\t%s\t%s\n' "$MODEL" "$1" "$2" "$3" | tee -a reports/competitor_jobs.tsv; }
for method in $METHODS; do
  case $method in
    recent6) vars="PRISM_BASELINE=1" ;;
    recent16) vars="PRISM_BASELINE=1,PA_RECENT_FRAMES=16" ;;
    prism_tricks) vars="PRISM_VOI_LAM=0,$WHOLE,PRISM_VOI_RANKING=es,PRISM_VOI_CAPTIONS=1,PRISM_VOI_HIRES=1" ;;
    streamscout|wrws|uniform) vars="PRISM_VOI_METHOD=$method,$WHOLE" ;;
    oasis) vars="PRISM_OASIS=paper" ;;
    prism) vars="PRISM_VOI_LAM=0" ;;  # PRISM-VoI, frames only (30 s reach, MobileCLIP), the final method
    prism_fast) vars="PRISM_VOI_LAM=0.1" ;;  # the same with lambda 0.1, the fast setting
    prism_extra) vars="PRISM_VOI_LAM=0,PRISM_VOI_EXTRA=1" ;;  # prism, and what stronger second steps would answer (extra_replay.py)
    prism_stack) vars="PRISM_VOI_LAM=0,PRISM_VOI_EXTRA=1,PRISM_VOI_EXTRA_STEPS=wide_think+wide_voi_think+wide_far_think+wide16_think" ;;  # PRISM on top of the 16-frame second step
    *) echo "unknown method $method" >&2; exit 2 ;;
  esac
  for bench in ovo streamingbench; do
    [[ " $BENCHES " == *" $bench "* ]] || continue
    case $method in
      recent6|recent16) launcher=$M/$bench/submit_progressive_arbitration_exact_recent_amd.sh ;;
      oasis) launcher=$M/$bench/submit_oasis_paper_amd.sh ;;
      *) launcher=$M/$bench/submit_prism_voi_amd.sh ;;
    esac
    id=$(sbatch --parsable $GPU4 --time=${TIME:-12:00:00} --job-name="c_${TAG}_${method}_${bench}" --export="$BASE,$vars" "$launcher")
    log "$method" "$bench" "$id"
  done
  [[ " $BENCHES " == *" streambench "* ]] || continue
  if [[ ${JUDGE:-1} == 0 ]]; then
    [[ $method != oasis ]] || { echo "JUDGE=0 does not cover oasis" >&2; exit 2; }
    launcher=$M/streambench_v03/submit_prism_voi_amd.sh
    [[ $method != recent6 && $method != recent16 ]] || launcher=$M/streambench_v03/submit_progressive_arbitration_exact_recent_amd.sh
    id=$(sbatch --parsable $GPU4 --time=12:00:00 --job-name="c_${TAG}_${method}_streambench${STYLE:+_$STYLE}" \
         --export="$BASE,$vars,$SB" $launcher)
    log "$method" "streambench${STYLE:+_$STYLE}" "$id (not judged)"
    continue
  fi
  [[ $method != recent16 ]] || { echo "recent16 on streambench needs JUDGE=0" >&2; exit 2; }
  case $method in
    recent6)
      id=$(sbatch --parsable $GPU4 --time=08:00:00 --job-name="c_${TAG}_${method}_streambench" \
           --export="$BASE,$vars,$SB" $M/streambench_v03/submit_progressive_arbitration_exact_recent_amd.sh)
      judge=$(sbatch --parsable --qos=$QOS --dependency=afterany:$id --job-name="c_${TAG}_${method}_judge" \
              --export="ALL,JUDGE_OUT=reports/streambench_judging/recent6_$id" \
              $M/streambench_v03/judge_partial_amd.sh "reports/progressive_arbitration/streambench_v03/recent6_$id" prism)
      log "$method" streambench "$id (judge $judge)" ;;
    oasis)
      id=$(sbatch --parsable $GPU4 --time=10:00:00 --job-name="c_${TAG}_${method}_streambench" \
           --export="$BASE,$vars,$SB" $M/streambench_v03/submit_oasis_paper_judged_amd.sh)
      log "$method" streambench "$id" ;;
    *)
      id=$(sbatch --parsable $GPU4 --time=10:00:00 --job-name="c_${TAG}_${method}_streambench" \
           --export="$BASE,$vars,$SB" $M/streambench_v03/submit_prism_voi_judged_amd.sh)
      log "$method" streambench "$id" ;;
  esac
done
