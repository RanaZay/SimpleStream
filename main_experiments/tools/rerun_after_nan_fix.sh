#!/bin/bash
# Rerun every OVO-Bench / StreamingBench run that had invalid (NaN) replies. nan_fix_check.sh goes first and all reruns
# wait for it (afterok), so none starts unless the fix works. The four OASIS runs, the slowest, go to the held nodes'
# task list (gpu_worker.sh, 3 days) once the check passes. Run it once.
#   bash main_experiments/tools/rerun_after_nan_fix.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p reports/worker
CHECK=$(sbatch --parsable main_experiments/tools/nan_fix_check.sh)
echo "fix check: $CHECK (logs/nan_fix_check-$CHECK.out)"
WAIT="--dependency=afterok:$CHECK --kill-on-invalid-dep=yes"
R=$PWD M=main_experiments/minicpm_v46
EMB=$(ls -d "$R"/.hf_home/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots/* | head -1)
BASE="ALL,NUM_PROCESSES=4,PROGRESSIVE_ARBITRATION_TMP_ROOT=/tmp/$USER,PYTHONPATH=$R/.pydeps/mobileclip,MINICPM_PSM_CLIP_MODEL=open_clip:MobileCLIP-S2:datacompdr"
WHOLE="PRISM_VOI_REACH=100000,PRISM_VOI_HORIZON=100000,PRISM_VOI_MIN_GAP=0"
GATE="$WHOLE,PRISM_VOI_LAM=0,PRISM_VOI_RANKING=es,PRISM_VOI_CAPTIONS=1,PRISM_VOI_HIRES=1,PRISM_VOI_CAPTION_TOPK=5,PRISM_VOI_CAPTION_NOTE=1,PRISM_VOI_CAPTION_GATE=1"
submit() {  # model method benchmark variables launcher
  local tag id
  tag=$(basename "$1" | tr 'A-Z.' 'a-z_' | sed 's/-instruct//')
  id=$(sbatch --parsable $WAIT --qos=gtqos --gres=gpu:4 --cpus-per-task=32 \
       --mem=200G --time=24:00:00 --job-name="f_${tag}_$2_$3" --export="$BASE,QA_MODEL=$1,$4" "$M/$3/$5")
  printf '%s\t%s-fixed\t%s\t%s\n' "$1" "$2" "$3" "$id" | tee -a reports/competitor_jobs.tsv
}
BIG=Qwen/Qwen3.5-4B SMALL=Qwen/Qwen3.5-0.8B
for b in ovo streamingbench; do submit $BIG prism $b PRISM_VOI_LAM=0 submit_prism_voi_amd.sh; done
submit $SMALL prism ovo PRISM_VOI_LAM=0 submit_prism_voi_amd.sh  # its StreamingBench run had no invalid reply
for m in $BIG $SMALL; do for b in ovo streamingbench; do submit $m streamscout $b "PRISM_VOI_METHOD=streamscout,$WHOLE" submit_prism_voi_amd.sh; done; done
for m in $BIG $SMALL; do for b in ovo streamingbench; do submit $m capgate $b "$GATE" submit_prism_voi_amd.sh; done; done
for b in ovo streamingbench; do submit Qwen/Qwen3-VL-8B-Instruct uniform $b "PRISM_VOI_METHOD=uniform,$WHOLE" submit_prism_voi_amd.sh; done
for m in $SMALL $BIG; do for b in ovo streamingbench; do
  echo "oasis_$(basename "$m" | tr 'A-Z.' 'a-z_')_$b|QA_MODEL=$m PRISM_OASIS=paper OASIS_EMBEDDING_MODEL=$EMB|$M/$b/submit_oasis_paper_amd.sh"
done; done > reports/worker/after_check.txt
echo "for the held nodes, once the check passes:"; cut -d'|' -f1 reports/worker/after_check.txt
