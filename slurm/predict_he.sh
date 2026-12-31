#!/bin/bash
# Regions on every H&E slide, one job per slide: task i = line i of slides.txt. All commands: README.md, "On a SLURM cluster".
#   sbatch --array=1-<slides>%4 predict_he.sh      (options for predict_he.py at the end)
# Send it from a folder with slides.txt and logs/. Without logs/ the job fails without a message.
#SBATCH --job-name=predict_he
#SBATCH --partition=gpu-single
#SBATCH --gres=gpu:1,gpumem_per_gpu:40GB
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out

# Settings. Relative paths count from the folder the job is sent from.
CODE="../he-compartment-prediction"  # the clone of the repository
WEIGHTS="$CODE/weights"
RESULTS="../he_predictions"          # is created if it is missing
IMAGE="docker://ghcr.io/lukashats/he-compartment-prediction:0.1.0-rc1-cuda"  # or the path of a .sif file

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
stop() { echo "$1"; exit 1; }
[ -f slides.txt ] || stop "no slides.txt in $PWD"
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID:?is not set, submit with --array}p" slides.txt)
[ -n "$LINE" ] || stop "line $SLURM_ARRAY_TASK_ID of slides.txt is empty or not there"
[ -f "$LINE" ] || stop "slide not found: $LINE"
SLIDE=$(realpath "$LINE")  # the container only sees the folder of the file itself, not that of a link to it
NAME=$(basename "$SLIDE")
[ "$NAME" = "$(basename "$LINE")" ] || stop "$LINE is a link to a file with another name, and the results get their name from the file. Put $SLIDE into slides.txt"
[ -f "$CODE/pipeline/predict_he.py" ] || stop "no clone of the repository in $CODE (from $PWD)"
[ -d "$WEIGHTS" ] || stop "no weights folder $WEIGHTS (from $PWD)"
[[ $IMAGE == *://* || -f $IMAGE ]] || stop "image not found: $IMAGE (from $PWD)"
echo "$NAME on $(hostname), $(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=name,memory.total --format=csv,noheader)"
if [ -f "$RESULTS/${NAME%.*}_summary.json" ] && [ $# -eq 0 ]; then echo "already done"; exit 0; fi
mkdir -p "$RESULTS"

GPU_LOG=logs/gpu_memory_$SLURM_JOB_ID.txt  # every task has its own job id
while nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits; do sleep 10; done > "$GPU_LOG" &
set +e  # from here on only the prediction decides the exit code
singularity exec --nv --cleanenv --no-home --env "HF_HUB_OFFLINE=1,CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" --pwd /code \
    --bind "$(realpath "$CODE")/pipeline:/code:ro" --bind "$(realpath "$WEIGHTS"):/weights:ro" --bind "$(dirname "$SLIDE"):/slides:ro" --bind "$(realpath "$RESULTS"):/out" \
    "$IMAGE" python predict_he.py "/slides/$NAME" --out /out --weights /weights "$@" --device cuda
STATUS=$?
kill $!; wait $! 2> /dev/null
echo "exit code $STATUS, highest GPU memory $(sort -n "$GPU_LOG" | tail -n 1) MiB, highest memory $(sstat --noheader --format=MaxRSS --jobs="$SLURM_JOB_ID.batch")"
rm "$GPU_LOG"
exit $STATUS
