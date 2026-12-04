#!/usr/bin/env bash
#SBATCH --job-name=nhanes-pred
#SBATCH --partition=gpu
#SBATCH --account=koffman_lab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=eofiles/%x_%A_%a.out
#SBATCH --error=eofiles/%x_%A_%a.err
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=koffman@virginia.edu
# Minute-level NHANES predictions. Submit from the repo root, one array task per shard, e.g.
#   sbatch --array=0-19 --export=ALL,RAW_ROOT=../nhanes_80hz/data/csv/pax_g,MODEL_DIR=runs/Walmsley2020_w30_final_fold0,WINDOW=30,OUT_DIR=data/nhanes_pred/walmsley_w30/pax_g,N_TASKS=20 slurm/nhanes_predict.sh
# several models of the same WINDOW in ONE pass over the raw files (saves the read+resample cost): give space-separated lists in quotes,
#   --export=ALL,MODEL_DIR="runs/Walmsley2020_w30_final_fold0 runs/Willetts2018_w30_final_fold0",OUT_DIR="data/nhanes_pred/walmsley_w30/pax_g data/nhanes_pred/willetts_w30/pax_g"
# quick test: add LIMIT=3 to --export and use --array=0

set -euo pipefail
module purge
module load gcc/14.2.0
module load python/3.13.11   # must match the modules used to create the venv
source "${PYVENV:-$HOME/envs/ssl_wearables}/bin/activate"

REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
RAW_ROOT=${RAW_ROOT:?set RAW_ROOT}
MODEL_DIR=${MODEL_DIR:?set MODEL_DIR}
WINDOW=${WINDOW:?set WINDOW=10|30 (must match the model)}
OUT_DIR=${OUT_DIR:?set OUT_DIR}
N_TASKS=${N_TASKS:-1}
LIMIT=${LIMIT:-0}

cd "${REPO}"
python predict_nhanes.py \
  --raw_root "${RAW_ROOT}" --model_dir ${MODEL_DIR} --window_sec "${WINDOW}" --out_dir ${OUT_DIR} \
  --task_id "${SLURM_ARRAY_TASK_ID:-0}" --n_tasks "${N_TASKS}" --limit "${LIMIT}" --gpu 0
