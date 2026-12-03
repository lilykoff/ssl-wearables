#!/usr/bin/env bash
#SBATCH --job-name=c24-ft
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --partition=gpu
#SBATCH --account=koffman_lab
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=eofiles/%x_%A_%a.out
#SBATCH --error=eofiles/%x_%A_%a.err
# Submit from the repo root after `mkdir -p eofiles`. Examples:
#   WINDOW = 10 or 30 (seconds), LABEL = Walmsley2020 (4 classes) or Willetts2018 (6), MODE = cv or final
#   5-fold CV:     sbatch --array=0-4 --export=ALL,LABEL=Walmsley2020,WINDOW=30,MODE=cv    slurm/c24_finetune.sh
#   final model:   sbatch --array=0   --export=ALL,LABEL=Walmsley2020,WINDOW=30,MODE=final slurm/c24_finetune.sh
#   quick test:                  add EXTRA="--epochs 2 --max_windows 20000" to --export (quote it)

set -euo pipefail
# ---- environment (override venv with PYVENV=...) ----
module purge
module load gcc/14.2.0
module load python/3.13.11   # must match the modules used to create the venv
source "${PYVENV:-$HOME/envs/ssl_wearables}/bin/activate"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}

# ---- paths (defaults assume you submit from the repo root; data/ and runs/ are git-ignored) ----
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
DATA_ROOT="${DATA_ROOT:-${REPO}/data/capture24_30hz}"   # contains w10/ and w30/
RUNS="${RUNS:-${REPO}/runs}"
# --------------------
LABEL=${LABEL:?set LABEL=Walmsley2020|Willetts2018}
WINDOW=${WINDOW:?set WINDOW=10|30}
if [ "${WINDOW}" = "10" ]; then WEIGHTS_FILE=mtl_best.mdl; else WEIGHTS_FILE=mtl_30_best.mdl; fi
MODE=${MODE:-cv}
FOLD=${SLURM_ARRAY_TASK_ID:-0}
EXTRA=${EXTRA:-}

cd "${REPO}"
nvidia-smi
python finetune_capture24.py \
  --data_dir "${DATA_ROOT}/w${WINDOW}" \
  --window_sec "${WINDOW}" \
  --label "${LABEL}" \
  --weights "${REPO}/model_check_point/${WEIGHTS_FILE}" \
  --out_dir "${RUNS}/${LABEL}_w${WINDOW}_${MODE}_fold${FOLD}" \
  --mode "${MODE}" --fold "${FOLD}" --n_folds 5 \
  --gpu 0 ${EXTRA}
