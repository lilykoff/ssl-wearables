#!/usr/bin/env bash
#SBATCH --job-name=c24-prep
# EDIT for your cluster, e.g.:  #SBATCH --partition=<cpu-partition>
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=eofiles/%x_%j.out
#SBATCH --error=eofiles/%x_%j.err
# Submit from the repo root after `mkdir -p eofiles`.

set -euo pipefail
# ---- environment: edit for your cluster ----
# module load conda
# conda activate ssl_env

# ---- paths (defaults assume you submit from the repo root; data/ is git-ignored) ----
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
RAW_DIR="${RAW_DIR:-${REPO}/data/capture24}"            # P001.csv.gz ... + annotation-label-dictionary.csv
OUT_DIR="${OUT_DIR:-${REPO}/data/capture24_30hz_w10}"   # output
# --------------------

cd "${REPO}"
python data_parsing/make_capture24_30hz.py \
  --raw_dir "${RAW_DIR}" \
  --out_dir "${OUT_DIR}" \
  --workers ${SLURM_CPUS_PER_TASK}
