#!/usr/bin/env bash
#SBATCH --job-name=c24-prep
#SBATCH --partition=standard
#SBATCH --account=koffman_lab
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=eofiles/%x_%j.out
#SBATCH --error=eofiles/%x_%j.err
# Submit from the repo root after `mkdir -p eofiles`.

set -euo pipefail
# ---- environment (override venv with PYVENV=...) ----
module purge
module load gcc/14.2.0
module load python/3.13.11   # must match the modules used to create the venv
source "${PYVENV:-$HOME/envs/ssl_wearables}/bin/activate"

# ---- paths (defaults assume you submit from the repo root; data/ is git-ignored) ----
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
RAW_DIR="${RAW_DIR:-${REPO}/data/capture24}"            # P001.csv.gz ... + annotation-label-dictionary.csv
OUT_DIR="${OUT_DIR:-${REPO}/data/capture24_30hz}"       # output: <OUT_DIR>/w10 and <OUT_DIR>/w30
# --------------------

cd "${REPO}"
python data_parsing/make_capture24_30hz.py \
  --raw_dir "${RAW_DIR}" \
  --out_dir "${OUT_DIR}" \
  --window_secs 10 30 \
  --workers ${SLURM_CPUS_PER_TASK}
