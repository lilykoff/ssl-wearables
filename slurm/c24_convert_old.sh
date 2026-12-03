#!/usr/bin/env bash
#SBATCH --job-name=c24-conv
#SBATCH --partition=standard
#SBATCH --account=koffman_lab
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=eofiles/%x_%j.out
#SBATCH --error=eofiles/%x_%j.err
# Convert the OLD 100 Hz / 10 s Capture-24 arrays to the 30 Hz layout (w10 + w30).
# Submit from the repo root after `mkdir -p eofiles`:
#   SRC=/path/to/capture24_100hz_w10_o0 sbatch slurm/c24_convert_old.sh

set -euo pipefail
module purge
module load gcc/14.2.0
module load python/3.13.11
source "${PYVENV:-$HOME/envs/ssl_wearables}/bin/activate"

REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
SRC="${SRC:?set SRC to the folder containing X.npy, Y.npy, pid.npy, time.npy}"
OUT_DIR="${OUT_DIR:-${REPO}/data/capture24_30hz}"

cd "${REPO}"
python data_parsing/convert_old_capture24.py --src "${SRC}" --out_dir "${OUT_DIR}" --label_name Walmsley2020
