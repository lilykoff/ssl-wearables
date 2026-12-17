#!/usr/bin/env bash
#SBATCH --job-name=nhanes-actinet
#SBATCH --partition=standard
#SBATCH --account=koffman_lab
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=eofiles/%x_%A_%a.out
#SBATCH --error=eofiles/%x_%A_%a.err
# Run actinet (https://actinet.readthedocs.io) on the raw NHANES 80 Hz csv.gz files, one array task per shard.
# actinet has no batch mode, so each task loops over its share of participants. Submit from the repo root:
#
#   sbatch --array=0-199 --export=ALL,RAW_ROOT=../nhanes_80hz/data/csv/pax_g,OUT_ROOT=data/actinet/pax_g,N_TASKS=200 slurm/nhanes_actinet.sh
#
# quick test:   add LIMIT=3 to --export and use --array=0
# both label sets in one go:  CLASSIFIERS="walmsley willetts"   (default: walmsley)
# GPU is not needed (the cost is reading/calibrating the 80 Hz file). To use one anyway: DEVICE=cuda:0 plus --partition=gpu --gres=gpu:1
#
# Environment: actinet lives in its OWN environment (it wants Python 3.9-3.11 and, per its docs, Java 8):
#   conda create -n actinet python=3.10 openjdk pip && conda activate actinet && pip install actinet
# then point ACTINET_VENV at a venv, or edit the activation lines below. Run `actinet --cache-classifier` ONCE on a
# login node first (it downloads the classifier + model; compute nodes may have no internet).

set -uo pipefail
if command -v module >/dev/null 2>&1; then
  module purge
  [ -n "${ACTINET_MODULES:-}" ] && module load ${ACTINET_MODULES}     # e.g. ACTINET_MODULES="gcc/11.4.0 python/3.10.8 jdk/1.8"
fi
if [ -n "${ACTINET_VENV:-}" ]; then source "${ACTINET_VENV}/bin/activate"; fi   # or: conda activate actinet

REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
RAW_ROOT=${RAW_ROOT:?set RAW_ROOT}
OUT_ROOT=${OUT_ROOT:?set OUT_ROOT}
N_TASKS=${N_TASKS:-1}
TASK=${SLURM_ARRAY_TASK_ID:-0}
LIMIT=${LIMIT:-0}
CLASSIFIERS=${CLASSIFIERS:-walmsley}
DEVICE=${DEVICE:-cpu}
EXTRA_ARGS=${EXTRA_ARGS:-}           # e.g. "--no-hmm" (then use a different OUT_ROOT)

cd "${REPO}"
mkdir -p "${OUT_ROOT}"

mapfile -t FILES < <(ls "${RAW_ROOT}"/*.csv.gz | sort | awk -v t="${TASK}" -v n="${N_TASKS}" '(NR-1)%n==t')
if [ "${LIMIT}" -gt 0 ]; then FILES=("${FILES[@]:0:${LIMIT}}"); fi
echo "task ${TASK}/${N_TASKS}: ${#FILES[@]} participants, classifiers: ${CLASSIFIERS}, device: ${DEVICE}"

k=0
for f in "${FILES[@]}"; do
  k=$((k+1))
  id=$(basename "$f"); id=${id%%.*}
  for clf in ${CLASSIFIERS}; do
    out="${OUT_ROOT}/${clf}"
    if [ -s "${out}/${id}/${id}-timeSeries.csv.gz" ]; then continue; fi
    if actinet "$f" -o "${out}" -c "${clf}" -r 80 \
         --csv-txyz HEADER_TIMESTAMP,X,Y,Z --csv-date-format "%Y-%m-%dT%H:%M:%S.%fZ" \
         -d "${DEVICE}" -q ${EXTRA_ARGS}; then
      echo "[${k}/${#FILES[@]}] ${id} ${clf}: ok"
    else
      echo "[${k}/${#FILES[@]}] ${id} ${clf}: FAILED"
      printf '%s\t%s\n' "${id}" "${clf}" >> "${OUT_ROOT}/failed_${TASK}.txt"
    fi
  done
done
