#!/usr/bin/env bash
#SBATCH --job-name=c24-download
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=06:00:00
#SBATCH --output=eofiles/%x_%j.out
# Downloads + unzips Capture-24 (6.4 GB zip, CC BY 4.0, Oxford ORA, doi 10.5287/bodleian:NGx0JOMP5).
#
# Run directly:   bash data_parsing/download_capture24.sh [DEST_DIR]
# or as a job:    mkdir -p eofiles && sbatch data_parsing/download_capture24.sh [DEST_DIR]
#   (use a job if your login nodes limit long downloads; compute nodes need internet access)
#
# DEST_DIR defaults to <repo>/data/capture24 ("data/*" is git-ignored).
# Re-running resumes a partial download and skips steps already done.

set -euo pipefail

URL="https://ora.ox.ac.uk/objects/uuid:99d7c092-d865-4a19-b096-cc16440cd001/files/rpr76f381b"

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then REPO="$SLURM_SUBMIT_DIR"; else REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; fi
DEST="${1:-${REPO}/data/capture24}"
ZIP="${DEST}/capture24.zip"
mkdir -p "${DEST}"
cd "${DEST}"

if [ -f annotation-label-dictionary.csv ] && ls P001.csv.gz >/dev/null 2>&1; then
  echo "Already extracted in ${DEST}; nothing to do."; exit 0
fi

echo "Free space in ${DEST}:"; df -h . | tail -1
echo "Need ~15 GB (zip 6.4 GB + extracted ~7 GB)."

# --- download (resumable); skipped if a complete zip is already in place ---
if [ -f "${ZIP}" ] && unzip -tq "${ZIP}" >/dev/null 2>&1; then
  echo "${ZIP} is already a complete, valid zip; skipping download."
elif command -v wget >/dev/null; then
  wget -c --tries=10 --waitretry=30 -O "${ZIP}" "${URL}"
elif command -v curl >/dev/null; then
  curl -L -C - --retry 10 --retry-delay 30 -o "${ZIP}" "${URL}"
else
  echo "Neither wget nor curl found" >&2; exit 1
fi

# --- verify it is really a zip (a failed download is often an HTML error page) ---
if ! head -c 4 "${ZIP}" | grep -q "PK"; then
  echo "ERROR: ${ZIP} is not a zip file (first bytes: $(head -c 200 "${ZIP}" | tr -d '\0' | head -c 120))." >&2
  echo "The ORA link may have changed or the cluster has no internet. Download capture24.zip in a browser from" >&2
  echo "  https://ora.ox.ac.uk/objects/uuid:99d7c092-d865-4a19-b096-cc16440cd001" >&2
  echo "copy it to ${ZIP} (scp/rsync), and re-run this script." >&2
  rm -f "${ZIP}.bad"; mv "${ZIP}" "${ZIP}.bad"; exit 1
fi
unzip -tq "${ZIP}" >/dev/null && echo "zip integrity OK"

# --- extract, then flatten so P*.csv.gz and the dictionary sit directly in DEST ---
unzip -n -q "${ZIP}" -d "${DEST}"
DICT="$(find "${DEST}" -name annotation-label-dictionary.csv | head -1)"
[ -n "${DICT}" ] || { echo "ERROR: annotation-label-dictionary.csv not found after unzip" >&2; exit 1; }
SRC="$(dirname "${DICT}")"
if [ "${SRC}" != "${DEST}" ]; then
  echo "Flattening ${SRC} -> ${DEST}"
  find "${SRC}" -maxdepth 1 -type f \( -name 'P*.csv.gz' -o -name '*.csv' -o -name '*.md' -o -name '*.txt' \) -exec mv -n {} "${DEST}/" \;
fi

N=$(ls "${DEST}"/P*.csv.gz | wc -l)
echo "Done: ${N} participant files in ${DEST} (expect ~151)."
echo "You can now delete ${ZIP} to save 6.4 GB:  rm ${ZIP}"
