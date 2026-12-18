#!/bin/bash
# Submit the Mojito Light EMRI PE on Roihu-GPU. Run from anywhere; works from the repo root.
#
#   scripts/roihu/submit_pe.sh            # all sources (array 0-7)
#   scripts/roihu/submit_pe.sh 3          # one source
#   scripts/roihu/submit_pe.sh 0,2,5-7    # any sbatch --array spec
#   MAX_RUNTIME_HOURS=0.4 scripts/roihu/submit_pe.sh 0 --time=00:30:00   # short test job
# Arguments after the array spec are passed on to sbatch.
#   PREFETCH_ONLY=1 scripts/roihu/submit_pe.sh   # only check the catalogue + fetch FEW files, submit nothing
#
# Before submitting, it checks that the EMRI catalogue is in the common_data release folder (the jobs read
# it there, no download) and downloads the FEW data files the waveform model needs into FEW_DATA (default
# below) on the login node, so the compute nodes need no network.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
SIF=${SIF:-${REPO}/../time-frequency-snr/lisatools.sif}
FEW_DATA=${FEW_DATA:-/scratch/project_2004833/bdepoorter/data}
export FEW_DATA FEW_FILE_STORAGE_DIR=${FEW_DATA} FEW_FILE_DOWNLOAD_DIR=${FEW_DATA}
ARRAY=${1:-0-7}
shift $(( $# > 0 ? 1 : 0 ))

cd "${REPO}"
mkdir -p sampling_data/logs sampling_data/.mojito_cache "${FEW_DATA}"

MOJITO=/scratch/project_2004833/common_data/mojito
apptainer exec --bind "${MOJITO}:${MOJITO}:ro" --bind "${REPO}" --bind "${FEW_DATA}" --pwd "${REPO}" "${SIF}" python - <<'PY'
import os
# The EMRI catalogue is read from the common_data release folder (see PE_validation.py); check it is there.
catalog = "/scratch/project_2004833/common_data/mojito/brickmarket/mojito_light_v1_0_0/catalogues/emri_cat_mojito_lite_processed_MT.hdf5"
assert os.path.isfile(catalog), f"catalogue not found: {catalog}"
print("catalogue found at", catalog)

# Building the model loads (and if needed downloads) its trajectory and amplitude files.
# CPU backend: the login node has no GPU.
from few.waveform import GSFEccentricWaveform
GSFEccentricWaveform(force_backend="cpu")
print("FEW data files present in", os.environ["FEW_FILE_STORAGE_DIR"])
PY

if [[ -n "${PREFETCH_ONLY:-}" ]]; then
    echo "PREFETCH_ONLY set: nothing submitted"
    exit 0
fi
sbatch --array="${ARRAY}" "$@" scripts/roihu/pe_source.sbatch
