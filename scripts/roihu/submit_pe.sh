#!/bin/bash
# Submit the Mojito Light EMRI PE on Roihu-GPU. Run from anywhere; works from the repo root.
#
#   scripts/roihu/submit_pe.sh            # all sources (array 0-7)
#   scripts/roihu/submit_pe.sh 3          # one source
#   scripts/roihu/submit_pe.sh 0,2,5-7    # any sbatch --array spec
#   MAX_RUNTIME_HOURS=0.4 scripts/roihu/submit_pe.sh 0 --time=00:30:00   # short test job
# Arguments after the array spec are passed on to sbatch.
#   PREFETCH_ONLY=1 scripts/roihu/submit_pe.sh   # only download catalogue + FEW files, submit nothing
#
# Before the jobs start it downloads the EMRI catalogue once (login node: needs network and the
# LISA_CONSORTIUM_NAME / LISA_CONSORTIUM_KEY credentials from .env), so the 4 x N chains only read the
# cached copy instead of downloading it concurrently from the compute nodes. It also downloads the FEW
# data files the waveform model needs into FEW_DATA (default below), for the same reason.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
SIF=${SIF:-${REPO}/../time-frequency-snr/lisatools.sif}
FEW_DATA=${FEW_DATA:-/scratch/project_2004833/bdepoorter/data}
export FEW_DATA FEW_FILE_STORAGE_DIR=${FEW_DATA} FEW_FILE_DOWNLOAD_DIR=${FEW_DATA}
ARRAY=${1:-0-7}
shift $(( $# > 0 ? 1 : 0 ))

cd "${REPO}"
mkdir -p sampling_data/logs sampling_data/.mojito_cache "${FEW_DATA}"

apptainer exec --bind "${REPO}" --bind "${FEW_DATA}" --pwd "${REPO}" "${SIF}" python - <<'PY'
import os
try:
    from dotenv import load_dotenv
    load_dotenv(".env")
except ImportError:
    pass
from mojito.download import download_catalog
path = download_catalog("emri", cache_dir="sampling_data/.mojito_cache",
                        username=os.getenv("LISA_CONSORTIUM_NAME"), token=os.getenv("LISA_CONSORTIUM_KEY"))
print("catalogue cached at", path)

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
