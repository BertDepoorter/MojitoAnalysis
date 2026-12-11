#!/bin/bash
# Submit the Mojito Light EMRI PE on Roihu-GPU. Run from anywhere; works from the repo root.
#
#   scripts/roihu/submit_pe.sh            # all sources (array 0-7)
#   scripts/roihu/submit_pe.sh 3          # one source
#   scripts/roihu/submit_pe.sh 0,2,5-7    # any sbatch --array spec
#
# Before the jobs start it downloads the EMRI catalogue once (login node: needs network and the
# LISA_CONSORTIUM_NAME / LISA_CONSORTIUM_KEY credentials from .env), so the 4 x N chains only read the
# cached copy instead of downloading it concurrently from the compute nodes.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
SIF=${SIF:-${REPO}/../time-frequency-snr/lisatools.sif}
ARRAY=${1:-0-7}

cd "${REPO}"
mkdir -p sampling_data/logs sampling_data/.mojito_cache

apptainer exec --bind "${REPO}" --pwd "${REPO}" "${SIF}" python - <<'PY'
import os
try:
    from dotenv import load_dotenv
    load_dotenv(".env")
except ImportError:
    pass
from mojito.download import download_catalog
# same (swapped) argument order as PE_validation.py
path = download_catalog("emri", cache_dir="sampling_data/.mojito_cache",
                        username=os.getenv("LISA_CONSORTIUM_KEY"), token=os.getenv("LISA_CONSORTIUM_NAME"))
print("catalogue cached at", path)
PY

sbatch --array="${ARRAY}" scripts/roihu/pe_source.sbatch
