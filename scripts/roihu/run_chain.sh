#!/bin/bash
# One eryn chain on one GPU; started by srun from pe_source.sbatch (one task per GPU).
# Expects REPO SIF MOJITO NWALKERS MAX_RUNTIME_HOURS SOURCE OUT CATALOG_CACHE in the environment.
set -euo pipefail

# Each task only sees its own GPU, so cp.cuda.Device(0) in the script is that GPU.
export CUDA_VISIBLE_DEVICES=${SLURM_LOCALID}
CHAIN=${SLURM_PROCID}

echo "source ${SOURCE} chain ${CHAIN} on $(hostname), GPU ${CUDA_VISIBLE_DEVICES}"

# The Mojito data are bind-mounted read-only; the repo is writable (sampler output).
exec apptainer exec --nv \
    --bind "${MOJITO}:${MOJITO}:ro" \
    --bind "${REPO}" \
    --pwd "${REPO}" \
    "${SIF}" \
    python "${REPO}/PE_validation.py" \
        --cluster roihu \
        --source "${SOURCE}" \
        --chain "${CHAIN}" \
        --nwalkers "${NWALKERS}" \
        --iterations 1000000 \
        --max_runtime_hours "${MAX_RUNTIME_HOURS}" \
        --output_dir "${OUT}" \
        --catalog_cache "${CATALOG_CACHE}"
