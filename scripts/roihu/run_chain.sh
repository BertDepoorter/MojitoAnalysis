#!/bin/bash
# One eryn chain on one GPU; started by srun from pe_source.sbatch (one task per GPU).
# Expects REPO SIF MOJITO NWALKERS MAX_RUNTIME_HOURS SOURCE OUT CATALOG_CACHE FEW_DATA in the environment;
# PE_EXTRA_ARGS (optional) is appended to the PE_validation.py arguments.
set -euo pipefail

# Each task only sees its own GPU, so cp.cuda.Device(0) in the script is that GPU.
# (defaults of 0 allow running it by hand on an interactive one-GPU node)
export CUDA_VISIBLE_DEVICES=${SLURM_LOCALID:-0}
CHAIN=${SLURM_PROCID:-0}

echo "source ${SOURCE} chain ${CHAIN} on $(hostname), GPU ${CUDA_VISIBLE_DEVICES}"

# The Mojito data are bind-mounted read-only; the repo is writable (sampler output);
# the FEW data dir is writable in case a file still has to be downloaded.
exec apptainer exec --nv \
    --bind "${MOJITO}:${MOJITO}:ro" \
    --bind "${REPO}" \
    --bind "${FEW_DATA}" \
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
        --catalog_cache "${CATALOG_CACHE}" \
        ${PE_EXTRA_ARGS:-}
