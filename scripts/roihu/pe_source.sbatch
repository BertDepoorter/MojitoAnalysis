#!/bin/bash
# PE of the Mojito Light EMRI sources on Roihu-GPU, inside the lisatools container.
#
# One array task = one source = one full GH200 node: 4 independent eryn chains, one per GPU,
# each with $NWALKERS walkers and its own HDF5 file:
#   sampling_data/source_<i>/PE_run_source_<i>_chain<k>.h5      (k = 0..3)
# Logs:
#   sampling_data/logs/<jobid>_<task>.out                         (job)
#   sampling_data/source_<i>/logs/chain<k>_<jobid>.log           (one per chain)
#
# Submit from the repo root with scripts/roihu/submit_pe.sh (creates the log dir and pre-fetches the
# catalogue), or directly:   sbatch --array=0-7 scripts/roihu/pe_source.sbatch
# Resubmitting continues every chain from its last stored sample.
#
#SBATCH --job-name=mojito_emri_pe
#SBATCH --account=project_2004833
#SBATCH --partition=gpumedium
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4 --cpus-per-task=72   # 4 x 72 = 288: one Grace CPU per GH200
#SBATCH --gres=gpu:gh200:4                       # all 4 GPUs of the node
#SBATCH --array=0-7
#SBATCH --output=sampling_data/logs/%A_%a.out

set -euo pipefail

# ---- settings -----------------------------------------------------------------------------------
REPO=${SLURM_SUBMIT_DIR}                          # submit from the repo root
SIF=${SIF:-${REPO}/../time-frequency-snr/lisatools.sif}
MOJITO=/scratch/project_2004833/common_data/mojito
NWALKERS=${NWALKERS:-100}                         # per GPU / chain
# Sampling stops cleanly this long before the 12 h limit (leaves time for the last step and the
# HDF5 close). Keep in sync with --time.
MAX_RUNTIME_HOURS=${MAX_RUNTIME_HOURS:-11.5}
SOURCE=${SOURCE:-${SLURM_ARRAY_TASK_ID}}
# RUN_TAG (optional) keeps runs with different settings apart: sampling_data/<RUN_TAG>/source_<i>
OUT=${REPO}/sampling_data/${RUN_TAG:+${RUN_TAG}/}source_${SOURCE}
CATALOG_CACHE=${REPO}/sampling_data/.mojito_cache
# FEW data files (trajectory / amplitude tables), downloaded by submit_pe.sh on the login node.
# Set explicitly: FEW only accepts a storage dir that exists inside the container.
FEW_DATA=${FEW_DATA:-/scratch/project_2004833/bdepoorter/data}

mkdir -p "${OUT}/logs"
[[ -f "${SIF}" ]] || { echo "Container not found: ${SIF}" >&2; exit 1; }
[[ -d "${FEW_DATA}" ]] || { echo "FEW data dir not found: ${FEW_DATA} (run submit_pe.sh)" >&2; exit 1; }

# ---- environment (passed into the container) -----------------------------------------------------
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OMP_PLACES=cores
export OMP_PROC_BIND=spread
# Several processes read the same Mojito files; HDF5 file locking on Lustre is not needed for
# read-only access and can fail.
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONUNBUFFERED=1
# Environment variables take precedence over any few.ini
export FEW_FILE_STORAGE_DIR=${FEW_DATA}
export FEW_FILE_DOWNLOAD_DIR=${FEW_DATA}

echo "source ${SOURCE} on $(hostname), job ${SLURM_JOB_ID}, ${SLURM_NTASKS} chains x ${NWALKERS} walkers"
echo "container ${SIF}"
nvidia-smi -L

# ---- run: one task per GPU ---------------------------------------------------------------------
export REPO SIF MOJITO NWALKERS MAX_RUNTIME_HOURS SOURCE OUT CATALOG_CACHE FEW_DATA PE_EXTRA_ARGS
srun --cpu-bind=cores \
     --output="${OUT}/logs/chain%t_${SLURM_JOB_ID}.log" \
     "${REPO}/scripts/roihu/run_chain.sh"
