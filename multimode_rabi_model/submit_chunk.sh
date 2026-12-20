#!/bin/bash
# ==============================================================================
# SGE Submission Script: Stage 2 - Single Chunk Evolution
# Cluster: PHYSON (Sofia University)
#
# Usage:
#   qsub submit_chunk.sh <CHUNK_ID> <TOTAL_CHUNKS>
# Or:
#   qsub -v CHUNK_ID=1,TOTAL_CHUNKS=12 submit_chunk.sh
# ==============================================================================
#$ -N quspin_chunk
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -pe threads 12
#$ -l h_rt=24:00:00

set -e
mkdir -p logs

CHUNK_ID=${1:-$CHUNK_ID}
TOTAL_CHUNKS=${2:-$TOTAL_CHUNKS}

if [ -z "$CHUNK_ID" ] || [ -z "$TOTAL_CHUNKS" ]; then
    echo "Error: CHUNK_ID and TOTAL_CHUNKS must be specified."
    echo "Usage: qsub submit_chunk.sh <CHUNK_ID> <TOTAL_CHUNKS>"
    exit 1
fi

echo "=========================================================="
echo "Starting Stage 2: Chunk $CHUNK_ID of $TOTAL_CHUNKS on $(hostname)"
echo "Job ID: $JOB_ID, Job Name: $JOB_NAME"
echo "Allocated slots: $NSLOTS"
echo "Start time: $(date)"
echo "=========================================================="

# IMPORTANT: Hardcoded Python path for PHYSON. Change this by hand to your
# Python 3.10+ / virtualenv executable when running on another machine or cluster.
PYTHON="/work/p01/pivanov/sw/python/3.11.9/bin/python3"

# Ensure OpenMP/BLAS uses all allocated CPU slots on this node
export OMP_NUM_THREADS=${NSLOTS:-12}
export MKL_NUM_THREADS=${NSLOTS:-12}
export OPENBLAS_NUM_THREADS=${NSLOTS:-12}

echo "Using Python: $($PYTHON --version) at $PYTHON"
echo "Executing Chunk $CHUNK_ID of $TOTAL_CHUNKS with OMP_NUM_THREADS=$OMP_NUM_THREADS"

# Run Stage 2: Evolve basis states assigned to this chunk
$PYTHON main.py --chunk "$CHUNK_ID" "$TOTAL_CHUNKS"

echo "=========================================================="
echo "Chunk $CHUNK_ID finished successfully at $(date)"
echo "=========================================================="
