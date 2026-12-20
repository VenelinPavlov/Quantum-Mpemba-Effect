#!/bin/bash
# ==============================================================================
# SGE Submission Script: Stage 1 - Diagonalization & Spectral Statistics
# Cluster: PHYSON (Sofia University)
# ==============================================================================
#$ -N quspin_diag
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -o logs/$JOB_NAME_$JOB_ID.out
#$ -pe threads 12
#$ -l h_rt=24:00:00

set -e
mkdir -p logs

echo "=========================================================="
echo "Starting Stage 1 (Diagonalization) on $(hostname)"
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
echo "Using OMP_NUM_THREADS=$OMP_NUM_THREADS"

# Run Stage 1: Build H, diagonalize, save E.npz and T.npz, compute KDE and PT stats
$PYTHON main.py --diag-only

echo "=========================================================="
echo "Stage 1 finished successfully at $(date)"
echo "=========================================================="
