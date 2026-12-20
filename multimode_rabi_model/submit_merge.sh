#!/bin/bash
# ==============================================================================
# SGE Submission Script: Stage 3 - Merge Chunks into evolution.npz
# Cluster: PHYSON (Sofia University)
#
# Usage:
#   qsub submit_merge.sh [total_chunks]
# Default total_chunks is 12 if not provided.
# ==============================================================================
#$ -N quspin_merge
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -o logs/$JOB_NAME_$JOB_ID.out
#$ -pe threads 1
#$ -l h_rt=01:00:00

set -e
mkdir -p logs

TOTAL_CHUNKS=${1:-12}

echo "=========================================================="
echo "Starting Stage 3 (Merging $TOTAL_CHUNKS chunks) on $(hostname)"
echo "Job ID: $JOB_ID, Job Name: $JOB_NAME"
echo "Start time: $(date)"
echo "=========================================================="

# IMPORTANT: Hardcoded Python path for PHYSON. Change this by hand to your
# Python 3.10+ / virtualenv executable when running on another machine or cluster.
PYTHON="/work/p01/pivanov/sw/python/3.11.9/bin/python3"

# Merge all chunk files into evolution.npz and clean temporary chunks
$PYTHON main.py --merge "$TOTAL_CHUNKS"

echo "=========================================================="
echo "Stage 3 (Merge) finished successfully at $(date)"
echo "=========================================================="
