#!/bin/bash
# ==============================================================================
# Sun Grid Engine (SGE) submission script for PHYSON HPC cluster
# Documentation: http://physon.phys.uni-sofia.bg/work-with-sge-bg
# ==============================================================================

# Job Name:
#$ -N quspin_sim

# Execute in current working directory:
#$ -cwd

# Shell to use:
#$ -S /bin/bash

# Merge standard output and standard error into a single log file:
#$ -j y
#$ -o job_$JOB_ID.out

# Parallel Environment:
# PHYSON nodes have 8 or 12 cores. Use 'threads' for multi-threaded OpenMP/BLAS.
# Use 12 (or 8) slots per task:
#$ -pe threads 12

# Wall clock time limit (MANDATORY on PHYSON! Format: hh:mm:ss):
# E.g., 24 hours (adjust as necessary for larger cutoffs):
#$ -l h_rt=24:00:00

# Optional: request maximum virtual memory per slot if needed (e.g. 4G per slot = 48G total):
# #$ -l h_vmem=4G

# Optional: email notification when job begins, ends, or aborts (uncomment and set email):
# #$ -m bea
# #$ -M your_email@domain.com

# ------------------------------------------------------------------------------
# Environment Setup
# ------------------------------------------------------------------------------
echo "=== Job started on $(hostname) at $(date) ==="
echo "SGE Job ID: $JOB_ID"
echo "Allocated slots ($NSLOTS): $NSLOTS"

# Automatically configure OpenMP and BLAS threads to match SGE allocated slots:
if [ -n "$NSLOTS" ]; then
    export OMP_NUM_THREADS=$NSLOTS
    export MKL_NUM_THREADS=$NSLOTS
    export OPENBLAS_NUM_THREADS=$NSLOTS
    export VECLIB_MAXIMUM_THREADS=$NSLOTS
    export NUMEXPR_NUM_THREADS=$NSLOTS
fi

echo "OMP_NUM_THREADS is set to: $OMP_NUM_THREADS"

# IMPORTANT: Hardcoded Python path for PHYSON. Change this by hand to your
# Python 3.10+ / virtualenv executable when running on another machine or cluster.
PYTHON="/work/p01/pivanov/sw/python/3.11.9/bin/python3"

echo "Using Python: $($PYTHON --version) at $PYTHON"

# Execute simulation:
$PYTHON main.py

echo "=== Job finished at $(date) with exit code $? ==="
