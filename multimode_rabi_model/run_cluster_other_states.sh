#!/bin/bash
#$ -N quspin_other_states
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -pe threads 12
#$ -l h_rt=24:00:00

if [ -n "$NSLOTS" ]; then
    export OMP_NUM_THREADS=$NSLOTS
    export MKL_NUM_THREADS=$NSLOTS
    export OPENBLAS_NUM_THREADS=$NSLOTS
    export VECLIB_MAXIMUM_THREADS=$NSLOTS
    export NUMEXPR_NUM_THREADS=$NSLOTS
fi

# IMPORTANT: Hardcoded Python path for PHYSON. Change this by hand to your
# Python 3.10+ / virtualenv executable when running on another machine or cluster.
PYTHON="/work/p01/pivanov/sw/python/3.11.9/bin/python3"

$PYTHON main_other_states.py