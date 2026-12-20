#!/bin/bash
# ==============================================================================
# Helper Script: Submit all chunks to PHYSON SGE
#
# Usage:
#   ./submit_all_chunks.sh [TOTAL_CHUNKS]
#
# Examples:
#   ./submit_all_chunks.sh 5     # submits 5 jobs
#   ./submit_all_chunks.sh 12    # submits 12 jobs
# ==============================================================================

set -e
TOTAL_CHUNKS=${1:-12}

mkdir -p logs

echo "=========================================================="
echo " Submitting $TOTAL_CHUNKS chunk jobs to PHYSON queue"
echo "=========================================================="

for CHUNK_ID in $(seq 1 $TOTAL_CHUNKS); do
    OUTPUT=$(qsub -N "quspin_chunk_${CHUNK_ID}" -o "logs/chunk_${CHUNK_ID}_\$JOB_ID.out" submit_chunk.sh "$CHUNK_ID" "$TOTAL_CHUNKS")
    JOB_ID=$(echo "$OUTPUT" | awk '{print $3}')
    echo "  [Chunk $CHUNK_ID / $TOTAL_CHUNKS] Submitted -> Job ID $JOB_ID"
done

echo "=========================================================="
echo " All $TOTAL_CHUNKS chunk jobs submitted to the queue!"
echo " Check progress with: qstat"
echo " When all finish, run Stage 3: qsub submit_merge.sh $TOTAL_CHUNKS"
echo "=========================================================="
