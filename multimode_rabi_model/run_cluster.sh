#!/bin/bash
# ==============================================================================
# Master Pipeline Submission Script for PHYSON SGE
#
# Chained execution without needing SGE job arrays (-t):
#   Stage 1 (Diag) -> Stage 2 (Parallel Chunks) -> Stage 3 (Merge)
#
# Usage:
#   ./run_cluster.sh [TOTAL_CHUNKS]
# Example:
#   ./run_cluster.sh 5
#   ./run_cluster.sh 12
# ==============================================================================

set -e

TOTAL_CHUNKS=${1:-12}

mkdir -p logs

echo "=========================================================="
echo " Submitting QuSpin Simulation Pipeline to PHYSON"
echo " Parallel chunks: $TOTAL_CHUNKS"
echo "=========================================================="

# ------------------------------------------------------------------------------
# Stage 1: Diagonalization (single node, 12 threads)
# ------------------------------------------------------------------------------
OUTPUT_DIAG=$(qsub submit_diag.sh)
JOB_DIAG=$(echo "$OUTPUT_DIAG" | awk '{print $3}')
echo "[Stage 1] Diagonalization submitted: Job ID $JOB_DIAG"

# ------------------------------------------------------------------------------
# Stage 2: Parallel Basis State Evolution (TOTAL_CHUNKS independent jobs)
# Each chunk job waits for Stage 1 to finish (-hold_jid $JOB_DIAG)
# ------------------------------------------------------------------------------
CHUNK_JOB_IDS=()
for CHUNK_ID in $(seq 1 "$TOTAL_CHUNKS"); do
    OUTPUT_CHUNK=$(qsub -hold_jid "$JOB_DIAG" \
                        -N "quspin_chunk_${CHUNK_ID}" \
                        -o "logs/chunk_${CHUNK_ID}_\$JOB_ID.out" \
                        submit_chunk.sh "$CHUNK_ID" "$TOTAL_CHUNKS")
    JID=$(echo "$OUTPUT_CHUNK" | awk '{print $3}')
    CHUNK_JOB_IDS+=("$JID")
    echo "  [Stage 2] Chunk $CHUNK_ID / $TOTAL_CHUNKS submitted: Job ID $JID"
done

# Build comma-separated list of chunk job IDs for Stage 3 hold
HOLD_CHUNKS=$(IFS=,; echo "${CHUNK_JOB_IDS[*]}")

# ------------------------------------------------------------------------------
# Stage 3: Merge chunks into final evolution.npz
# Waits for all chunks to finish (-hold_jid on all chunk jobs)
# ------------------------------------------------------------------------------
OUTPUT_MERGE=$(qsub -hold_jid "$HOLD_CHUNKS" submit_merge.sh "$TOTAL_CHUNKS")
JOB_MERGE=$(echo "$OUTPUT_MERGE" | awk '{print $3}')
echo "[Stage 3] Merge job submitted: Job ID $JOB_MERGE (held until all chunks finish)"

echo "=========================================================="
echo " Pipeline queued successfully!"
echo " Monitor status with: qstat"
echo " View logs in the 'logs/' directory."
echo "=========================================================="
