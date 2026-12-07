#!/usr/bin/env bash
# Demo: correct mislabeled scratch samples while slow prefetches are in flight.
#
# Prereqs: the service is running (docker compose up) and `jq` is installed.
# Usage:   ./examples/demo.sh [BASE_URL]     (default http://localhost:8000)
set -euo pipefail

BASE="${1:-http://localhost:8000}"
C="curl -sS"

step() { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }

step "0. service config (note the simulated slow disk)"
$C "$BASE/config" | jq .

step "1. inspector spots mislabeled samples (features vs. stored label)"
echo "s0014: low feature values (looks GOOD) but stored label = 1 (scratch)"
$C "$BASE/labels/s0014" | jq .
echo "s0045: high feature values (looks SCRATCH) but stored label = 0 (good)"
$C "$BASE/labels/s0045" | jq .

step "2. reset epoch -> prefetches for batches 0 and 1 are IN FLIGHT (~1s each)"
$C -X POST "$BASE/train/reset" | jq '{epoch, prefetch_in_flight}'

step "3. DURING the slow prefetch, inspector corrects s0014 -> 0"
echo "(the correction must not wait for the prefetch; timing both)"
t0=$(date +%s%3N)
$C -X POST "$BASE/corrections" -H 'Content-Type: application/json' \
  -d '{"corrections": [{"sample_id": "s0014", "label": 0}]}' | jq .
t1=$(date +%s%3N)
echo "correction latency: $((t1 - t0)) ms  (read delay is 1000 ms -> not blocked)"

step "4. trainer takes batch 0, then batch 1 (takes block until prefetches land)"
$C -X POST "$BASE/train/next-batch" | jq '{epoch, batch_index, wait_ms, loss}'
echo "--- batch 1: prefetch was issued BEFORE the correction, arrives AFTER it."
echo "--- the batch must still use the take-time label: s0014 == 0"
$C -X POST "$BASE/train/next-batch" \
  | jq '{epoch, batch_index, wait_ms, loss, s0014_label_used: .labels_used.s0014}'

step "5. atomic rejection: one invalid item -> whole batch rejected"
echo "s0002 before: $($C "$BASE/labels/s0002" | jq -c .)"
$C -X POST "$BASE/corrections" -H 'Content-Type: application/json' \
  -d '{"corrections": [{"sample_id": "s0002", "label": 1},
                        {"sample_id": "no_such_sample", "label": 0}]}' | jq .
echo "s0002 after (must be unchanged): $($C "$BASE/labels/s0002" | jq -c .)"

step "6. correct the second mislabeled sample, then train out the epoch"
$C -X POST "$BASE/corrections" -H 'Content-Type: application/json' \
  -d '{"corrections": [{"sample_id": "s0045", "label": 1}]}' | jq .
for i in 3 4 5 6 7 8; do
  $C -X POST "$BASE/train/next-batch" | jq -c '{batch_index, wait_ms, loss}'
done

step "7. per-batch labels actually used (s0014=0 in batch 1, s0045=1 in batch 5)"
$C "$BASE/metrics/batches" \
  | jq '[.batches[] | {batch_index, label_version,
                       s0014: .labels_used.s0014, s0045: .labels_used.s0045,
                       wait_ms}]'

step "8. disk reads per sample (cumulative across epochs)"
$C "$BASE/metrics/reads" | jq '{samples_read, total_reads,
                                min_reads: ([.read_counts[]] | min),
                                max_reads: ([.read_counts[]] | max)}'
echo "note: batches 0-1 were read twice -- the epoch-1 startup prefetch was"
echo "discarded by the reset in step 2 and re-read for epoch 2."

step "9. epoch exhausted -> 409, then reset starts a fresh epoch"
$C -X POST "$BASE/train/next-batch" | jq .
$C -X POST "$BASE/train/reset" | jq '{epoch, batches_remaining}'

step "10. trained model"
$C "$BASE/model" | jq .
