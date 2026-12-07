#!/usr/bin/env bash
# End-to-end demo for the rejection-threshold trial evaluation API
# （判废阈值试评）.
#
# Runs the full lifecycle against a service started with Docker Compose:
#   1. train 3 batches on a FRESH stack (the trial freezes this model)
#   2. open a trial with 12 independent pieces + 误剔/漏检 allowances
#   3. query -> 待补标 (pending)
#   4. inspector supplement batch #1 (10 labels, 2 pieces still pending)
#      -> 规则达标 (qualified): a threshold is robust for ALL remaining
#         label completions, with worst-case counts
#   5. an invalid supplement batch (unknown id + bad label + duplicate)
#      -> 422 whole-batch rejection, nothing applied
#   6. supplement batch #2 (last 2 labels) -> final rule + worst counts
#   7. train 2 more batches -> trial scores / opening batch count frozen
#
# The exact thresholds below are deterministic for the pinned dependencies,
# the committed dataset (seed 7) and a fresh process that has trained exactly
# 3 batches with the default LR/INNER_EPOCHS (the docker-compose defaults).
# For other model states the flow still runs; inspect the printed candidates.
#
# Prereqs: service running (e.g. `docker compose up --build`), `jq`, `curl`.
# Usage:   ./examples/trial_demo.sh [BASE_URL]     (default http://localhost:8000)
set -euo pipefail

BASE="${1:-http://localhost:8000}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
C="curl -sS --max-time 120"

step() { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }
fail() { printf '\n\033[1;31mASSERT FAILED: %s\033[0m\n' "$*" >&2; exit 1; }

jq_get() { jq -r "$1" "$2"; }

step "0. wait for service at $BASE/health"
for i in $(seq 1 60); do
  if $C "$BASE/health" | jq -e '.status == "ok"' >/dev/null 2>&1; then break; fi
  sleep 1
  [ "$i" = 60 ] && fail "service did not become healthy"
done
$C "$BASE/config" | jq '{feature_names, batch_size, read_delay_ms}'

MODEL_BEFORE="$($C "$BASE/model" | jq '.batches_trained')"
echo "model batches trained before demo: $MODEL_BEFORE (demo trains exactly 3)"
if [ "$MODEL_BEFORE" != "0" ]; then
  echo "NOTE: server is not fresh (already trained $MODEL_BEFORE batches);"
  echo "      exact threshold assertions below may differ. For the reproducible"
  echo "      run: docker compose down && docker compose up --build"
fi

step "1. trainer trains 3 batches; the trial will snapshot batch #3's model"
for i in 0 1 2; do
  $C -X POST "$BASE/train/next-batch" \
    | jq -c '{batch_index, loss, wait_ms}'
done
OPEN_BATCHES="$($C "$BASE/model" | jq '.batches_trained')"
[ "$OPEN_BATCHES" = "3" ] || fail "expected 3 trained batches, got $OPEN_BATCHES"

step "2. open trial evaluation with examples/trial_payload.json"
$C -X POST "$BASE/trials" -H 'Content-Type: application/json' \
  --data-binary @"$HERE/trial_payload.json" > "$TMP/open.json"
jq '{trial_id, status, batches_trained_at_open, limits,
     supplemented_count, pending_count}' "$TMP/open.json"
TID="$(jq -r '.trial_id' "$TMP/open.json")"
[ -n "$TID" ] && [ "$TID" != "null" ] || fail "no trial_id in create response"
echo "trial id: $TID"
echo "frozen scratch probabilities (opening model, 3 batches):"
jq -r '.pieces[] | "  \(.piece_id)  p=\(.score)  submitted_label=\(.submitted_label)"' "$TMP/open.json"

[ "$(jq -r '.status' "$TMP/open.json")" = "pending" ] \
  || fail "fresh open should be pending (no authoritative supplements yet)"
[ "$(jq -r '.batches_trained_at_open' "$TMP/open.json")" = "3" ] \
  || fail "batches_trained_at_open must be 3"

step "3. query the trial result"
$C "$BASE/trials/$TID" | jq '{trial_id, status, batches_trained_at_open,
                              supplemented_count, pending_count, rule, worst_case}'

step "4. inspector supplement batch #1 (10 pieces; T04/T12 stay pending)"
$C -X POST "$BASE/trials/$TID/supplements" -H 'Content-Type: application/json' \
  --data-binary @"$HERE/trial_supplement_1.json" > "$TMP/s1.json"
jq '{applied, supplement_version, status}' "$TMP/s1.json"
$C "$BASE/trials/$TID" > "$TMP/q1.json"
jq '{status, rule: .rule, worst_case, supplemented_count, pending_count,
     pending_ids: [.pieces[] | select(.label == null) | .piece_id]}' "$TMP/q1.json"
[ "$(jq -r '.status' "$TMP/q1.json")" = "qualified" ] \
  || fail "after batch 1 a robust rule must exist"
[ "$(jq -r '.rule.threshold' "$TMP/q1.json")" = "0.673527" ] \
  || fail "expected canonical threshold 0.673527 while T04/T12 pending"
[ "$(jq -r '.worst_case.false_rejects' "$TMP/q1.json")" = "0" ] \
  || fail "worst false rejects must be 0"
[ "$(jq -r '.worst_case.missed' "$TMP/q1.json")" = "2" ] \
  || fail "worst missed must be 2"
[ "$(jq -r '.pending_count' "$TMP/q1.json")" = "2" ] || fail "2 pieces still pending"

step "5. invalid supplement batch -> HTTP 422, whole batch rejected"
CODE="$(curl -sS --max-time 60 -o "$TMP/bad.json" -w '%{http_code}' \
  -X POST "$BASE/trials/$TID/supplements" -H 'Content-Type: application/json' \
  --data-binary @"$HERE/trial_supplement_invalid.json")"
echo "HTTP status: $CODE"
jq '.detail, (.errors | length) as $n | "validation errors: \($n)"' "$TMP/bad.json"
[ "$CODE" = "422" ] || fail "invalid batch must return 422, got $CODE"
$C "$BASE/trials/$TID" > "$TMP/qbad.json"
[ "$(jq -r '.supplement_version' "$TMP/qbad.json")" = "1" ] \
  || fail "rejected batch must not bump supplement version"
[ "$(jq -r '[.pieces[] | select(.piece_id == "T04") | .label][0]' "$TMP/qbad.json")" = "null" ] \
  || fail "T04 must still be unlabeled after the rejected batch"

step "6. inspector supplement batch #2 (last 2 pieces) -> final verdict"
# Use the /labels alias path and the {"labels": ...} wrapper key on purpose.
$C -X POST "$BASE/trials/$TID/labels" -H 'Content-Type: application/json' \
  --data-binary @"$HERE/trial_supplement_2.json" > "$TMP/s2.json"
jq '{applied, supplement_version, status}' "$TMP/s2.json"
$C "$BASE/trial-evaluations/$TID" > "$TMP/q2.json"
jq '{status, rule: .rule, worst_case, supplemented_count, pending_count,
     rejected: [.pieces[] | select(.rejected == true) | .piece_id]}' "$TMP/q2.json"
[ "$(jq -r '.status' "$TMP/q2.json")" = "qualified" ] || fail "final status must be qualified"
[ "$(jq -r '.rule.type' "$TMP/q2.json")" = "threshold" ] || fail "expected a threshold rule"
[ "$(jq -r '.rule.threshold' "$TMP/q2.json")" = "0.818708" ] \
  || fail "expected final canonical threshold 0.818708"
[ "$(jq -r '.worst_case.false_rejects' "$TMP/q2.json")" = "0" ] \
  || fail "final worst false rejects must be 0"
[ "$(jq -r '.worst_case.missed' "$TMP/q2.json")" = "2" ] \
  || fail "final worst missed must be 2 (T05/T06 borderline scratches)"

step "7. training continues; trial scores and opening batch count stay frozen"
jq -S '.pieces | map({piece_id, score})' "$TMP/q2.json" > "$TMP/scores_before.json"
for i in 3 4; do
  $C -X POST "$BASE/train/next-batch" | jq -c '{batch_index, loss}'
done
$C "$BASE/model" | jq '{batches_trained, bias}'
$C "$BASE/trials/$TID" > "$TMP/q3.json"
jq -S '.pieces | map({piece_id, score})' "$TMP/q3.json" > "$TMP/scores_after.json"
cmp "$TMP/scores_before.json" "$TMP/scores_after.json" \
  || fail "trial scores changed after subsequent training"
[ "$(jq -r '.batches_trained_at_open' "$TMP/q3.json")" = "3" ] \
  || fail "batches_trained_at_open must remain 3"
echo "scores identical after 2 more training batches; opening batch count still 3."

step "8. trial list + manual follow-up examples"
$C "$BASE/trials" | jq '{count, trials: [.trials[] | {trial_id, status, threshold,
                                                        worst_false_rejects, worst_missed}]}'
cat <<EOF

Demo completed successfully for trial $TID.

Manual calls:
  # query the adjudication at any time (atomic pre/post supplement snapshot):
  curl -sS $BASE/trials/$TID | jq .

  # open your own trial (features as the five named keys or a 5-number list):
  curl -sS -X POST $BASE/trials -H 'Content-Type: application/json' -d '{
    "max_false_reject": 0, "max_missed": 3,
    "pieces": [
      {"piece_id": "P1", "label": 1,
       "features": {"length_mm": 0.9, "width_mm": 0.9, "depth_um": 0.9,
                    "contrast": 0.9, "edge_sharpness": 0.9}},
      {"piece_id": "P2", "label": 0,
       "features": [0.1, 0.1, 0.1, 0.1, 0.1]}
    ]}' | jq '{status, rule, worst_case}'

  # inspector supplement (atomic; any invalid item -> 422 whole batch):
  curl -sS -X POST $BASE/trials/$TID/supplements \
    -H 'Content-Type: application/json' \
    -d '{"supplements": [{"piece_id": "T04", "label": 0}]}' | jq .
EOF
