#!/usr/bin/env bash
# Ablation of the stage router (2x2: TPOT protection on/off x KV prefix reuse on/off) on one trace:
#   stage (neither), stage-tpot (TPOT protection), stage-prefix (prefix reuse), stage-both (both).
# Every node's slots are erased before each run. Run from the repository root on the router, tunnels up.
#
#   bash src/ablation.sh traces/phase2/poisson-load1.0-dur400-s1-reuse0.5.csv           # all four policies
#   POLICIES="stage stage-prefix" bash src/ablation.sh <trace> results/routing-stage/nodes.aws.json aws-p2-amx   # a subset
#
# Results: results/ablation/<trace name>/ (requests, summary, requests_reuse, reuse_summary, ... CSVs and the logs).
set -euo pipefail

TRACE=$1
NODES=${2:-results/routing-stage/nodes.aws.json}
CLUSTER=${3:-aws-p2-amx}
POLICIES=${POLICIES:-"stage stage-tpot stage-prefix stage-both"}
OUT=results/ablation/$(basename "$TRACE" .csv)
export PYTHONPATH=src PYTHONUNBUFFERED=1

# main.py appends to results/routing/; start from an empty folder so these runs' rows are the only ones
if ls results/routing/*.csv >/dev/null 2>&1; then
  echo "results/routing/ has CSVs (other runs, maybe an older column format): move them aside first" >&2
  exit 1
fi
[ -e "$OUT" ] && { echo "$OUT exists; pick another trace name or move it" >&2; exit 1; }
MARK=$(mktemp)   # logs written after this are this ablation's
URLS=$(python3 -c 'import json,sys; print(" ".join(c["url"] for c in json.load(open(sys.argv[1])).values()))' "$NODES")

for POLICY in $POLICIES; do
  for url in $URLS; do
    for slot in 0 1; do curl -sf -X POST "$url/slots/$slot?action=erase" >/dev/null; done
  done
  echo "=== $POLICY $(date -u +%H:%M:%S)"
  python src/main.py run --trace "$TRACE" --nodes "$NODES" --policy "$POLICY" --cluster "$CLUSTER" --seed 1 \
    --output natural --manifest-dir dataset/reuse --reuse-profile results/kv-reuse/reuse.csv
done

mkdir -p "$OUT"
mv results/routing/*.csv "$OUT"/
find logs -name 'stage*.log' -newer "$MARK" -exec cp {} "$OUT"/ \;
rm -f "$MARK"
echo "=== done $(date -u +%H:%M:%S): $OUT"
