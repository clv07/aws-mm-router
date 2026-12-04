#!/usr/bin/env bash
# Run on the router, inside tmux:  [STEPS="1 2 3 4 5"] [NODES=nodes.aws.json] ./src/phase2_experiments.sh
# The remaining Phase 2 experiments (docs/phase2-takeaways-and-router-plan.md, section 2), one after another:
#   1 c7i: AMX probe, solo profile, interference pairs (skipped if the AMX probe is inconclusive)
#   2 split rerun from the c7a           3 follow-ups by where the KV cache is
#   4 adaptive on 3 nodes                5 fixed-node baseline (everything to the c7a)
# A failed quick check skips the rest of its experiment, never the others. Log: results/logs/<date>/.
set -uo pipefail
cd "$(dirname "$0")/.."   # repository root: results/, traces/ and dataset/ are relative to it

STEPS=${STEPS:-"1 2 3 4 5"}
NODES=${NODES:-nodes.aws.json}
C7A=http://127.0.0.1:18080
C7I=http://127.0.0.1:18081
C7I_PROFILE=c7i.2xlarge-p2
TRACES=(poisson-load0.6-s1 onoff-load0.7-s1 poisson-load1.0-s1)
FIXED_TRACES=(poisson-load0.6-s1 onoff-load0.7-s1)
AMX_ON_MS=11    # prefill ms per token on a 3,072-token prompt: c7a ~8, c7i without AMX ~18
AMX_OFF_MS=14

if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then
  source .venv/bin/activate
fi
mkdir -p results/logs/"$(date -u +%Y-%m-%d)"
LOG=results/logs/$(date -u +%Y-%m-%d)/phase2-experiments-$(date -u +%Y%m%dT%H%M%SZ).log
exec > >(tee -a "$LOG") 2>&1
SUMMARY=()

say() { echo "[$(date -u +%H:%M:%S)] $*"; }
note() { SUMMARY+=("$*"); say "$*"; }
# run a command, keep its output in $OUT, and fail if it printed an ERROR or WARNING line
checked() { OUT=$("$@" 2>&1 | tee /dev/stderr); ! grep -qE 'ERROR|WARNING: |Traceback' <<<"$OUT"; }

# preflight
say "steps: $STEPS  nodes: $NODES  log: $LOG"
python -c 'import requests' 2>/dev/null || { echo "no python with the project packages: recreate .venv (src/README.md)"; exit 1; }
[ -f "$NODES" ] || { echo "missing $NODES (see docs/phase2-experiment-plan.md section 7)"; exit 1; }
builds=$(for p in 18080 18081 18082; do
  curl -s --max-time 5 http://127.0.0.1:$p/props |
    python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("total_slots"), d.get("build_info"))' ||
    echo "port $p unreachable"
done)
echo "$builds"
grep -q unreachable <<<"$builds" && { echo "a node is unreachable: start llama-server and the tunnels first"; exit 1; }
[ "$(sort -u <<<"$builds" | wc -l)" = 1 ] || { echo "the nodes differ in slots or build"; exit 1; }
for d in coco cnn_dailymail dolly librispeech; do
  [ -e dataset/$d ] || { echo "missing dataset/$d"; exit 1; }
done
for t in "${TRACES[@]}"; do
  [ -f traces/phase2/$t.csv ] || { echo "missing traces/phase2/$t.csv"; exit 1; }
done
if ssh node-c7a 'ssh -o BatchMode=yes -o ConnectTimeout=5 node-m8g true' &&
   ssh node-c7i 'ssh -o BatchMode=yes -o ConnectTimeout=5 node-m8g true'; then
  TRANSPORT=direct
else
  TRANSPORT=relay
fi
say "KV copies: --transport $TRANSPORT"

exp1() {
  local folder=results/phase1/${C7I_PROFILE}__Qwen2.5-Omni-3B-Q8_0
  if [ -e "$folder" ]; then
    note "1 skipped: $folder already exists (remove a partial run first)"; return
  fi
  # amx: instructions in the binary, then the measured prefill rate of two 3,072-token prompts
  local count ms verdict
  count=$(ssh node-c7i 'for f in $(find ~/llama.cpp/build/bin -maxdepth 1 -name "libggml-cpu*.so"); do
            objdump -d "$f" | grep -cE "tdpbssd|tdpbf16ps|tileloadd"; done' | awk '{s += $1} END {print s + 0}')
  ms=$(python - "$C7I" <<'EOF' 2>/dev/null | tail -1
import sys
sys.path.insert(0, 'src')
from main import load_datasets
from split import complete, request_body
url, ds = sys.argv[1], load_datasets({'text'})
complete(url, request_body(ds, '03', 0, 8))
rates = []
for i in (1, 2):
    _, r, _ = complete(url, request_body(ds, '03', i, 1))
    rates.append(r['timings']['prompt_ms'] / r['timings']['prompt_n'])
print(f'{min(rates):.2f}')
EOF
)
  verdict=$(awk -v m="$ms" -v on=$AMX_ON_MS -v off=$AMX_OFF_MS 'BEGIN {
    if (m == "") print "unknown"; else if (m + 0 <= on) print "on"; else if (m + 0 >= off) print "off"; else print "unknown" }')
  note "1 AMX probe: ${count:-?} AMX instructions in libggml-cpu, prefill ${ms:-?} ms/token -> AMX $verdict"
  if [ "$verdict" = unknown ]; then
    note "1 skipped: AMX inconclusive"; return
  fi
  python src/benchmark.py --url $C7I --ssh node-c7i --node $C7I_PROFILE --output fixed
  python src/corun.py pairs --node $C7I_PROFILE --url $C7I --ssh node-c7i --runs 00 02 04 07 --repeats 5 --pool 60
  python src/corun.py pairs --node $C7I_PROFILE --url $C7I --ssh node-c7i --runs 00 03 06 08 \
    --pairs 00+03 00+06 00+08 03+06 03+08 06+08 --repeats 3 --pool 40
  python src/corun.py summarize results/interference/${C7I_PROFILE}__Qwen2.5-Omni-3B-Q8_0
  note "1 done (AMX $verdict)"
}

exp2() {
  if ! checked python src/split.py run --nodes "$NODES" --label aws-check2 --runs 00 04 --repeats 1 \
         --pairs c7a.2xlarge:m8g.xlarge --transport $TRANSPORT; then
    note "2 skipped: quick check printed ERROR/WARNING (see results/split/aws-check2)"; return
  fi
  python src/split.py run --nodes "$NODES" --label aws-p3 --runs 00 02 03 04 06 07 08 \
    --pairs c7a.2xlarge:m8g.xlarge c7a.2xlarge:c7i.2xlarge --transport $TRANSPORT
  python src/split_costs.py split results/split/aws-p3
  note "2 done"
}

exp3() {
  if ! checked python src/split_repeat.py --nodes "$NODES" --label aws-rep-check --answer m8g.xlarge \
         --other c7i.2xlarge --runs 01 --transport $TRANSPORT; then
    note "3 skipped: quick check printed ERROR/WARNING (see results/split/aws-rep-check)"; return
  fi
  python src/split_repeat.py --nodes "$NODES" --label aws-rep --answer m8g.xlarge --other c7i.2xlarge \
    --transport $TRANSPORT
  python src/split_repeat.py --nodes "$NODES" --label aws-rep --answer c7i.2xlarge --other m8g.xlarge \
    --transport $TRANSPORT
  # loaded run in its own folder: split_costs.py reuse does not separate idle and loaded rows
  python src/split_repeat.py --nodes "$NODES" --label aws-rep-load --answer c7i.2xlarge --other m8g.xlarge \
    --neighbour 00 --transport $TRANSPORT
  python src/split_costs.py reuse results/split/aws-rep
  python src/split_costs.py reuse results/split/aws-rep-load
  note "3 done"
}

exp4() {
  for t in "${TRACES[@]}"; do
    python src/main.py run --trace traces/phase2/$t.csv --nodes "$NODES" --policy adaptive \
      --cluster aws-p2 --adaptive-config config/adaptive-3node.json || note "4 $t failed"
  done
  note "4 done"
}

exp5() {
  python3 -c "import json,sys; n=json.load(open(sys.argv[1])); json.dump({'c7a.2xlarge': n['c7a.2xlarge']}, open('nodes.c7a-only.json', 'w'), indent=1)" "$NODES"
  for t in "${FIXED_TRACES[@]}"; do
    python src/main.py run --trace traces/phase2/$t.csv --nodes nodes.c7a-only.json --policy rr \
      --cluster c7a-only || note "5 $t failed"
  done
  note "5 done"
}

# running
for s in $STEPS; do
  say "=== experiment $s ==="
  "exp$s"
done
say "=== summary ==="
printf '  %s\n' "${SUMMARY[@]}"
say "log: $LOG"
