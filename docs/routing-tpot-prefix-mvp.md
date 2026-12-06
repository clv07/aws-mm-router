# Stage router TPOT and resident prefix MVP

The archived AMX-on comparison uses the Dec 3 c7i Phase 1 profile and interference matrix from commit 2e261eb. The same 220 requests at nominal 120% load were replayed for all three policies with seed 1. [Simulation inputs](../results/tpot-prefix/simulation-nodes.json) and [raw results](../results/tpot-prefix/simulation/summary.csv) are committed.

| Policy | All SLOs | TTFT SLO | TPOT SLO | Chat all SLOs | p95 TTFT |
| --- | ---: | ---: | ---: | ---: | ---: |
| ECT | 27.7% | 40.5% | 68.6% | 31.3% | 107.57 s |
| Stage | 37.3% | 68.2% | 55.9% | 41.7% | 45.01 s |
| Stage-TPOT | 39.1% | 70.5% | 52.7% | 45.2% | 71.06 s |

The configured tunnels on ports 18080-18082 refused connections, and the SSH node aliases were unavailable on the development host. Live prefix support and the four-policy comparison are pending. Cache counts in the local tests are fixture values. The checked-in manifest contains five [QuAC](https://quac.ai/) validation passages under CC BY-SA 4.0 with the original question and reference answer IDs. VisDial image provenance and access remain pending. The published [Audio Dialogues](https://audiodialogues.github.io/) QA is LLM-generated, which conflicts with the plan's native non-generated QA requirement. Ordinary COCO and LibriSpeech workloads are available through their existing loaders.

## AWS smoke test

Use the c7a.2xlarge, c7i.2xlarge and m8g.xlarge setup with the same Qwen2.5-Omni-3B Q8_0 build, two slots and 8192 total context on all servers. Confirm AMX on the c7i using the llama-server startup log. On each dedicated benchmark node:

```bash
CACHE_RAM=0 SLOTS=2 CTX=8192 ./src/run.sh qwen Q8_0
```

On the router host, configure the SSH aliases and local forwards 18080, 18081 and 18082 to the respective servers' loopback port 8080. See the [cluster runbook](routing-cluster-runbook.md) for SSH setup. Confirm all three endpoints before profiling:

```bash
for port in 18080 18081 18082; do
  curl -fsS "http://127.0.0.1:$port/health" || exit 1
done
```

Run the commands below from the repository root with the client Python dependencies installed. The pilot clears slots on idle servers, collects paired cold and warm text timings, and validates wrong-slot and cache-off controls. Continue after every node reports verified text reuse in `capabilities.json`.

```bash
NODES=results/tpot-prefix/simulation-nodes.json
PILOT_DIR=results/tpot-prefix/aws-pilot
python src/profile_reuse.py --nodes "$NODES" --cache-ram-zero --out-dir "$PILOT_DIR"

python src/tracegen.py make --nodes "$NODES" --rate 0.05 --duration 600 \
  --seed 1 --mix text=100 --requests 6 --reuse-ratio 1 \
  --reuse-profile "$PILOT_DIR/pilot.csv" --out traces/reuse-smoke.csv

python src/main.py run --nodes "$NODES" --trace traces/reuse-smoke.csv \
  --policy stage-prefix --cluster aws-p2-amx --seed 1 --output natural \
  --reuse-profile "$PILOT_DIR/pilot.csv"
```

Check that the smoke trace contains dialogue turns and compare reserved slots, actual slots, predicted cached positions and observed cached positions in `results/routing/requests_stage.csv`. A blank observed count means the final telemetry could not establish it. A run can validly choose a cold node despite a resident match. The live router polls resident slot metadata before granting warm credit. This adds a server round trip on events involving retained state.

For a matched mixed run, generate a new trace once with `--mix default --load 1 --requests 72 --duration 900 --reuse-ratio 0.5` and the same seed and pilot file. The JSON sidecar reports the realized request and follow-up counts. Install the original datasets on the router host for arrivals left unchanged by the dialogue overlay. Replay the same CSV sequentially with `stage`, `stage-tpot`, `stage-prefix`, and `stage-both`. The runner clears idle slots before warmup when given a pilot file. Keep the raw CSV and pilot artifacts with the run logs. The current pilot only grants text reuse.
