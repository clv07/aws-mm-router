# STRIDE: Stage-Aware Routing and Interference-Aware Disaggregation at the Edge

## Overview

We study multimodal LLM inference on heterogeneous CPU-based edge clusters using Qwen2.5-Omni-3B and llama.cpp. Our goal is to improve SLO attainment and inference efficiency through workload- and stage-aware routing.

- **Phase 1:** Profile hardware, modality, input size, quantization, and concurrency to identify performance bottlenecks and hardware preferences.
- **Phase 2:** Characterize cross-request interference, KV migration, and resident prefix reuse; build a stage-aware router with EP+D disaggregation, TPOT protection, and slot-aware KV reuse.
- **Evaluation:** Compare seven routing policies at three load levels. At 140% nominal load, Stage-Prefix improves overall SLO attainment from 30.04% (Stage) to 42.69%.

## Architecture

```text
Datasets → Traffic traces → Stage-aware router → llama-server workers
                                  ↑                    │
                         Offline profiles      Runtime feedback
```

The router predicts prompt and decode costs, scores candidate placements against SLOs, and dispatches or holds requests based on node and slot state.

| Policy         | Description                            |
| -------------- | -------------------------------------- |
| `least`        | Least-loaded baseline                  |
| `ect`          | Earliest completion time baseline      |
| `stage`        | Stage- and interference-aware routing  |
| `stage-split`  | Stage + EP+D disaggregation            |
| `stage-tpot`   | Stage + TPOT protection                |
| `stage-prefix` | Stage + resident prefix reuse          |
| `stage-both`   | Stage + TPOT protection + prefix reuse |

## Repository Structure

```text
src/
├── setup.sh, run.sh          # Environment and inference server
├── benchmark.py, experiment.sh # Hardware profiling
├── corun.py, split.py         # Interference and KV migration
├── profile_reuse.py           # Prefix reuse profiling
├── tracegen.py, main.py       # Trace generation and experiment runner
├── router/                   # Routing policies and slot state
└── loaders/                  # Dataset loaders
data/reuse/                   # Multi-turn contexts and media
patches/                      # llama.cpp profiling patch
traces/                       # Earlier traffic traces
results/                      # Profiles and experimental results
analysis/                     # Analysis scripts and notebooks
docs/                         # Detailed experiment guides
tests/                        # Tests
```

## 1. Setup Datasets

Run from the repository root on the router and on any node used for local profiling. Use Python 3.14 for the pinned dependencies.

```bash
git clone https://github.com/clv07/aws-mm-router.git
cd aws-mm-router
git checkout 2c3660f99b0e0f5d0cf3cdb9c41cc4188e809c67
./src/setup.sh --cpu --no-server
source .venv/bin/activate
```

The setup script downloads Dolly-15k, CNN/DailyMail, COCO, and Mini LibriSpeech into `dataset/`. Selected QuAC, VisDial, and Audio Dialogues contexts are included in [`data/reuse/`](data/reuse/).

## 2. Setup llama-server

Use three Ubuntu CPU instances and a separate router host:

| Worker      | CPU                         | vCPUs |    RAM | Router port |
| ----------- | --------------------------- | ----: | -----: | ----------: |
| c7a.2xlarge | AMD Genoa                   |     8 | 16 GiB |       18080 |
| c7i.2xlarge | Intel Sapphire Rapids (AMX) |     8 | 16 GiB |       18081 |
| m8g.xlarge  | ARM Graviton4               |     4 | 16 GiB |       18082 |

On each worker, clone the same revision and start the server:

```bash
CACHE_RAM=0 SLOTS=2 CTX=8192 ./src/run.sh qwen Q8_0
curl -fsS http://127.0.0.1:8080/health
```

The script builds llama.cpp (`8642541b2`), applies the profiling patch, and downloads the model. Each worker has two 4096-token slots.

Configure SSH aliases and node-to-node access as described in the [cluster access guide](docs/cluster-access.md). On the router:

```bash
ssh -fNT -L 18080:127.0.0.1:8080 node-c7a
ssh -fNT -L 18081:127.0.0.1:8080 node-c7i
ssh -fNT -L 18082:127.0.0.1:8080 node-m8g
for port in 18080 18081 18082; do
    curl -fsS "http://127.0.0.1:$port/health" || exit 1
done
```

## 3. Reproduce Experiments

### Characterization

Use the checked-in profiles or regenerate them following the experiment guides:

- [Hardware and workload profiling](docs/baseline-benchmark.md)
- [Cross-request interference](docs/phase2-interference.md)
- [KV migration](docs/phase2-split.md)
- [Prefix reuse profiling](docs/routing-tpot-prefix-mvp.md)

### Routing evaluation

Replay the committed traces and use the original profiles to reproduce the 21-run evaluation (900-second Poisson arrival window, seed 1, natural output).

On the router, with the virtual environment active:

```bash
NODES=results/routing-split/nodes.aws-amx.json
EXP=results/7-policies
mkdir -p results/reproduction/logs

set -euo pipefail
for load in 0.6 1.0 1.4; do
    for policy in least ect stage stage-split stage-tpot stage-prefix stage-both; do
        python -u src/main.py run \
            --nodes "$NODES" \
            --trace "$EXP/traces/mixed-load${load}-s1.csv" \
            --policy "$policy" --cluster reproduction \
            --seed 1 --output natural \
            --reuse-profile "$EXP/profiling/pilot.csv" \
            2>&1 | tee "results/reproduction/logs/${load}-${policy}.log"
    done
done
```

Run policies sequentially on an otherwise idle cluster. The same traces and SLO targets are used for every policy; measured latencies may vary between runs.

## 4. Results

| Directory                                                    | Contents                      |
| ------------------------------------------------------------ | ----------------------------- |
| [`results/phase1/`](results/phase1/)                         | Hardware profiles             |
| [`results/interference/`](results/interference/)             | Interference matrices         |
| [`results/split/`](results/split/)                           | KV migration measurements     |
| [`results/7-policies/profiling/`](results/7-policies/profiling/) | Prefix reuse profiles         |
| [`results/7-policies/routing/`](results/7-policies/routing/) | Final seven-policy evaluation |
| [`results/7-policies/report/`](results/7-policies/report/)   | Interactive HTML report       |

Start with [`summary_dialogue.csv`](results/7-policies/routing/summary_dialogue.csv) for overall SLO attainment, latency, throughput, and cost. Request-level data are in `requests_dialogue.csv`, additional telemetry in `requests_extra.csv` and `node_samples.csv`, and KV migration records in `splits.csv`.

New replay results are appended to `results/routing/`. Filter by `cluster` and `run_id` to separate new runs from existing results. Download and open [`router_report.html`](results/7-policies/report/router_report.html) locally to explore the original evaluation.