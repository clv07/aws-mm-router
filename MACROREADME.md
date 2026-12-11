# Macrobenchmark for the team router

We built a workload and replay pipeline to answer two questions: which of our six selected routing policies meets latency targets most often on a mix of real text, image and audio requests, and do the prefix-aware policies make follow-up turns faster? Every policy runs through the team’s existing `src/main.py run` on the same arrivals, prompts, and deadlines at each load. The benchmark is implemented. The AWS comparison is pending.

## Components and where to make changes

| Component | What it does | Code |
|---|---|---|
| Workload settings | Defines the class mix, loads, seeds, session counts, and policy order. Start here to change the experiment. | [macro_config.py](src/macro_config.py) |
| Catalog and profiles | Builds a reproducible catalog with separate profiling and replay pools. Measures class costs on each node to size the workload and set latency targets. | [catalog.py](src/catalog.py), [macro_profile.py](src/macro_profile.py) |
| Conversation manifest and pilot | Selects CoQA stories outside the catalog. Measures each turn cold on all three nodes and checks which nodes can reuse a cached prefix. | [macro_dialogues.py](src/macro_dialogues.py), [macro_pilot.py](src/macro_pilot.py) |
| Trace builder | Converts Azure timestamps to seconds, assigns requests to arrivals, and inserts complete three-turn sessions. Writes a trace CSV and a JSON file recording its inputs and realized counts. | [macro_azure.py](src/macro_azure.py), [macro_trace.py](src/macro_trace.py) |
| Replay and queue | Registers the macro classes for the duration of a replay, then restores the team registries. Schedules each policy and checks the pilot, capabilities, and manifest hashes before each conversation run. | [macro_core.py](src/macro_core.py), [macro_run.py](src/macro_run.py), [macro_queue.py](src/macro_queue.py) |
| Analysis | Joins requests to their trace, scores latency targets, and pairs each policy’s results with the same requests under `stage`. | [macro_analyze.py](analysis/phase2/macro_analyze.py), [macro_tables.py](analysis/phase2/macro_tables.py) |

## What each request contains

The base mix is **50% image requests, 25% CoQA, and 25% ShareGPT**. These are sampling weights before the conversation overlay. Realized counts vary with trace length and seed.

| Run ID | Request |
|---|---|
| 20 | A VQAv2 question about one COCO image. This accounts for two thirds of the image mix. |
| 05, 06 | The team’s existing two-image and four-image COCO description requests, each one sixth of the image mix. |
| 21 | One independently replayed CoQA question with its story and earlier gold answers as context. |
| 22, 23, 24 | A ShareGPT user turn with its history. Short, medium, and long classes use prompt-length boundaries of 256 and 1,024 tokens and the catalog’s observed class proportions. |
| 25 | Three separately scheduled CoQA requests from one story. Each carries the history through the current question. |


Runs 25 (CoQA), 10 (VisDial) and 11 (Audio Dialogues) each use five contexts and three separately scheduled turns per context. Each follow-up resends the story, image or clip and the preceding published questions and answers. The team trace replaces 15 VQA positions with VisDial and 30 CoQA positions with CoQA/audio sessions. ShareGPT and the ordinary COCO description requests retain their original inputs.

All three turns must have compatible cold measurements on all three nodes, including at least two output tokens for each turn. Five eligible contexts per dataset are required. Context selection is deterministic and independent of warm gains. Dialogue completion and TTFT targets use 4× the fastest cold time for that turn and metric. TPOT uses 3× the fastest cold decode time per output token.

## Arrival trace and run design

The **Azure LLM Inference Trace 2023, Conversation stream** supplies arrival timing. Request content comes from the datasets above. Following Preble’s consecutive-window method, we take `N + 1` timestamps from offset 200, shift the window to start at zero, and apply one scale factor to fit 900 seconds. The extra timestamp marks the end of the window. This preserves relative gaps while adapting the production arrival rate to our cluster.

We size each trace with `N = round(load × estimated base-mix capacity × 900)`. **Trace seed 1** selects the catalog block, request classes, and conversation positions. The Azure window starts at the same offset for both loads. Separately, seed 291 fixes the catalog and story selection, and the queue passes seed 0 to the router for tie-breaking.

| Nominal load | Requests at estimated base capacity of 0.2 req/s | Sessions | Follow-ups | Conversation share |
|---|---:|---:|---:|---:|
| 1.0 | 180 | 15 | 30 | 25% |
| 1.4 | 252 | 15 | 30 | 18% |

The base capacity is calculated before adding the dialogue turns. Both loads use the same contexts. The sidecars beside `traces/macro/team-mixed-azure-*.csv` record realized counts, cold encoder measurements, hashes and scaling. Six sequential replays at each load give 12 jobs, ordered ect, stage, stage-tpot, stage-prefix, stage-both and stage-split. The three hours of scheduled arrivals exclude profiling, smoke tests, setup, backlog and retries. See [Running the experiment](#running-the-experiment).

## How to read the results

Start with `overall_slo_attainment` in `macro_headline.csv`. The denominator is all scheduled requests in each complete run. The team runner counts a pass only for a successful request meeting completion, TTFT and TPOT targets; missing required measurements fail. The secondary TTFT + applicable TPOT metric exempts answers under four tokens from TPOT. Latency includes router wait once. Attainments and paired differences are fractions; multiply a difference by 100 to report percentage points.

Raw rows go to `results/macro-team-mixed/requests_dialogue.csv` and `summary_dialogue.csv`. The analysis writes the following tables to its `--out` directory.

| Table | What to look for |
|---|---|
| `macro_headline.csv` | Headline and overall SLO attainment, plus median and p95 end-to-end latency and TTFT per load and policy. |
| `macro_paired.csv` | **Policy minus stage** on the same request IDs over the full trace. A positive attainment difference favors the policy. The 95% interval resamples 60-second arrival blocks. |
| `macro_team_slo.csv` | Whether a gain holds across classes or comes mainly from one request type. |
| `macro_conversations.csv` | Compare first-turn and follow-up TTFT alongside follow-up cache hits, cached tokens, and overlap with the previous turn. |
| `macro_conversations_by_dataset.csv` | Per-modality counts and TTFT, observed cache hits, successful zero/positive/unknown encoder measurements, and zero follow-ups with matched positive cold encoding. Split transfers are counted separately. |
| `macro_router_error.csv` | How far the router’s predicted end-to-end time was from the observed time. |
| `macro_splits.csv` | Transfer frequency and cost per trace and class, including zero-transfer runs. |

By default the comparison uses complete runs. Check `macro_excluded.csv` if a policy is missing after an interrupted queue.

## Limits on interpretation

- **Conversation realism.** Follow-ups arrive on a fixed schedule and resend gold answers. A follow-up can arrive before its predecessor finishes, and its prompt can differ from the model’s actual answer. Read the overlap share alongside the hit rate.
- **Coverage.** Each modality has five distinct contexts and ten follow-ups per load. Report counts alongside fractions. The selected Azure windows have near-Poisson variability, which limits conclusions about bursts.
- **Evidence.** One arrival window and five contexts per modality make per-modality performance differences descriptive. Report positive encoder times and missing telemetry explicitly. A node needs pilot-verified slot control to receive prefix credit. Real cache behavior still needs cluster validation.
- **Policy-specific behavior.** A `stage-split` cache hit can come from restoring transferred KV. Also, only the five stage policies enforce the 1,200-second drain limit. Report any timeout when comparing them with `ect`.

## Running the experiment


Use the repo venv on the router (`source .venv/bin/activate`). Local validation uses synthetic pilot and Phase 1 timings; observed cache behavior requires live nodes. On a fresh checkout, prepare the catalog with `python src/catalog.py download` and `python src/catalog.py build`, then check it with `python src/catalog.py stats`. Verify the frozen catalog and build the pinned CoQA stories if missing.

```bash
python src/macro_azure.py fetch
python src/macro_azure.py convert
python src/macro_dialogues.py build
python src/macro_dialogues.py verify
python src/macro_dialogues.py build-mixed
python src/macro_dialogues.py verify-mixed
PYTHONPATH=src:analysis/phase2 python -m pytest -q tests analysis/phase2
```

The following steps are for an authorized cluster run. Use `results/macro/nodes-amx.json` and its three server URLs, two slots per server, identical model/build/settings, patched encoder telemetry, image/audio support and working direct split transport. Start the team's server on each node with `CACHE_RAM=0 SLOTS=2 CTX=8192 ./src/run.sh qwen Q8_0`. Verify every referenced Phase 1 and interference folder. If base workload profiles are missing, profile each named node with its own URL and folder prefix; for example:

```bash
python src/macro_profile.py --runs 20 21 22 23 24 05 06 --repeats 20 --concurrency 1 --output natural --save-answers --node c7a.2xlarge-macro --url http://127.0.0.1:18080
```

Repeat for `c7i.2xlarge-macro` at port 18081 and `m8g.xlarge-macro` at port 18082. The full node view must include at least three usable solo stage rows per ordinary class per node. The conversation pilot measures dialogue costs. Use a fresh mixed output folder for a new campaign; keep previous results and pilots available for reproducibility.

```bash
python src/macro_pilot.py run
python src/macro_pilot.py merge
python src/macro_queue.py traces --tier team
python src/macro_queue.py plan --tier team --out results/macro-team-mixed/jobs.json
python src/macro_queue.py run results/macro-team-mixed/jobs.json --dry-run
```

Inspect both trace sidecars. Each needs the same five context IDs per dataset, 45 turns, 30 follow-ups, and compatible cold measurements on every node. The pilot uses warm, wrong-slot and disabled-cache controls. A valid warm pass can still perform encoding; keep that observation. A missing cold measurement can exclude a context. If fewer than five qualify or global slot control fails, inspect the node/turn diagnostics before running. Check the 12 distinct dry-run commands, loads and pinned inputs. Finish profiling before generating the traces. A change to a Phase 1 profile or interference matrix, including the appearance of a previously missing file, requires rebuilding both traces and replanning. Dry runs skip shutdown commands.

For a short live smoke, find a prefix containing a full VisDial and Audio Dialogues session. Replay that prefix with a prefix policy and split transport into separate smoke results. Confirm the expected contexts and encoder telemetry from the request and split logs.

```bash
trace=traces/macro/team-mixed-azure-load1-s1.csv
n=$(python - "$trace" <<'PY'
import csv, sys
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
print(max(next(i for i,r in enumerate(rows,1) if r['dataset']==d and r['turn_id']=='2')
          for d in ('visdial','audio-dialogues')))
PY
)
for policy in stage-prefix stage-split; do
    extra=()
    if [[ $policy == stage-split ]]; then extra=(--split-transport direct); fi
    python src/macro_run.py run --trace "$trace" --nodes results/macro/nodes-amx.json \
        --policy "$policy" --runner team --cluster mixed-smoke --requests "$n" \
        --out-dir results/macro-mixed-smoke --manifest-dir dataset/reuse-macro-mixed \
        --reuse-profile results/macro-team-mixed/pilot/pilot.csv --max-drain-s 1200 "${extra[@]}"
done
```

After a successful smoke, use the verified full job file. Run the queue in a persistent terminal on the router and inspect `results/macro-team-mixed/queue.log`. The default queue leaves instance lifecycle to the operator. Only provide an explicitly authorized shutdown command. Following completion:

```bash
python src/macro_queue.py run results/macro-team-mixed/jobs.json
python analysis/phase2/macro_analyze.py --batches results/macro-team-mixed \
    --traces traces/macro --nodes results/macro/nodes-amx.json --out results/macro-team-mixed/analysis
```

Compare `overall_slo_attainment` and `overall_slo_attainment_diff` within each nominal load. In `macro_conversations_by_dataset.csv` the encoder count denominator is successful turns, the cache-hit denominator is turns with a valid observation, and missing encoder telemetry is explicit. The dataset table counts split attempts separately from successful restores. A zero on the split destination can reflect restored KV; the recorded request encoder time combines both legs. Report the number of unsplit follow-ups with positive cold encoding, a measured live zero and an observed cache hit. A fixture dry run supplies no live encoder evidence.

## Sources

- Arrival data and replay method: [Microsoft Azure LLM Inference Dataset 2023 (CC BY 4.0)](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md) and [Preble](https://github.com/WukLab/preble).
- Image questions and images: [VQA v2](https://visualqa.org/download.html) and [COCO](https://cocodataset.org/).
- Reading conversations and chat prompts: [Stanford CoQA](https://huggingface.co/datasets/stanfordnlp/coqa) and [ShareGPT Vicuna Unfiltered](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered).

- The existing [VisDial and Audio Dialogues manifest](data/reuse/manifest.jsonl) and [dataset provenance](docs/routing-tpot-prefix-mvp.md) identify the image and audio examples.
