# Macrobenchmark for the team router

We built a workload and replay pipeline to answer two questions: which of our seven routing policies meets latency targets most often on a mix of real image and text requests, and do the prefix-aware policies make follow-up turns faster? Every policy runs through the team’s existing `src/main.py run` on the same arrivals, prompts, and deadlines at each load. The benchmark is implemented. The AWS comparison is pending.

## Components and where to make changes

| Component | What it does | Code |
|---|---|---|
| Workload settings | Defines the class mix, loads, seeds, reuse ratio, and policy order. Start here to change the experiment. | [macro_config.py](src/macro_config.py) |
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


**Why a separate conversation class?** Independent QA requests give a prefix-aware router little shared history to exploit. For run 25, turn two sends `story + Q1 + gold A1 + Q2`. A node that served turn one may still hold the shared prefix. The manifest contains 20 candidate stories. A story is eligible only when all three turns have usable cold measurements on every node, including at least two output tokens per turn.

`--reuse-ratio 0.8` applies to **run-21 positions**. The builder replaces eligible positions in groups of three and preserves turn order. This targets about 20% conversation requests overall, comparable to the team’s earlier seven-policy run. For these turns, completion and first-token deadlines are 4× the fastest measured cold time for the corresponding metric. The per-token target uses its own 3× multiplier.

## Arrival trace and run design

The **Azure LLM Inference Trace 2023, Conversation stream** supplies arrival timing. Request content comes from the datasets above. Following Preble’s consecutive-window method, we take `N + 1` timestamps from offset 200, shift the window to start at zero, and apply one scale factor to fit 900 seconds. The extra timestamp marks the end of the window. This preserves relative gaps while adapting the production arrival rate to our cluster.

We size each trace with `N = round(load × measured capacity × 900)`. **Trace seed 1** selects the catalog block, request classes, and conversation positions. The Azure window starts at the same offset for both loads. Separately, seed 291 fixes the catalog and story selection, and the queue passes seed 0 to the router for tie-breaking.

| Load | Purpose | Estimated requests | Estimated sessions / follow-ups |
|---|---|---:|---:|
| 1.0 | At measured capacity | 180 | 12 / 24 |
| 1.4 | Above measured capacity | 252 | 16 / 32 |

Estimates assume 0.2 requests/s and enough usable stories. Use the JSON beside each CSV in `traces/macro/` for actual counts and the Azure scale factor.

**14 planned runs:** one replay per policy per load, with all of load 1.0 completed first. Policy order is `least`, `ect`, `stage`, `stage-tpot`, `stage-prefix`, `stage-both`, then `stage-split` because it saves and restores slots. Profile the classes, run and merge the conversation pilot, build both traces, then smoke-test before the comparison. Use the team’s server configuration throughout so pilot measurements apply at replay: `CACHE_RAM=0 SLOTS=2 CTX=8192 ./src/run.sh qwen Q8_0`.

## How to read the results

Start with `macro_headline.csv`. A successful request meets the headline target when it meets its **time to first token (TTFT)** deadline and its applicable **time per output token (TPOT)** target. Answers shorter than four tokens are exempt from TPOT. A missing required measurement counts as a miss. Latency starts at arrival and includes router wait once.

Raw rows for these runs go to `results/macro-team/requests_dialogue.csv` and `summary_dialogue.csv`. The analysis writes the following tables to its `--out` directory.

| Table | What to look for |
|---|---|
| `macro_headline.csv` | Headline and overall SLO attainment, plus median and p95 end-to-end latency and TTFT per load and policy. |
| `macro_paired.csv` | **Policy minus stage** on the same request IDs over the full trace. A positive attainment difference favors the policy. The 95% interval resamples 60-second arrival blocks. |
| `macro_team_slo.csv` | Whether a gain holds across classes or comes mainly from one request type. |
| `macro_conversations.csv` | Compare first-turn and follow-up TTFT alongside follow-up cache hits, cached tokens, and overlap with the previous turn. |
| `macro_router_error.csv` | How far the router’s predicted end-to-end time was from the observed time. |
| `macro_splits.csv` | Transfer frequency and cost per trace and class, including zero-transfer runs. |

By default the comparison uses complete runs. Check `macro_excluded.csv` if a policy is missing after an interrupted queue.

## Limits on interpretation

- **Conversation realism.** Follow-ups arrive on a fixed schedule and resend gold answers. A follow-up can arrive before its predecessor finishes, and its prompt can differ from the model’s actual answer. Read the overlap share alongside the hit rate.
- **Coverage.** Only CoQA has follow-ups, so reuse is text-only. The mix has no audio. The selected Azure windows have near-Poisson variability, which limits conclusions about bursts.
- **Evidence.** One seed and roughly 12–16 sessions per trace give limited evidence for small policy differences. A node needs pilot-verified slot control to receive prefix credit. Real cache behavior still needs cluster validation.
- **Policy-specific behavior.** A `stage-split` cache hit can come from restoring transferred KV. Also, only the five stage policies enforce the 1,200-second drain limit. Report any timeout when comparing them with `least` and `ect`.

## Sources

- Arrival data and replay method: [Microsoft Azure LLM Inference Dataset 2023 (CC BY 4.0)](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md) and [Preble](https://github.com/WukLab/preble).
- Image questions and images: [VQA v2](https://visualqa.org/download.html) and [COCO](https://cocodataset.org/).
- Reading conversations and chat prompts: [Stanford CoQA](https://huggingface.co/datasets/stanfordnlp/coqa) and [ShareGPT Vicuna Unfiltered](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered).
