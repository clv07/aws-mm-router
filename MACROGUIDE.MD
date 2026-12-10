# Macrobenchmark guide

> The macrobenchmark on the final router (7 policies, CoQA conversations, Azure 2023 arrivals) is described in [`MACROREADME.md`](MACROREADME.md).

This guide covers how the macrobenchmark was built, why it looks the way it does, how to run it,
and how to change it. The full plan is [`docs/macrobenchmark-plan.md`](docs/macrobenchmark-plan.md) (§7 is the implementation spec);
the reasons behind all 26 decisions are in [`docs/macrobenchmark-design.md`](docs/macrobenchmark-design.md), and the background
concepts in [`docs/macrobenchmark-lesson.md`](docs/macrobenchmark-lesson.md).

**The macrobenchmark is self-contained.** It does not edit any shared file: `src/main.py`, `tracegen.py`,
`router.py`, `benchmark.py`, `quality.py`, `split.py` and `analysis/phase2/analyze.py` are exactly as on
`main`. It has its own entry scripts (`macro_profile.py`, `macro_trace.py`, `macro_run.py`,
`macro_analyze.py`) that call the unchanged Phase 1/2 functions, and every connection to them sits in
one adapter file, `src/macro_core.py` (§3.1). Phase 1 and Phase 2 behave exactly as before, and merging a
teammate's branch cannot conflict with the macrobenchmark.

**Status (2026-12-07).** The code, catalog and local tests are done (§6). A clean copy of exactly the files in git, with `dataset/` downloaded from scratch, rebuilds the identical catalog (sha256 `9562005389c6…`) and passes the whole suite and the dry run.

The checks in the table below ran **before** the refactor into self-contained scripts. That version used
edited core files with the same logic. On identical inputs the refactored code reproduces the old outputs
exactly: 7 macro and bridge traces (byte-identical), simulator runs with every policy (`--service token`
and `sample`), capacity, and every analysis table (§6). The server-side checks ran
against a **real llama-server** with the cluster's exact build (`b11960-8642541b2` + the stage-profiling
patch, Qwen2.5-Omni-3B Q8_0 + Q8_0 mmproj, 2 slots × 4,096) on a laptop (Apple Metal):

| Check | Result |
|---|---|
| `catalog.py verify`, 200 catalog requests | 0 mismatches (server − estimate = 0 for every request) |
| `macro-score`, 200 VQA + 200 CoQA | VQA accuracy **0.833**, CoQA F1 **0.754**, 0 token mismatches, median answers 2 / 4 tokens |
| profiling, runs 20–24, 03, 05, 06 | all ok (e.g. 03: 3,091 prompt tokens as in Phase 1) |
| live `run`, rr / ect / ect-token on a 58-request S1 trace (three node entries pointing at that one server) | 58/58 ok per policy; the analysis writes every table; load-generator lateness p99 ≈ 10 ms |
| `--timeout 3` with 4 long requests on 2 slots | all 4 cancelled, including the 2 still queued on the server; slots idle within 2 s |

These numbers come from a laptop GPU, not the cluster's CPUs: use them as reference values, never as
results. Nothing has run on AWS yet: profiling on the three nodes, `macro-agree`, the pilot and every
live tier are still to do, in the order of §4. Rerun `catalog.py verify` and `macro-score` on the c7a too
(CPU answers can differ slightly from Metal; expect VQA ≈0.8 and CoQA F1 ≈0.75).

---------------------------------------------------------------------------------------------------

## 1. At a glance

- **Goal.** Route realistic multimodal traffic across the three-node CPU cluster (c7a.2xlarge with
  2 slots, c7i.xlarge with 1 slot, m8g.xlarge with 2 slots; Qwen2.5-Omni-3B Q8_0, llama.cpp
  `8642541b2`, 4,096-token slots, 128-token answer cap). Then answer three questions:
  - **M1:** does Phase 2's policy ranking hold on real requests?
  - **M2:** how good are `ect`'s predictions?
  - **Input length:** what is knowing the input length worth? This is `ect-token` vs `ect`.
- **Requests come only from real datasets.** Nothing is generated.

  | Run | Class | Source | What one request is |
  |---|---|---|---|
  | 20 | `vqa` q | VQAv2 val questions on COCO val2017 photos | 1 photo + question + "Answer the question using a single word or phrase." |
  | 05 | image-2 | COCO val2017 (Phase 1 run, reused) | 2 photos + "Describe the image or images concisely." |
  | 06 | image-4 | COCO val2017 (Phase 1 run, reused) | 4 photos, same prompt |
  | 21 | `coqa` turn | CoQA (stanfordnlp/coqa) | story + earlier questions with gold answers + one question |
  | 22/23/24 | `sharegpt` s/m/l | ShareGPT V3 (anon8231489123/ShareGPT_Vicuna_unfiltered) | one real user turn with its history; class by prompt tokens <256 / 256–1,023 / 1,024–3,584 |
  | 03 | CNN/DM 3,072 (S2 only) | Phase 1 run, reused | a 3,072-token article |

- **Main mix (S1).** 50% image, 50% text.
  - **Image half:** VQA 2/3, image-2 1/6, image-4 1/6.
  - **Text half:** CoQA 1/2, ShareGPT 1/2, with ShareGPT split s/m/l by its natural shares (0.4475 / 0.3128 / 0.2397).
- **Long-context mix (S2).** ShareGPT-l, CNN/DM 3,072 and image-4 at 10% each. The other 70% is the S1 mix without those classes.
- **Deadlines.** Each deadline is a factor × the fastest node's solo end-to-end time: VQA, image-2, image-4, CoQA, ShareGPT-l and CNN/DM ×4; ShareGPT-s/m ×3. TTFT uses the same factors. TPOT is ×3, except VQA and CoQA get no TPOT target because their answers are 1–3 tokens.
- **Runs.** 15-minute arrival windows × seeds 1–3. Policy order is rotated per seed. Each seed uses its own disjoint block of catalog requests.
- **Statistics.**
  - Results are pooled over seeds.
  - 95% CIs come from resampling 60-second arrival blocks within each seed.
  - Policies are compared request by request on identical traces.
  - Classes under the floor (100 requests, 30 for ShareGPT-l) get median/p90 instead of p95 and a `low_n` label.

---------------------------------------------------------------------------------------------------

## 2. How the requests were built: the catalog

Every request lives in one frozen file, `dataset/catalog/catalog.jsonl`: 7,750 rows, 5 classes × (50 profiling + 1,500 trace).
- `src/catalog.py build` builds it deterministically from the downloaded sources. Rebuilding gives the same sha256; `tests/test_catalog_rebuild.py` checks this.
- `results/macro/catalog.lock.json` is tracked in git (`dataset/` is not). It records the sha256 of every source file and of the catalog. A build that doesn't reproduce it stops with an error, so every teammate replays the same requests.

### Sources (pinned)
| Source | Where | Pin |
|---|---|---|
| VQAv2 val questions + annotations | visualqa.org zips → `dataset/vqav2/` | sha256 in the lock file |
| COCO val2017 images | `dataset/coco/val2017/` (Phase 1's set; `catalog.py download` fetches it if missing) | not hashed: `build` checks every image exists, and `verify` checks the token counts (which depend on each image's size) |
| CoQA | HF `stanfordnlp/coqa` parquet → `dataset/coqa/` | revision `0d9e9952…` |
| ShareGPT | HF `anon8231489123/ShareGPT_Vicuna_unfiltered`, `ShareGPT_V3_unfiltered_cleaned_split.json` | revision `192ab218…` |
| Tokenizer + image processor | HF `Qwen/Qwen2.5-Omni-3B` → `dataset/tokenizer/` | revision `f75b40e3…` (`TOKENIZER_REVISION`) |

### Per-source rules (`src/catalog_sources/<name>.py`)
- **VQAv2 (`vqav2.py`).**
  - Uses questions whose image is in val2017: 26,333 questions on all 5,000 photos. One question per photo is drawn with a seed.
  - The reference keeps the 10 human answers.
  - Scored with the official VQA accuracy: min(1, matches/3) averaged over the 10 leave-one-out subsets. The official normalization (contractions, number words, articles, punctuation) is applied to both the prediction and the answers.
- **CoQA (`coqa.py`).**
  - One turn t per story, chosen uniformly.
  - The prompt is the story with question 0, then alternating gold answer / question up to question t.
  - The reference is gold answer t. Scoring is SQuAD token F1 against that single gold answer, so it reads lower than the official multi-reference CoQA F1.
  - Validation has only 500 stories, fewer than three seed blocks need, so the train split (7,199 stories) is added.
  - The profiling pool is drawn from train, so all 500 validation turns stay in the trace pool, spread evenly over the three seed blocks (about 170 each).
  - The F1 check scores validation turns only, because the model may have seen train.
- **ShareGPT (`sharegpt.py`).**
  - Picks one user turn k per conversation. Turns 0..k must alternate user/assistant, and turn k must be non-empty and English (`langdetect`, seeded).
  - Messages are turns 0..k. The oldest user/assistant pairs are dropped until the prompt is ≤3,584 tokens.
  - The class comes from the final token count.
  - The real assistant reply's length is kept for statistics only and is never shown to the router.
  - 54,148 of 94,145 records are usable. Most of the rest are continuation chunks that start with an assistant turn (see §8, item 4).
  - `group_id` is the original conversation id (the `_<n>` chunk suffix is stripped), so no conversation appears in both splits.

### Token counts
`src/macro_tokens.py` counts prompt tokens exactly as llama-server does:
- Qwen chat template with the default system prompt "You are a helpful assistant.".
- Images: the image processor's `smart_resize` grid (28-px factor, round-based), plus 10 extra tokens per image that llama-server's mtmd adds.
- This was checked against Phase 1's server-reported counts and matches exactly for every measured image and text request (`tests/test_tokens_catalog.py`).
- `catalog.py verify --url …` repeats the check on 200 catalog requests against a live server. **Run it on AWS before profiling.**

### Splits (no leakage)
- **Profiling pool:** 50 per class, spread evenly over prompt lengths. Index 0 is the warm-up.
- **Trace pool:** the rest, shuffled, capped at 1,500. Index 0 is the warm-up. Indices 1..1,498 are split into three disjoint blocks of 499, one per evaluation seed.
- A trace that needs more requests than its block holds is an error; seeds beyond 3 need `--allow-reuse`.
- No group (photo, story, original conversation) is in both splits, across all classes.
- Reused Phase 1 runs (03/05/06) take inputs from 1,000 × seed upward, never the profiled inputs. 05 uses offsets 0–399 of the block and 06 uses 400–999, so no photo is in both.

---------------------------------------------------------------------------------------------------

## 3. Code map

| File | What it does |
|---|---|
| `src/macro_config.py` | **Every switchable decision**: sources, templates, boundaries, pools, mixes, deadlines, loads, seeds, tiers, statistics, paths |
| `src/macro_core.py` | **The only connection to the Phase 1/2 code** (§3.1): run ids 20–24, `FAMILY`, profile view, `ect-token`, request limits, answer saving, `check_hooks()` |
| `src/catalog.py` | `download`, `build`, `stats`, `show`, `verify` |
| `src/catalog_sources/` | one adapter per dataset: `load`, `build(record, rng)`, `score` |
| `src/macro_tokens.py` | prompt-token estimator |
| `src/loaders/catalog.py` | `CatalogDataset(workload, split)` → OpenAI payloads (images become data URLs at request time) |
| `src/macro_profile.py` | profiling into `<node>-macro` folders with Phase 1's `benchmark.run_pass`. `--runs phase1\|macro\|<ids>`; `--save-answers` writes `answers_v2.jsonl` |
| `src/macro_trace.py` | `make` (mixes `macro`, `macro-long`, `macro-text-heavy`, `macro-image-heavy`; `--slo macro`; `--no-tpot`), `bridge`, `capacity`, `describe`; arrival shapes come from `tracegen.py` |
| `src/macro_run.py` | `run`: live replay with `main.replay`, plus `--timeout`, `--max-drain`, `--force`, a slot check against `/props`, and refusal of duplicate runs. `sim`: `main.sim_policy` with `--deadlines trace` and `--service token` |
| `src/macro_quality.py` | `macro-score` (VQA accuracy, CoQA F1, token check) and `macro-agree` (cross-node agreement) |
| `src/macro_queue.py` / `.sh` | builds a tier's traces, plans job lists, runs them unattended (`macro_run.py run` per job), shuts the nodes down |
| `analysis/phase2/macro_analyze.py` | runs the unchanged `analyze.py` for the standard tables, then the macro tables |
| `analysis/phase2/macro_tables.py` | the macro tables (pooled CIs, paired, re-scoring, prediction, steady state, sim check) |
| `results/macro/nodes-macro.json`, `nodes-bridge.json` | node files for the core/S2 runs and for the bridge (`profiles` list, `slots`, `slot_gain`) |
| `tests/` | regression baselines, unit tests, mock llama-server, `dry_run.py` |

### 3.1 How it plugs into the Phase 1/2 code (`src/macro_core.py`)

The macro scripts reuse the shared code instead of copying it: Phase 1's `run_pass`, `payload` and
`request_once`; `main.replay`, `sim_policy`, `evaluate_run`, `evaluate_sim` and `warm_up`; the router's
cost and service models; tracegen's arrival shapes; and `analyze.analyze`. They do this inside
`with macro_core.active():`. For that block only, the context changes these things, and on exit it
restores every one of them, even after an error. So Phase 1/2 code in the same process never sees a
change (`tests/test_traces_router.py::test_core_restored_after_active` checks this).

| What `active()` changes | Why |
|---|---|
| adds 20–24 to `benchmark.RUNS` and `SIZE_UNITS` | the core code looks run ids up there. `macro_core.runs_scope(runs)` narrows `RUNS` to a trace's runs while costs load, so nothing is estimated for runs the trace doesn't use |
| points `router.RESULTS_DIR` at a **profile view** | each node of a macro node file becomes one temporary merged folder (`profiles` order, earlier folder wins per run), so the unchanged `load_nodes`, `node_model`, `best_costs`, `best_ttft_tpot` and `analyze` read it. Missing (node, run) profiles stop the command first, with their names |
| `main.Router` → `MacroRouter` and `main.POLICIES` gets `ect-token` | `ect-token` = `ect` with each request's cost adjusted for its prompt length. `main.replay` and `sim_policy` call `assign(run, now)` in arrival order, so the prompt lengths come from a queue filled in that order (a run mismatch is an error) |
| `main.request_once` → `limited_request_once` | `--timeout` / `--max-drain`: the original `request_once` runs on a session whose header wait is bounded, and a timer closes the stream. The error text starts with `timeout:` or `unfinished at drain limit:` |
| `main.REQUEST_FIELDS` / `SUMMARY_FIELDS` + `nodes_file`, `catalog_sha256`, `trace_sha256`, `output_cap`, `trace_requests` (+ `scheduled`); `main.append_rows` | rows record what they depend on. `ect-token` rows log their own predicted cost |
| `benchmark.payload` / `request_once` | `--save-answers` writes each measured answer (never warm-ups) to `answers_v2.jsonl` |
| `PHASE1_RESULTS_DIR` env var → `benchmark.RESULTS_DIR` | tests and the dry run read and write profiles in a temp folder |

Only `fit_service_model` is reimplemented, in `macro_core.fit_service_model`. It is the router's fit,
except that the time per output token is fitted on answers of ≥16 tokens: VQA and CoQA answers are 1–5
tokens, too short to time. `analyze.py` also skips the joint TTFT/TPOT score for rows without a TPOT
target. `macro_analyze.py` therefore re-scores those rows (VQA and CoQA: TTFT only; no TPOT check under
4 tokens) right after `analyze.normalize`, so the standard tables count them too.

**After merging a teammate's branch.** `macro_core.check_hooks()` runs on import and in
`tests/test_traces_router.py::test_core_hooks_present`. It lists every core name the macrobenchmark
uses (`HOOKS`). If a merge renames or moves one, every macro script stops with
`macro_core: the core code no longer has <module.name> … update src/macro_core.py`.
- Fix the name in `macro_core.py`. Only `macro_core.py` imports the router. The entry scripts call a few core functions by name: `macro_run.py` calls `main.replay`, `sim_policy`, `evaluate_run`, `evaluate_sim`, `warm_up` and `read_trace`; `macro_trace.py` calls tracegen's shapes, `best_costs`, `best_ttft_tpot` and `stats`; `macro_profile.py` calls `benchmark.run_pass`. All of them are in `HOOKS`.
- The router moving to a package (`src/router/router.py`, as on `stage-aware-routing`) is already handled: `macro_core.R` is whichever of the two layouts exists.
- If a merge changes a function's arguments (e.g. `main.replay`'s), fix the one call in `macro_run.py`.
- Then run `python -m pytest -q tests analysis/phase2` and `python tests/dry_run.py`.

---------------------------------------------------------------------------------------------------

## 4. Running it

Use the repo's venv (`source .venv/bin/activate`, then `pip install -r requirements.txt`). All commands run from the repo root. Run the tests with this venv's Python too: under another Python (e.g. Anaconda's, older numpy/pandas) the regression costs differ in the last floating-point digit and the mock-server tests fail.

### 4.1 Data (laptop or router, once)
```bash
python src/catalog.py download      # COCO val2017 + CNN/DM if missing, then VQAv2, CoQA, ShareGPT, tokenizer (pinned)
python src/catalog.py build         # ~5 min; must reproduce results/macro/catalog.lock.json
python src/catalog.py stats         # per-class counts; fails if any seed block is short
python src/catalog.py show --run 23 -n 3   # read some requests by eye
```
- `dataset/` is not in git. On a fresh clone, `download` fetches about 3 GB in a few minutes (COCO val2017, CNN/DailyMail for run 03, ShareGPT, VQAv2, CoQA, tokenizer); no Hugging Face login is needed. Phase 1's other datasets (Dolly, LibriSpeech) are not needed here; the README has their download command.
- `build` must print the catalog sha256 recorded in `results/macro/catalog.lock.json` (`9562005389c6…`). If it stops with a mismatch, **do not delete the lock**: a source file differs (the error and `dataset/catalog/downloads.json` say which). Delete the lock only when you change the catalog on purpose (§5).
- The router node needs `dataset/` too: copy it over or run the same commands there.

### 4.2 Nodes
- Start the servers as for Phase 2: `./src/run.sh qwen`, with `SLOTS=1` on the c7i.xlarge.
- Set the `url` fields of `results/macro/nodes-macro.json` and `nodes-bridge.json` to your tunnel ports. The runbook uses 18080/18081/18082; the files ship with 8080/8081/8082 like `results/routing/nodes.json`.
- `macro_run.py run` refuses to start if a node file's `slots` disagrees with the server's `/props`.

### 4.3 Checks and profiling (all three nodes in parallel)
```bash
python src/catalog.py verify --url http://127.0.0.1:18080        # token estimates vs server (c7a)
# per node (c7a shown; use c7i.xlarge-macro / m8g.xlarge-macro and their URLs):
python src/macro_profile.py --runs 20 21 22 23 24 03 05 06 --repeats 20 --concurrency 1 \
    --output natural --save-answers --node c7a.2xlarge-macro --url http://127.0.0.1:18080
python src/macro_profile.py --runs macro --repeats 5 --concurrency 1 2 --output fixed \
    --node c7a.2xlarge-macro --url http://127.0.0.1:18080           # c7a and m8g only
python src/macro_quality.py macro-score --url http://127.0.0.1:18080 -n 200   # on the c7a while m8g profiles
python src/macro_quality.py macro-agree c7a.2xlarge-macro__Qwen2.5-Omni-3B-Q8_0 \
    c7i.xlarge-macro__Qwen2.5-Omni-3B-Q8_0 m8g.xlarge-macro__Qwen2.5-Omni-3B-Q8_0
```
- Profiles go to new `<node>-macro__…` folders. The `-p2` folders are never written.
- Until runs 20–24 have profiles on every node, tracegen and the router stop with a message naming the missing (node, run).
- Expect a VQA accuracy around 0.7–0.8. Accuracy near zero means the images and questions don't match.
- Exact cross-node agreement below 100% is expected (AMD, Intel and ARM builds differ). Investigate large drops.

### 4.4 Pilot (Tier 0), then traces
```bash
python src/macro_trace.py capacity --nodes results/macro/nodes-macro.json --mix macro   # predicted req/s
python src/macro_queue.py traces --tier pilot --loads 0.4 0.7 1.0 1.3
for t in traces/macro/pilot-*.csv; do python src/macro_run.py sim --trace $t --nodes results/macro/nodes-macro.json \
    --deadlines trace --service token --policies ect --out-dir results/macro-sim; done
python src/macro_queue.py plan --tier pilot --loads 0.7 1.0 1.3 --out jobs-pilot.json --out-dir results/macro-pilot
./src/macro_queue.sh run jobs-pilot.json
```
- Read the knee (req/s) off the pilot.
- Adjust `LIVE_LOADS` in `macro_config.py` if needed.
- Then write the real traces:
```bash
python src/macro_queue.py traces --tier tier1                 # S1 Poisson x LIVE_LOADS x seeds
python src/macro_queue.py traces --tier tier2 --knee <req/s>  # S1 on/off, S2, overload
python src/macro_queue.py traces --tier tier1b                # bridge traces from traces/phase2
python src/macro_trace.py describe traces/macro/*.csv
```
Held-out mixes (simulator; optionally one live S1 Poisson 0.8 seed-1 run each with `ect`):
```bash
for m in macro-text-heavy macro-image-heavy; do
  python src/macro_trace.py make --mix $m --nodes results/macro/nodes-macro.json \
      --arrivals poisson --load 0.8 --seed 1 --duration 900 --out traces/macro/heldout-$m-load0.8-s1.csv
done
```

### 4.5 Live runs
```bash
python src/macro_queue.py plan --tier smoke --out jobs-smoke.json   # 7 jobs x 10 requests, results/macro-smoke
./src/macro_queue.sh run jobs-smoke.json
python src/macro_queue.py plan --tier tier1 --out jobs-tier1.json   # 30 jobs, results/macro
python src/macro_queue.py run jobs-tier1.json --dry-run             # see what would run or be skipped
./src/macro_queue.sh run jobs-tier1.json --shutdown-cmd 'aws ec2 stop-instances --instance-ids i-… i-… i-…'
python src/macro_queue.py plan --tier tier1b --out jobs-tier1b.json --out-dir results/macro-bridge   # 8 bridge jobs
python src/macro_queue.py plan --tier tier2 --out jobs-tier2.json   # on/off 18, S2 9, overload 3 (30 jobs)
```
- Tier 1 runs `ect-token` at `TOKEN_LOAD` (0.8). If the pilot moves `LIVE_LOADS`, keep `TOKEN_LOAD` one of them; `plan` stops with an error otherwise.
- A single run by hand (e.g. a later strategy or a held-out trace): `python src/macro_run.py run --trace <csv> --policy ect --nodes results/macro/nodes-macro.json --cluster macro --out-dir results/macro`. Overload runs add `--timeout 600 --max-drain 900`.

How `run` behaves:
- **Skipping:** it skips a job whose (trace hash, policy, node file) already has a complete run in the output folder (all trace rows replayed). Smoke runs never count as done.
- **Refusals:** it refuses to start if the catalog or a trace changed since planning.
- **Logging:** it logs to `<out-dir>/queue.log`.
- **Shutdown:** it runs `--shutdown-cmd` when the queue ends, fails or is interrupted. Leave it out when you start the next tier right away; always give it to the last unattended queue.
- **Order:** run tier1 → simulator cross-check → tier1b (`--out-dir results/macro-bridge` is recommended) → tier2.

### 4.6 Simulator
```bash
python src/macro_run.py sim --trace traces/macro/s1-poisson-load0.8-s1.csv --nodes results/macro/nodes-macro.json \
    --policies random,rr,least,ect,ect-token,slo --out-dir results/macro-sim
```
- `macro_run.py sim` defaults to the macro settings: `--deadlines trace` (each request's `deadline_s` from the trace) and `--service token`.
- `--service token` makes each request's service time a + b·prompt + d·output, times one random factor per request shared across nodes.
- `--service sample` is Phase 2's sampling, and `--deadlines factor --slo 5` is Phase 2's deadline rule.
- `src/main.py sim` is unchanged and still serves Phase 2. It does not know runs 20–24, `ect-token` or `profiles` node files.
- **Cross-check after Tier 1** (before any simulator claim): simulate the Tier 1 traces into the live batch folder, then run the analysis; `macro_sim_check.csv` compares them.
```bash
for t in traces/macro/s1-poisson-*.csv; do python src/macro_run.py sim --trace $t --nodes results/macro/nodes-macro.json \
    --policies rr,least,ect,ect-token --out-dir results/macro; done
```
  Sim rows are kept apart from live rows in every table (`source` = sim / aws). Simulate each trace once per `--service`: a second identical sim in the same folder is a duplicate run, which the analysis refuses.

### 4.7 Analysis
```bash
python analysis/phase2/macro_analyze.py --batches results/macro --nodes results/macro/nodes-macro.json \
    --traces traces/macro --out results/macro/analysis
python analysis/phase2/macro_analyze.py --batches results/macro-bridge --nodes results/macro/nodes-bridge.json \
    --traces traces/macro --out results/macro/analysis-bridge --phase2-headline <phase-2 headline.csv>
```
- Overload runs: add `--trim-start 0`.
- Smoke batches: add `--include-partial`.

Tables (on top of the usual Phase 2 ones):

| Table | Content |
|---|---|
| `macro_pooled` | attainment, TTFT+TPOT attainment, failure rate and latency p50/p90/p95 per configuration × group (all, image/text family, each run id), pooled over seeds, with block-bootstrap CIs, per-seed values and `low_n` |
| `macro_paired` | policy A − policy B on identical requests: attainment, failure rate and latency differences with CIs; M1 sign check when `--phase2-headline` is given |
| `macro_rescore` | attainment at deadline factors 2–6 (commit-on-arrival policies only) |
| `macro_prediction` | `ect` prediction error per class: solo requests (nothing else on the node) vs all requests; M2 flag |
| `macro_steady` | backlog slope per run with a Newey-West SE; `non_steady` when it is significantly > 0 (blank if the run is under 3 minutes) |
| `macro_over_time` + PNG | attainment per 60-s arrival block |
| `macro_lateness` | load-generator lateness (dispatch − intended arrival) |
| `macro_sim_check` | live vs simulator on the same traces: policy order by attainment and each policy's p95 ratio; `sim_check_passed` when the order agrees and every p95 is within `SIM_CHECK_P95_TOL` (30%); blank (undetermined) when a p95 is withheld under the floor. Only `sim --deadlines trace` runs are compared |
| `macro_excluded` | runs left out because they did not replay their whole trace |

The analysis rules:
- Failed requests miss their deadline. They are left out of latency quantiles and paired latency differences, and are reported as `failure_rate`.
- Runs with a different catalog, node file or answer cap are never pooled.
- Two complete runs of the same (trace, policy, node file) are an error.

### Team routers (adaptive, stage, stage-split)

On `macro-on-stage-split`, `src/macro_run.py run` supports the team's live policies (`adaptive`, `stage`, `stage-split`) alongside `ect`/`ect-token`:
- **How `run` works (`team_run`):** validates profiles (`require_profiles`), `≥ 3` solo stage rows per `(node, run)` (`require_stage_rows`), and `cid`s (`check_cids`), injects `RUN_META` (`nodes_file`, `catalog_sha256`, `trace_sha256`, `output_cap`, `trace_requests`) via `macro_core.macro_append_rows`, and invokes `main.main()` with extra team flags passed through (e.g. `--split-transport direct`; `--timeout` and `--max-drain` are refused in favor of `--max-drain-s`). Team traces must be generated with `--no-tpot ""` so `validate_live_trace` sees `tpot_slo_ms` on every row (`macro_queue.py --tier team` does this). `adaptive` receives a fresh `--adaptive-config <out-dir>/adaptive-<nodes>.json` per node file.
- **`runs_scope` requirement:** `team_run` and `macro_analyze.py` wrap core calls in `macro_core.runs_scope(runs)` so `benchmark.RUNS` only contains the trace's runs. Otherwise `router.stage.load_stage_table` tries to estimate every registered run (`20–24` on a `00–08`-only profile fails, and vice versa), and `adaptive` would calibrate unused runs. `macro_core.active()` also redirects `router.stage.RESULTS_DIR`, swaps `main.load_datasets`, wraps `main.calibrate_node` when a trace has `< 2` image or audio sizes, and tolerates blank `tpot_slo_ms` on tier1/bridge traces.
- **`interference_profile` requirement:** macro node files (e.g. `results/macro/nodes-amx.json`, `nodes-amx-b256.json`) must set `"interference_profile"` to the real `results/interference/<folder>` name; otherwise `load_decode_slowdown` looks up the temporary profile-view folder name and misses the matrix.
- **`inputs` check (`macro_run.py inputs`):** `python src/macro_run.py inputs --nodes <file> [--ref <team node file>] [--runs ...]` prints the stage table, decode slowdown, and `ect` costs inside `active()` + `runs_scope(runs)`, and exits non-zero if `--ref` (evaluated outside macro mode) differs on any shared run.
- **`macro_extra.py` (`kv`, `chunked`, `check`):** `python analysis/phase2/macro_extra.py check <out-dir> --trace <trace.csv> [--logs <dir>]` runs automated acceptance checks (row counts, `≥ 98%` ok share, `catalog_sha256`, run-20 output median `≤ 5`, `splits.csv`, `STAGE_START decode_slowdown` values and no `ESTIMATED`/`DEFAULT` log warnings, and KV `counts_reported`/hit rates). `kv` and `chunked` compute the KV-ablation and chunked-prefill summary CSVs using `macro_config.REF_RUNS`.

---------------------------------------------------------------------------------------------------

## 5. Changing things

Change values in `src/macro_config.py`, not in the scripts. Use this table to see what must be redone afterwards.

| Change | Edit | Then redo |
|---|---|---|
| Loads, seeds, run length | `LIVE_LOADS`, `TOKEN_LOAD`, `ONOFF_LOADS`, `S2_LOAD`, `SIM_LOADS`, `SEEDS`, `DURATION_S` | traces → runs (more seeds need a bigger `TRACE_POOL_CAP` or `--allow-reuse`; `catalog.py stats` checks block sizes) |
| Deadline factors | `SLO_MACRO`, `NO_TPOT_RUNS`, `tracegen --tpot-slo` | traces → runs. For rr/least/ect/ect-token, `macro_rescore` already shows factors 2–6 without new runs |
| Mix weights / held-out mixes | `_family_mix`, `_long_mix`, `macro_mixes()` | traces → runs |
| Policies per tier | `TIER_POLICIES`, `SIM_POLICIES` | plan → runs |
| Overload shape and seeds | `OVERLOAD` (seed 1 only by default: one run per policy) | tier2 traces → overload runs |
| Statistics | `CLASS_FLOOR`, `LONG_CLASS_FLOOR`, `BOOTSTRAP_*`, `TRIM_S`, `SIM_CHECK_P95_TOL` | analysis only |
| Bridge mapping / which Phase 2 traces | `BRIDGE_MAP`, `BRIDGE_SLO`, `BRIDGE_TRACES` | tier1b traces → bridge runs |
| ShareGPT class boundaries, prompt limit, templates, pool sizes, catalog seed, dataset revisions | `SHAREGPT_BOUNDS`, `MAX_PROMPT_TOKENS`, `*_TEMPLATE`, `PROFILE_POOL`, `TRACE_POOL_CAP`, `CATALOG_SEED`, `*_REVISION` | delete `results/macro/catalog.lock.json` → `catalog.py build` → copy the printed shares into `SHAREGPT_SHARES` → **reprofile** → traces → runs |
| Swap or add a dataset (e.g. WildChat for ShareGPT) | new `src/catalog_sources/<name>.py` with `load/build/score`, register it in `SOURCES`, add a run id in `macro_core.MACRO_RUNS` (+ `FAMILY`, `SIZE_UNITS` there; never in `benchmark.py`), its path/revision in `macro_config`, and its loader in `macro_core.dataset_for` | the catalog row above |
| Nodes | `results/macro/nodes-*.json` (`url`, `profiles`, `price_per_hour`, `slots`, `slot_gain`) | profile the new node into `<node>-macro` → traces (deadlines and capacity come from the node file) → runs |
| Answer cap (128) | `benchmark.OUTPUT_TOKENS` is shared with Phase 1/2. For the macro runs only, add `_swap(benchmark, 'OUTPUT_TOKENS', N)` to `macro_core.active()` and set `macro_config.OUTPUT_CAP = N` | reprofile everything; label it as an extension (analysis refuses to pool across caps) |

**Node-file `profiles` order.** The earlier folder wins per run.
- The macro file lists `<node>-macro` first, so the new 03/05/06 top-up is used.
- The bridge file lists `<node>-p2` first, so unchanged runs 05–08 keep Phase 2's costs.

---------------------------------------------------------------------------------------------------

## 6. Testing (no AWS needed)

```bash
python -m pytest -q tests analysis/phase2                 # 81 pass + 1 skipped (the slow one below), ~45 s
MACRO_SLOW=1 python -m pytest -q tests/test_catalog_rebuild.py   # catalog rebuild = same sha256 (~5 min)
python tests/dry_run.py                                   # end-to-end on 3 mock servers (~15–20 min)
```
**What the suite covers:**
- **Regression:** `tests/test_regression.py` compares tracegen, capacity, sim, analyze, check_sim, costs/service model and the benchmark default runs with baselines captured before any change (`tests/fixtures/baseline/`). It must stay byte-identical. The core files are unchanged, so this holds by construction; it guards against a future edit.
- **Adapter:** `check_hooks()` finds every core name; `active()` restores every swapped name and `benchmark.RUNS` on exit.
- **Data:** the token estimate equals the server's counts. Catalog invariants hold. `tests/test_catalog_sources.py` checks every one of the 7,750 rows against the raw VQAv2/CoQA/ShareGPT files, independently of the builder's code.
- **Traces and routing:** seed blocks are disjoint and loads are paired; bridge traces keep the source's arrivals; `ect-token` equals `ect` at the median prompt; the simulator runs with every policy.
- **Live runner and queue:** one row per arrival, timeout/drain, refusals, queue skip/rotation/hash/shutdown.
- **Analysis:** checked on synthetic data with known answers.

**The dry run.** It profiles three mock servers with real catalog requests (into a temp folder), builds traces, simulates, runs the queue live against the mocks, and runs the analysis.
- The mock (`tests/mock_llama_server.py`) imitates llama-server's protocol: slots, headers sent only when a slot takes the request, streamed usage/timings, and a closed connection frees the slot.
- **Mock timings are never results.**

Re-capture baselines only if you deliberately change Phase 1/2 behavior: `python tests/regression.py capture tests/fixtures/baseline`.

---------------------------------------------------------------------------------------------------

## 7. Outputs and where they go

| What | Where |
|---|---|
| Catalog | `dataset/catalog/` (not in git), lock in `results/macro/catalog.lock.json` |
| Profiles + answers | `results/phase1/<node>-macro__Qwen2.5-Omni-3B-Q8_0/` (`*_v2.csv`, `answers_v2.jsonl`) |
| Quality checks | `results/quality/macro/` |
| Traces | `traces/macro/` (`s1-…`, `s2-…`, `overload-step-sN`, `pilot-…`, `bridge/bridge-…`), each with a JSON recording params, catalog sha256 and trace sha256 |
| Live runs | `results/macro/` (smoke: `results/macro-smoke/`), the same CSVs as Phase 2 plus `nodes_file`, `catalog_sha256`, `trace_sha256`, `output_cap`, `trace_requests`, `scheduled` |
| Simulator | whatever `--out-dir` you give (suggested `results/macro-sim/`) |

`results/routing/`, the `-p2` profile folders and `traces/phase2/` are never written.

---------------------------------------------------------------------------------------------------

## 8. Caveats to report

1. **The bridge cluster is not exactly Phase 2's.** Phase 2's live `aws-p2` runs used a
   **c7i.2xlarge** (profile `c7i.2xlarge__Qwen2.5-Omni-3B-Q8_0`, $0.357/h), not the c7i.xlarge. The
   macro and bridge node files use the c7i.xlarge (Phase 1 routing's node).
   - A bridge run vs `aws-p2` therefore differs in one node as well as in content.
   - If you want a pure content comparison, make a bridge node file with the c7i.2xlarge and its profile, and start that node instead.
   - Separately, the default `analyze.py` invocation on `results/routing/` already failed before this work (KeyError `c7i.2xlarge`, because `results/routing/nodes.json` lacks that node). That is unrelated to the macrobenchmark.
2. **Cancelling queued requests (checked).** llama-server sends headers only when a slot takes a
   request, so `macro_run.py run` bounds each request's wait for headers by `--timeout` and the drain limit and
   then closes the connection. On a real `b11960-8642541b2` server this cancels queued tasks too (server
   log: `stop: cancel task` for all 4 requests, slots idle within 2 s). An overload run's timed-out
   requests therefore do not keep using slot time.
   A stream closed by a limit before its final `[DONE]` event is always an error row (`timeout: …` /
   `unfinished at drain limit: …`), never "ok". Without this rule about 1 in 10 cut-off answers looked
   successful in a mock test. There is no hard backstop after the drain limit: a closed stream ends at
   the next token, or after its read timeout if a server hangs completely. On a hung server the
   makespan (req/s, $/1k) can then run past the drain limit, but every row stays correct.
3. **Simulator `--service token` favors `ect-token`.** Its "true" times come from the same linear model `ect-token` predicts with. Make no `ect-token` claim from the simulator until the Tier 1 live cross-check passes (rank agreement, p95 within about 20–30%).
4. **ShareGPT is pre-chunked.** The `_split` file cuts long conversations into ~2k-token chunks.
   - The drop-oldest-turns trimming practically never fires.
   - ShareGPT-l's length distribution reflects that chunking.
   - About 40k chunks that start with an assistant turn are unusable.
   - Use is academic only; the license is unclear.
5. **CoQA:** all 500 validation turns are in the 1,500-request trace pool; the other 1,000 (2/3) are train stories, because validation alone is too small for three seed blocks. The F1 check uses validation only and is single-reference.
6. **Images:** VQA photos and the 05/06 photos come from the same val2017 set, so a photo can appear in a VQA request and in a 05/06 request. Timing is unaffected because `cache_prompt` is false. The image requests are not from real users.
7. **Per-class counts:** at 15 min × 3 seeds, most classes fall under the 100-request floor. They are reported as `low_n` with median/p90. See the open team question in the plan.
8. **The 128-token cap** truncates some ShareGPT answers. `macro-agree` reports cap hits per class.

---------------------------------------------------------------------------------------------------

## 9. Where the build differs from the plan

The plan (`docs/macrobenchmark-plan.md`) was written before the code. These are the places where the code does something more specific or slightly different; the code and this guide are authoritative.

| Plan | Built | Why |
|---|---|---|
| Code changes in `benchmark.py`, `tracegen.py`, `main.py`, `router.py`, `analyze.py` (new flags, defaults unchanged) | No core file is changed. The same features live in `macro_profile.py`, `macro_trace.py`, `macro_run.py` and `macro_analyze.py`, connected through `macro_core.py` (§3.1) | Teammates rewrite `main.py` and move `router.py` on their branches. A self-contained macrobenchmark merges without conflicts and can't change Phase 1/2 |
| CoQA from validation, train only if a pool runs short | Validation is short (500 stories), so train is added; the **profiling pool comes from train**, so all 500 validation turns are in the trace pool | Keeps every validation turn for evaluation and the F1 check |
| ShareGPT `group_id` = conversation id | The original conversation id (the file's `_<n>` chunk suffix stripped) | Chunks of one conversation must not land in both splits |
| Reused runs 03/05/06: inputs from 1,000 × seed, stepping by the image count | Same base (`REUSED_INPUT_BLOCK` × seed), with fixed offset ranges `REUSED_RANGES`: 03 0–999, 05 0–399, 06 400–999 | 05 and 06 use the same photo list; separate ranges guarantee no shared photo |
| Token spot check within max(3%, 10 tokens) | The tolerance is kept, but the estimator matches the server **exactly** (incl. 10 extra tokens per image from mtmd) | Measured on Phase 1 requests and on 200 catalog requests |
| `src/macro_queue.sh` does everything | `macro_queue.py` does the work; `macro_queue.sh` is a thin wrapper picking the venv's Python | Testable in Python |
| `quality.py` extended | The checks live in `macro_quality.py` (`macro-score`, `macro-agree`) | Leaves Phase 1's quality code untouched |
| `--timeout` = total time per request | Also bounds the wait for response headers, so requests still **queued** on the server are cancelled too | llama-server sends headers only when a slot takes the request |
| Smoke test = `run --requests 10` per scenario | `plan --tier smoke`: 7 jobs × 10 requests (all four tier 1 policies on S1 Poisson, one job each for on/off, S2, overload) into `results/macro-smoke` | Every live policy runs on the cluster before Tier 1; short runs never mix with real ones |
| Analysis tables | Adds: failed requests count as misses and are reported as `failure_rate`; runs that did not replay their whole trace are excluded (`macro_excluded`); `macro_steady` uses a Newey-West SE; `macro_sim_check` implements the after-Tier-1 cross-check | No silent partial or failed data in results |

---------------------------------------------------------------------------------------------------

## 10. What is in git

- **Tracked:** all macro code (the files in §3; no core file changes), `requirements.txt` (adds pins for `langdetect`, `pillow`, `pyarrow`, `matplotlib`, `pytest`), `tests/` (including the regression baselines in `tests/fixtures/baseline/`), `results/macro/catalog.lock.json`, `results/macro/nodes-*.json`, this guide and `docs/macrobenchmark-{plan,design,lesson}.md`.
- **Not tracked:** `dataset/` (rebuild with §4.1; the lock file guarantees the same catalog), `.venv/`.
- **Results:** commit profiles (`results/phase1/<node>-macro__…`), traces (`traces/macro/`) and run results (`results/macro*/`) after each tier, like the Phase 2 results. Never edit committed traces: runs record each trace's sha256 and `run` refuses changed traces.
