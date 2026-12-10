# Macrobenchmark plan

> Note (2026-12-09): the macro run ids 09–13 in this historical design note are now 20–24 (20 vqa, 21 coqa, 22/23/24 sharegpt s/m/l); 25 is the CoQA conversation turn.

The concepts behind this plan are in [`macrobenchmark-lesson.md`](macrobenchmark-lesson.md). Every design decision, with the reason for it and how to change it, is listed in [`macrobenchmark-design.md`](macrobenchmark-design.md). This document says what to build, how, and why. Section 7 is the implementation spec.

**Where the numbers come from:**
- **Per-node speeds** come from the Phase 1 solo profiles of the routing cluster (`results/phase1/<node>-p2__Qwen2.5-Omni-3B-Q8_0/summary_v2.csv`, one request at a time, natural output). Per-request times derived from them are estimates, marked ≈, to be confirmed by profiling.
- **Dataset numbers** for CoQA and ShareGPT are to be measured by `catalog.py stats` once the catalog is built.
- **Production numbers** come from Azure's public multimodal inference trace (1 million requests, one week in October 2024). They're used only for the 50/50 image/text share.
- **Request counts** come from the Phase 2 traces (`traces/phase2/*.json`).

## Summary

1. **The cluster is the one Phase 1 routing and Phase 2 used:** c7a.2xlarge, c7i.xlarge (1 slot) and m8g.xlarge, running Qwen2.5-Omni-3B Q8_0 on CPU.
2. **Four real request sources, seven workload classes:**
   - **VQAv2 questions on the existing COCO images** (`vqa`).
   - **The existing COCO 2- and 4-image descriptions** (image-2, image-4).
   - **CoQA conversations** (`coqa`).
   - **ShareGPT chats** in three input-length classes (`sharegpt` s/m/l).

   Audio is out of the core.
3. **A frozen request catalog,** with a profiling pool kept separate from the trace pool and one disjoint block of requests per seed, so every policy, seed and teammate replays exactly the same requests.
4. **Continuity with Phases 1–2:** same nodes, model, 128-token answer cap, 4,096-token slots, temperature 0, prompt caching off. A bridge experiment replays the Phase 2 live traces with real prompts, so differences can be attributed to the workload itself.
5. **Traffic:**
   - Mix: 50% image, 50% text, the production share.
   - Arrivals: Poisson, plus Phase 2's on/off bursts as a stress test.
   - Load: live at 0.6, 0.8 and 1.0 of capacity after a pilot; the simulator covers 0.4–1.4.
6. **Scenarios:**
   - **S1** realistic: the core benchmark.
   - **S2** long-context: within the 4,096-token slot.
   - **Overload and recovery.**
   - **Bridge.**
   - **S3** sessions: later and optional.
7. **Policies:**
   - Live: `rr`, `least`, `ect`, and a new `ect-token`, which is `ect` adjusted only for the request's prompt length.
   - Later, when their code runs live: `slo`, stage-aware routing, moving a running request.
8. **Statistics:**
   - 15-minute runs × 3 seeds.
   - Confidence intervals by resampling 60-second arrival blocks within each seed.
   - Paired comparisons between policies on identical traces.
   - Headline results by image/text family; per-class results secondary.
9. **Safety:**
   - Existing Phase 1/2 behavior must stay identical, checked by regression tests.
   - Every new step fails loudly instead of producing silently wrong results.

**What this plan can and can't conclude.** The core live runs support M1 and M2 for `rr`, `least`, `ect` and `ect-token`. Claims about `slo`, stage-aware routing and moving a running request need their own live runs, which wait on that code. M3 is deferred until then. Until they exist, those questions stay open.

---

## 1. What the benchmark has to answer

It keeps the six questions from the Phase 2 plan:
1. Who meets deadlines?
2. Where does each policy break down?
3. Who pays for the wins?
4. Why?
5. What happens under bursts and new mixes?
6. What does it cost?

It adds three questions only a realistic benchmark can answer:

- **M1.** Does the ranking of policies from Phase 2's artificial traffic still hold for real requests?
- **M2.** Do the predictions `ect` (and later `slo`) depend on still work when request sizes vary naturally?
- **M3.** Do the stage-level ideas, stage-aware routing and moving a running request, help at realistic request sizes, or only under stress? (Deferred until that code runs live.)

**Why:** a macrobenchmark is worth building because it checks whether conclusions drawn from artificial requests carry over to real ones. A design that can't answer M1 is just another Phase 2 run with different prompts.

**Controlled comparisons.** Each "does X help?" question needs a comparison that changes only X:

| Question | Compare | Measure |
|---|---|---|
| Does prediction improve routing? | `ect` vs `rr` and `least` | Attainment, p95 latency, goodput, placement |
| Does knowing input length help? | `ect` vs `ect-token` (same dispatch; `ect-token` only adjusts `ect`'s cost for the prompt's length) | Prediction error, attainment |
| Does waiting at the router help? | Immediate dispatch vs router FIFO, same service estimator | Router and node wait, idle gaps, attainment |
| Does deadline ordering help? | Router FIFO vs deadline ordering, all else equal | Attainment, per-class waits, starvation |
| Does stage-aware routing help? | Stage-aware routing vs its baseline | TTFT, TPOT, prompt/decode overlap, attainment |
| Does moving a running request help? | Moving on vs the same code with moving off | Joint attainment, token gaps, move overhead, effect on other requests |

Rows whose code isn't available yet stay pending.

## 2. What the data tells us

### Request sources

| Source | One request | Input tokens | Answer |
|---|---|---|---|
| **VQAv2** (one question per COCO val2017 image) | 1 photo + a short question + "Answer the question using a single word or phrase." | ≈480 (image ≈385–470 + question) | 1 word for most questions |
| **COCO 2/4-image descriptions** (existing runs 05/06) | 2 or 4 photos + a description prompt | ≈800 / ≈1,460 | ≈100 tokens |
| **CoQA** (one random turn per story, earlier turns as history) | Story + earlier Q&A + next question | ≈450 typical; to be measured | Mostly 1–5 tokens |
| **ShareGPT** (one random user turn per conversation, earlier turns as history) | A real chat with an AI assistant | From a few tokens to 3,584 (filter); to be measured | Long, cut at the 128 cap |
| *Azure production, text only* | – | *792 median [4,207 p95]* | *147 tokens; 52% are over 128* |
| *Azure production, with images* | – | *1,422 [22,866]* | *80 tokens* |

**Considered and rejected:**
- **SHP, SQuAD:** don't match the group's picks; SQuAD is reading-only.
- **VizWiz, VisionArena:** more realistic images, but they break comparability with the Phase 1/2 COCO images.
- **WildChat:** ShareGPT chosen as the standard serving-benchmark dataset.

### How fast the nodes are

From the Phase 1 solo profiles of the routing cluster (each profile has only 2 requests per workload; see section 7):

| Node | Slots | Reading text (tokens/s, 512 → 3,072 tokens) | Reading images (tokens/s, 1 → 4 images) | Writing (tokens/s) | $/h |
|---|---|---|---|---|---|
| c7a.2xlarge | 2 | ≈157 → 141 | ≈77 → 75 | ≈11.6 | 0.41 |
| c7i.xlarge | 1 | ≈78 → 65 | ≈24.5 → 23.5 | ≈7.2 | 0.18 |
| m8g.xlarge | 2 | ≈68 → 26 (falls with length) | ≈18 → 15.5 | ≈22 | 0.18 |

**The c7a reads fastest. The m8g writes fastest,** ≈1.9× the c7a and ≈3× the c7i.xlarge. (The README's 43 tokens/s is a different instance.) But the m8g reads images and long text slowest. The c7i.xlarge is slow at both and has one slot, because two large image requests at once ran it out of memory.

### Per-class implications (≈, to confirm by profiling)

| Class | c7a | c7i.xlarge | m8g | Best node |
|---|---|---|---|---|
| VQA (≈480 in, 1–3 out) | ≈6–7 s | ≈20 s | ≈26 s | c7a by ≈3–4× |
| CoQA (≈450 in, mostly 1–5 out) | ≈3.5 s | ≈7 s | ≈7 s | c7a ≈2× |
| ShareGPT-s (<256 in, ≈128 out) | ≈11–12 s | ≈20 s | ≈6–8 s | m8g |
| ShareGPT-m (256–1,023 in) | ≈13–18 s | ≈24–31 s | ≈9–27 s | m8g at the short end, c7a at the long end; load-dependent |
| ShareGPT-l (1,024–3,584 in) | ≈16–37 s | ≈31–64+ s | ≈26–170 s | c7a (beyond 3,072 extrapolated) |
| Image-2 / image-4 | ≈20 / 28 s | ≈48 / 76 s | ≈51 / 100 s | c7a |

### What this means for the design

- **The cluster rewards routing that knows each node's strengths:**
  - reading-heavy requests (VQA, CoQA, long text, multi-image) belong on the c7a
  - short-prompt writing (ShareGPT-s) belongs on the m8g
  - ShareGPT-m is a genuinely load-dependent decision

  `rr` and `least` can't see any of this.
- **Real content doesn't mean production-sized content.** Production prompts are longer (median 792) than the 4,096-token slot allows us to represent fully. The long-context scenario (S2) covers the longest inputs that fit.
- **Half of production requests carry images,** and a third of those carry more than one. That sets the 50/50 mix and the multi-image share.

**Caveat:** the Azure trace comes from a different model and service. Use it for the mix shape only, never for absolute sizes.

### How many requests a run yields

Phase 2's capacity on this cluster is ≈0.18 requests/s (`traces/phase2/poisson-load1.0-s1.json`). A 15-minute trace has ≈112/137/178 requests at load 0.6/0.8/1.0. The analysis trims 60 s at each end. The macro mix's capacity will be similar (≈0.2 requests/s; recomputed after profiling).

**Expected requests per class at load 0.8, pooled over 3 seeds (≈125 per run after trims):**

| Class | Pooled count | vs ≈100 floor |
|---|---|---|
| VQA | ≈125 | ✅ |
| CoQA | ≈95 | borderline |
| ShareGPT s + m + l | ≈95 together (l likely <30) | ❌ each class |
| Image-2, image-4 | ≈30 each | ❌ |

Load 1.0 gives ≈25% more. Classes under the floor are reported with median/p90 and confidence intervals (D10). Whether to accept this or reallocate AWS time to longer runs is an open team question (section 8).

---

## 3. Decisions

Short reasons and "how to change later" for each are in [`macrobenchmark-design.md`](macrobenchmark-design.md).

### D1. Request sources

- **VQAv2** questions on the COCO val2017 images already in `dataset/coco/val2017/` (the group's pick).
- **COCO 2- and 4-image descriptions** (existing runs 05/06), kept as the heavy-image class with long answers.
- **CoQA** (the group's pick; `stanfordnlp/coqa`), standing in for document-QA / RAG-style traffic: a long context and a short answer.
- **ShareGPT** (`anon8231489123/ShareGPT_Vicuna_unfiltered`, the vLLM benchmark file): real chats with an AI assistant, with wide input-length variety and long answers.
- **Not in the core:**
  - Dolly chat, CNN/DailyMail summaries, the 1-image description (run 04) and LibriSpeech audio. They stay available for the bridge (D11) and S2 (CNN/DM run 03 only).
  - **Audio:** the assignment lists text and images, and LibriSpeech isn't real user audio.

### D2. Request formats

- **VQA:**
  - **One question per image,** chosen at random with a fixed seed. Repeats add nothing with caching off.
  - **Prompt:** the image, the question, and "Answer the question using a single word or phrase." This is the standard VQAv2 prompt.
  - **Why the short-answer instruction:** routing is reading-dominated either way, and it gives clean accuracy scoring and a pure-reading class. TPOT comes from the other classes.
- **CoQA:**
  - **One random turn per story,** with the earlier turns' gold answers as conversation history.
  - **Instruction:** "Read the story and answer each question briefly." That keeps F1 scoring valid.
- **ShareGPT:**
  - **One random user turn per conversation,** with the earlier turns as history.
  - **Fitting the slot:** the oldest turns are dropped until the prompt fits ≤3,584 tokens; the conversation is discarded if the last user turn alone doesn't fit.
  - **English only.**
  - **Why with history:** it creates more requests where both reading and writing matter, which is the hard routing case. External comparability with first-turn-only benchmarks is low value here, because the hardware and model differ anyway.

### D3. Workload classes

`ect` predicts each node's time from the median of a workload class, so classes must be fairly uniform. Seven core classes:

| Run id | Class | Definition |
|---|---|---|
| 09 | `vqa` | One image + question |
| 05 | image-2 | Existing 2-image description |
| 06 | image-4 | Existing 4-image description |
| 10 | `coqa` | One turn with history |
| 11 | `sharegpt` s | < 256 prompt tokens (incl. chat template) |
| 12 | `sharegpt` m | 256–1,023 |
| 13 | `sharegpt` l | 1,024–3,584 |

- Class boundaries are a catalog parameter.
- New run ids and type names (`vqa`, `coqa`, `sharegpt`) keep old traces replaying exactly as before.
- **Note on information:** `slo` estimates time from each request's own input length, while `ect` uses class medians. `ect-token` (D5) separates "better information" from "better scheduling".

### D4. A frozen request catalog, kept separate from profiling

- **What it holds:** one file listing every request, with its source and IDs, prompt messages, image path, estimated prompt tokens, reference answer, class, split and group ID (image, story or conversation).
- **Reproducibility:** dataset revisions, templates, tokenizer and filters are recorded with the catalog, and the catalog's sha256 is recorded with every trace and run.
- **Why freeze it:** every policy, seed and teammate gets exactly the same requests.
- **Why keep profiling separate:** a profiling pool of 50 requests per class is set aside. Traces draw only from the trace pool. Otherwise `ect`'s predictions would be tested on the requests they were built from.
- **Splitting rules:**
  - Splits are seeded, stratified by length, and made by group ID, so related requests never land on both sides.
  - Each seed draws from its own disjoint block of the trace pool, so seeds are independent samples.
  - The same seed at different loads uses the same requests, so comparisons are paired across loads and policies.
  - For the reused runs 03/05/06, macro traces use seed-specific input ranges that never overlap the profiled inputs.
- **Group IDs** are kept so sessions (S3) can be built later without changing the core.

### D5. What the router may know

- **The router may know:** each request's run id (class) and input token count.
- **The router may not know:** the reference answer's length, or the actual output.
- **`ect-token`:** `ect`'s median cost adjusted only for the request's prompt length:

  ```
  costs[n][run] + b[n, m] · (prompt_tokens − median_prompt[run])
  ```

  Here `b` is the per-token reading cost from the existing token model. It equals `ect` at the class median, so `ect` vs `ect-token` isolates the value of knowing input length.

### D6. Answer cap and slot size

- **Cap and slot:** 128 output tokens and 4,096-token slots, natural answers, as in Phases 1–2.
- **Headroom:** catalog prompts are filtered to ≤3,584 tokens, leaving room for a later 512-token cap without invalidating the catalog.
- **A higher cap is a later, labeled extension:** it needs reprofiling at that cap.
- **Limitation:** production answers are often longer than 128 tokens, so the core doesn't test long decodes.

### D7. Mix

**Default (`macro`):** 50% image, 50% text, the Azure production share.

| Family | Class | Weight |
|---|---|---|
| Image (50) | VQA | 100/3 |
| | Image-2 | 25/3 |
| | Image-4 | 25/3 |
| Text (50) | CoQA | 25 |
| | ShareGPT | 25, split s/m/l by their natural shares in the filtered ShareGPT population (measured by `catalog.py stats`) |

**Held-out mixes:** 70/30 and 30/70 text/image, with the same within-family ratios. These test whether a policy still works when the mix changes (Phase 2 question 5). They run mainly in the simulator, optionally with one live 0.8 Poisson seed each.

### D8. Load

- **Pilot first:** recompute capacity from the new profiles (`main.py capacity`), then run the Tier 0 pilot:
  1. Simulate the S1 mix at 0.4–1.5× estimated capacity to predict the knee.
  2. Confirm with 3–4 short live points around it.
- **Live levels:** 0.6, 0.8 and 1.0, adjusted after the pilot. The simulator covers 0.4–1.4, matching Phase 2's grid.
- **Treat capacity as a label, not a measurement:** report absolute offered requests/second next to every normalized load. All policies in a comparison replay the same trace.
- **Overload and recovery (one live run per policy):**
  - 5 minutes at ≈1.3× the measured knee, starting at 60 s, then back to load 0.6.
  - A per-request timeout (600 s) and a drain limit (900 s); unfinished requests count as misses.
  - Report the backlog at the end of the overload and how long it takes to clear.

### D9. Arrivals

- **Poisson:** the baseline, comparable with Phases 1–2.
- **On/off bursts:** Phase 2's existing setting (3× the rate for 20% of the time, mean burst 60 s), for continuity. It's burstier than production (busiest minute ≈1.8–2.4× average), so report bursty runs as a **stress test**, not as production-realistic timing.
- **Not used:** Azure-calibrated bursts and trace replay. A calibrated setting could be added in the simulator only, at no AWS cost (a suggestion in `macrobenchmark-design.md`).

### D10. Deadlines, attainment and statistics

**Deadlines:** deadline = factor × the class's fastest solo time on any node (the existing rule).

| Factor | Classes |
|---|---|
| 3 | ShareGPT-s, ShareGPT-m |
| 4 | ShareGPT-l, CoQA, CNN/DM (03, in S2), VQA, image-2, image-4 |

- **TTFT deadlines** use the same factors.
- **TPOT target:** 3 × the fastest solo time per token, except **none for VQA and CoQA**, whose answers are mostly under 4 tokens, so TPOT is meaningless. Their joint TTFT-and-TPOT attainment uses TTFT only.
- **Free extra analysis:** `rr`, `least`, `ect` and `ect-token` never look at deadlines, so their attainment can be re-scored at factors 2–6 from the same runs.

**What counts as attainment:** report separately end-to-end deadline attainment, joint TTFT-and-TPOT attainment, and each component alone. Every scheduled arrival counts, including failures and unfinished requests.

**Statistics:**
- **The run (seed) is the replication unit.** Confidence intervals resample contiguous 60-second arrival blocks within each seed, because requests in one run share queues and aren't independent. Each seed's own value is reported next to the pooled value.
- **Policies are compared request-by-request on identical traces** (paired differences), which removes noise from which requests happened to arrive.
- **Floor:** ≈100 requests per class per configuration, pooled over seeds.
  - Classes under the floor get median and p90 with confidence intervals instead of p95, labeled low-n.
  - ShareGPT-l has a lower floor (≈30) at its natural share, and its precise statistics come from S2. There is no oversampling or re-weighting in the core.
- **Headline results** are overall and by family (image, text). Per-class results are secondary.
- **Prediction error per class** is pooled across all live runs. Solo-time error is measured on requests that ran alone on their node; loaded-completion error is measured on all requests. They're reported separately.
- **Steady state:** runs drain fully, as in Phase 2. Runs whose backlog keeps growing (`backlog_slope` significantly positive) are flagged as non-steady, with attainment-vs-arrival-time plots.

### D11. Scenarios

- **S1. Realistic (the core benchmark):** everything above.
- **S2. Long-context, within 4,096:**
  - ShareGPT-l, CNN/DailyMail 3,072-token documents (run 03) and image-4 at 10% each, so 30% of requests have long inputs. The other 70% is the S1 mix without image-4 and ShareGPT-l, rescaled.
  - Load 0.8, 128 cap.
  - Gives precise long-prompt statistics now, and the stress setting for stage-aware routing and moving a running request later.
  - Contexts beyond 4,096 tokens are an optional later extension: they need reprofiling, and the c7i.xlarge is memory-limited.
- **Bridge to Phase 2:**
  - Replays the Phase 2 live traces with real prompts, keeping their arrival times, burst flags, order, deadline factors by original type and audio.
  - **Traces:** `poisson-load0.6-s1` and `poisson-load1.0-s1` with `rr`/`least`/`ect`; `onoff-load0.7-s1` with `ect`/`least` (the policies Phase 2 ran live).
  - **Mapping:** chat → ShareGPT-s, text 512/1,024/3,072 → CoQA/ShareGPT-m/ShareGPT-l, 1-image → VQA; 05–08 unchanged.
  - Differences from the existing Phase 2 results are then caused by content alone.
- **S3. Sessions (later, optional):**
  - Follow-up requests routed to the node that already has the conversation in cache.
  - The chosen datasets already support it (CoQA turns, several VQAv2 questions per image, ShareGPT conversations).
  - Needs prompt caching on, a trace format where each follow-up arrives after the previous answer, and an affinity policy. Not built now.

---

## 4. Experiment matrix and budget

15-minute arrival windows take ≈22 min of wall time with warm-up and draining. Core, S2 and Tier 2 runs drain fully, as in Phase 2, so overloaded runs (e.g. `rr` at load 1.0) can take longer.

| Tier | What | Runs | AWS time |
|---|---|---|---|
| **Profiling** | Runs 09–13 at 20 natural + 5 fixed; 03/05/06 topped up to 20 natural; answers saved for checks | — | ≈3–4 h per node, in parallel |
| **Checks** | VQA accuracy, CoQA F1, token spot check on the c7a during profiling; cross-node agreement from profiling answers | — | ≈0.5 h |
| **0 (pilot)** | Simulated sweep, then 3–4 short live `ect` points around the knee | 3–4 | ≈1 h |
| **1** | S1 Poisson 0.6/0.8/1.0 × `rr`/`least`/`ect` × seeds 1–3, plus `ect-token` at 0.8 × 3 seeds in the same rotation | 30 | ≈11 h |
| **1b** | Bridge | 8 | ≈3 h |
| **2** | S1 on/off 0.8/1.0 × 3 policies × 3 seeds (18); S2 0.8 × 3 × 3 (9); overload × 3 | 30 | ≈12 h |
| **Later** | `slo`, stage-aware, moving: S1 0.8 and S2 0.8 × 3 seeds each (6) plus a fresh `ect` baseline in the same rotation (3) | 9 per strategy | ≈3.3 h each |
| **Optional** | Held-out mixes, one live run each | 2 | ≈0.7 h |
| **Simulator** | Every trace above, loads 0.4–1.4, held-out mixes, `random`, `slo`, `ect-token` | hundreds | minutes |

**Total ≈32 h of AWS time, excluding the later strategies,** ≈$25 at ≈$0.77/hour for the three nodes. Runs execute back-to-back from one queue script, and nodes shut down automatically when the queue ends or fails.

**Policy order** is rotated per seed, so drift in the cluster doesn't favor one policy.

**Live coverage rule.** Every strategy used in a headline conclusion needs live runs. Simulator results can support a claim about a baseline policy, never about `slo`, stage-aware routing or moving a running request. If one of those isn't available, narrow the claim and leave the question open.

**Checking the simulator against AWS.** Run the simulator on exactly the Tier 1 traces. If it ranks the policies the same way and its p95 is within ≈20–30% of AWS, trust it for baseline policies at similar loads and mixes.
- With the token-based service-time fix (`--service token`), simulated runtimes follow each request's token count, so the simulator can support M2.
- It still has no prompt/decode stages or move overhead, so it can't establish M3.
- If it disagrees with AWS, report that as a result and update its profiles before relying on it.

**Note:** on `main`, `slo` runs only in the simulator (`QUEUE_POLICIES` in `router.py`). Plan its AWS runs for when the live version lands.

### Metrics to report

Overall, by family (image, text) and by class:
- end-to-end deadline attainment, joint TTFT-and-TPOT attainment, and each component (D10)
- end-to-end latency (median, p90, p95 where the class meets the floor)
- successful throughput, SLO goodput, and cost per 1,000 SLO-met requests
- router and node waiting, queue depth, backlog growth and recovery time
- placement: the share of each class sent to each node
- prediction error: solo-time error and loaded-completion error, separately
- for moving a running request (later): client-observed TPOT and the longest gap between tokens, transfer overhead, failures and fallbacks, and the effect on other requests

## 5. Checks before trusting any timing

1. **Read 10 rendered requests per class.** For VQA, check that the image matches the question: `image_id` 413552 should load `000000413552.jpg`.
2. **VQA accuracy** on 200 trace-pool requests, using the official VQA evaluation: normalize answers like the official script, and score each as min(matches / 3, 1) against the 10 human answers, averaged over the 10 leave-one-out subsets. Near zero means the questions are matched to the wrong images.
3. **CoQA F1** on 200 requests against the gold answers.
4. **Input tokens:** on a 200-request spot check, the server's count must match the catalog's within max(3%, 10 tokens). No prompt may exceed 3,584 tokens.
5. **Output lengths and finish reasons:** VQA and CoQA answers should mostly be a few tokens. Record how often ShareGPT answers hit the cap.
6. **Cross-node agreement:** for the same request on all three nodes (from the profiling answers), report the exact-match rate and common-prefix length. Mismatches are investigated, not counted as failures, because AMD, Intel and ARM builds aren't bit-identical even at temperature 0.
7. **Smoke test:** 10 requests per scenario with `main.py run --requests 10`.
8. **Traces:** run `tracegen describe` on each trace to confirm load, burstiness and per-class counts.
9. **Load generator:** under the heaviest live setting, log each request's intended arrival, actual dispatch and completion, and report dispatch lateness and router CPU/memory. Request bodies are built before replay, so results exclude online tokenization and image preparation.

Checks never write into the profile folders in `results/phase1/`.

## 6. Decision rules and predictions

Fixed before any run, so the analysis can't be tuned to the results.

**Decision rules:**
- **M1 holds** if every pairwise policy difference in attainment and p95 has the same sign as in Phase 2, and its 60-second-block bootstrap confidence interval excludes 0. Otherwise the pair is "not distinguishable".
- **M2 holds for a class** if `ect`'s median absolute solo-time prediction error (on requests alone on their node) is at or below Phase 1's 29–34% text error. Report n.

**Predictions:**
- **P1.** `ect` beats `least` and `rr` on VQA and multi-image by sending them to the c7a (≈3–4× faster).
- **P2.** With three ShareGPT classes, `ect`'s median text prediction error falls below Phase 1's 29–34%.
- **P3.** `ect-token` closes part of any gap between `slo` and `ect`.
- **P4.** The m8g takes most ShareGPT-s. ShareGPT-m splits between the c7a and m8g and shifts with load.
- **P5.** `rr` loses most attainment on the c7i.xlarge (1 slot) and the m8g (slow image and long-text reading). At load 0.8 each gets ≈1/3 of arrivals, more than either sustains for this mix.

## 7. Build steps and implementation spec

### Build order

1. **Freeze the cluster configuration:** nodes, llama.cpp `8642541b2`, Q8_0, slots (c7a 2, c7i.xlarge 1, m8g 2), 4,096 tokens per slot, cap 128. Record it with every run.
2. **Capture regression baselines** on the current `main` commit, before editing anything (checks during coding, step 0).
3. **Build the catalog:** download data, build it, and copy the ShareGPT class shares from `catalog.py stats` into `macro_config.py`.
4. **Make the code changes below,** running the checks during coding after each step. Then do the full "tests after coding" pass, before any AWS time.
5. **Profile** (below, with `--save-answers`). Router and `tracegen` commands fail until runs 09–13 have profiles. Run the c7a-only checks (accuracy, F1, token spot check) as soon as the c7a finishes profiling.
6. **Check cross-node agreement and answer lengths** from the profiling answers (section 5).
7. **Run the Tier 0 pilot:** simulator sweep, then 3–4 short live points. Set the loads and confirm per-class counts.
8. **Generate traces,** recording each sha256.
9. **Run the experiments** in order: smoke test → Tier 1 → simulator cross-check → Tier 1b → Tier 2 → later strategies. All live jobs go through `macro_queue.sh`, with the after-tier checks.
10. **Analyze.**

Every run records the cluster configuration, catalog sha256 and trace sha256.

### Protecting existing behavior

Everything Phase 1 and Phase 2 do today must produce identical output after the changes. The regression tests check this.

- **Run registry:**
  - Adding 09–13 to `benchmark.RUNS` would otherwise break existing commands. `router.load_costs` loops over all `RUNS` and exits when no folder has a run (`router.py:78–85`). `analyze.py:213` and `check_sim.py:31` call it on `results/routing/nodes.json`. `benchmark.py` with no `--run` profiles every run (`:363`), which `experiment.sh` relies on.
  - **Fix:**
    - Keep `RUNS` as the full registry, but add `PHASE1_RUNS` (00–08) and `MACRO_RUNS` (09–13).
    - `benchmark.py` defaults to `PHASE1_RUNS`, with a new `--runs phase1|macro|<ids>` flag.
    - `load_costs`, `best_costs`, `print_model` and `per_run` take a `runs` argument defaulting to `PHASE1_RUNS`, and callers pass the runs actually in the trace or mix.
    - A trace whose runs lack profiles fails with a message naming the missing (node, run) before any request is sent.
- **Profiles:**
  - All new profiling (09–13 and the 03/05/06 top-up) goes to new `<node>-macro` folders, never the `-p2` folders.
  - Reason: `profile_costs` keeps the latest row per run, so writing there would silently change Phase 2's costs.
- **Node files:**
  - `results/routing/nodes.json` is not edited.
  - New `results/macro/nodes-macro.json` (core, S2) and `results/macro/nodes-bridge.json` (bridge) use a new optional `profiles` list, where earlier folders win per run:
    - macro: `[<node>-macro, <node>-p2]`
    - bridge: `[<node>-p2, <node>-macro]`, so unchanged runs 05–08 keep Phase 2's costs
  - A plain `profile` string keeps working.
  - Both files set `slots` (c7a 2, c7i 1, m8g 2) and `slot_gain` explicitly, with the values the router uses today: c7a = `slot_gain` of its `-p2` folder computed once and copied; c7i 1.0; m8g 1.01.
- **Outputs:**
  - `main.py` gets `--out-dir`, defaulting to `None`, which means the module's `OUT_DIR` at call time. That keeps `check_sim.py`'s override working.
  - All seven outputs go through it (`requests.csv`, `summary.csv`, `requests_extra.csv`, `node_samples.csv`, `sim_requests.csv`, `sim_decisions.csv`, `sim_summary.csv`), as does the simulator's logged-token lookup.
  - Macro runs use `results/macro/`.
- **Simulator defaults:** `--deadlines factor|trace` defaults to `factor` (today's single `--slo`), and `--service sample|token` defaults to `sample`. Macro sims pass `trace` and `token` explicitly.
- **Tracegen defaults:**
  - Unchanged: the default mix, `SLO_DEFAULT`, TTFT/TPOT defaults, per-modality counters for 00–08, and the output columns for old mixes.
  - New columns (`cid`, `prompt_tokens_est`) appear only when a trace contains runs ≥09.
  - `parse_slo` still accepts the old strings.
- **Router:**
  - Unchanged: `rr`, `least`, `ect`, `slo`, `COST_DEFAULTS` and `DECISION_DEFAULTS`.
  - `ect-token` is a new name, and `Router.__init__`/`assign` gain optional arguments only.
  - The time-per-token fit ignores rows with fewer than 16 output tokens. No such rows exist in the `-p2` profiles, so existing fits are identical.
- **Benchmark payload and server:** `payload`, `OUTPUT_TOKENS`, `cache_prompt: False`, temperature 0, `run.sh` and the server configuration are unchanged.
- **No existing file** under `results/`, `traces/` or `dataset/` is modified or deleted.

### Run ids

`benchmark.RUNS` adds:

| Run id | Entry |
|---|---|
| 09 | `("vqa", "q")` |
| 10 | `("coqa", "turn")` |
| 11 | `("sharegpt", "s")` |
| 12 | `("sharegpt", "m")` |
| 13 | `("sharegpt", "l")` |

`SIZE_UNITS` adds `vqa: question`, `coqa: turn`, `sharegpt: class`.

A shared `FAMILY` map is used for analysis headlines:
- `chat`, `text`, `sharegpt`, `coqa` → `text`
- `image`, `vqa` → `image`
- `audio` → `audio`

### Catalog (`src/catalog.py build | stats | verify`)

- **Output:** `dataset/catalog/catalog.jsonl` and `catalog_meta.json`. The metadata holds the HF ids and revisions, VQA files, templates, tokenizer/processor id, filters, seed 291, class boundaries, per-class counts, natural ShareGPT shares and the sha256.
- **Row fields:** `cid`, `run`, `workload`, `cls`, `split` (`profile` | `trace`), `index` (0-based within run and split), `source`, `source_id`, `group_id`, `turn`, `messages`, `image_path` (VQA), `prompt_tokens_est`, `reference`.
- **VQAv2:**
  - Files: `v2_OpenEnded_mscoco_val2014_questions.json` and `v2_mscoco_val2014_annotations.json`, into `dataset/vqav2/`.
  - Keep questions whose `image_id` is in val2017. The image is `dataset/coco/val2017/{image_id:012d}.jpg`.
  - One question per image (seeded).
  - Content: [image, "{question}\nAnswer the question using a single word or phrase."]
  - Reference: the 10 answers and `answer_type`.
- **CoQA:**
  - The validation split; the train split only if a pool is short.
  - Turn t is chosen uniformly per story.
  - Messages: user "Read the story and answer each question briefly.\n\nStory:\n{story}\n\n{q_0}", then alternating assistant gold answer and user question up to q_t.
  - Reference: gold answer t.
- **ShareGPT** (`ShareGPT_V3_unfiltered_cleaned_split.json`):
  - Turns must alternate human/gpt, and the chosen human turn must be non-empty and English (`langdetect`).
  - Human turn k is chosen uniformly. Messages are turns 0..k as user/assistant.
  - Drop the oldest pairs until ≤3,584 tokens, and discard the conversation if the last user turn alone exceeds it.
  - The class comes from the final count.
  - Reference: the length of gpt reply k, for statistics only, never given to the router.
- **Tokens:**
  - Text: the Qwen2.5-Omni tokenizer with its chat template. Images: the model's image processor (`smart_resize`, 28-pixel grid), per image.
  - `verify --url` sends 200 requests with `max_tokens: 1` and checks |server − estimate| ≤ max(3%, 10), reclassing any request whose class boundary moves.
  - It writes only to `dataset/catalog/`.
- **Splits:**
  - Seeded, length-stratified and by `group_id`.
  - Profiling pool: 50 per class (1 warm-up and ≤40 measured).
  - Trace pool: all remaining requests of the class, capped at 1,500. Natural ShareGPT shares are computed on the full filtered population.
  - Trace-pool index 0 is reserved for warm-up. Indices 1 onward are split into three equal, disjoint blocks, one per evaluation seed. Extra seeds wrap only with `--allow-reuse`, which is recorded in the trace metadata.
  - `stats` fails if any class's block is smaller than the most requests of that class a planned trace needs (worst case: a 30-minute trace at load 1.4).

### Loader (`src/loaders/catalog.py`)

- `CatalogDataset(workload, split)`. `messages(size, start)` returns row `start` of the (class, split) pool, and raises an error rather than wrapping if it's out of range.
- Image parts are `{"type": "image", "image": data_url}`, built at request time like `COCODataset._data_url`.
- `benchmark.py` uses `split='profile'`. `main.py` uses `split='trace'` and resolves trace rows by `cid` when present.

### Code changes

- **`benchmark.py`:**
  - `RUNS`/`SIZE_UNITS`, `PHASE1_RUNS`/`MACRO_RUNS`, and `--runs` (default `PHASE1_RUNS`, so `experiment.sh` and old commands behave as today).
  - An explicit dataset map that raises an error for unknown modalities. Today an unknown modality silently loads LibriSpeech.
  - New workloads use `CatalogDataset(..., 'profile')`.
  - `--save-answers` writes each request's answer text, finish reason and token counts to `<results folder>/answers_v2.jsonl`, a side file, so the CSVs and `load_costs` are unchanged.
- **`tracegen.py`:**
  - **Runs ≥09:** a per-run counter inside the seed's block of the trace pool, writing the `cid` and `prompt_tokens_est` columns. It raises an error if a trace needs more than its block. Old runs keep the per-modality counter, so Phase 2 traces stay byte-identical.
  - **Runs 03/05/06 in any trace containing runs ≥09:** seed-specific, non-overlapping input blocks that start after every profiled index (inputs ≥1,000 × seed). For 05/06 they step by the image count, so no image repeats. `tracegen` asserts this and that the blocks fit the dataset.
  - **Deadlines:**
    - `parse_slo` accepts run ids and new modality names.
    - `make()` uses `slo.get(run, slo.get(modality))` for e2e and TTFT, writes the factor used to `slo_factor`, and raises an error if one is missing.
    - `tpot_slo_ms` is blank for runs in `--no-tpot` (default `09,10`).
  - **`MIXES` entries:** `macro`, `macro-text-heavy`, `macro-image-heavy` and `macro-long`. ShareGPT shares are hard-coded after `catalog.py stats`; the catalog is never read at import. `parse_mix`'s error text lists the new ids.
  - **`SLO_MACRO`:** `'09=4,05=4,06=4,10=4,11=3,12=3,13=4,03=4'`.
  - **New `bridge` subcommand:** `--from <phase2 trace> --map 00=11,01=10,02=12,03=13,04=09`.
    - Copies arrival times, burst flags and row order; swaps runs; assigns catalog rows.
    - Recomputes deadlines with Phase 2 factors by original modality (chat 3; text, image and audio 4), so run 12 gets 4 here.
    - Applies `--no-tpot` to 09/10, and records the bridged trace's load against the new mix's capacity.
  - **`describe`/`stats`:** count by run and family, not the four old modalities.
- **`main.py`:**
  - **Names and datasets:** `MODALITIES` and the `print_model` names are derived from `RUNS`; `load_datasets` sends new workloads to the `'trace'` split, by `cid`.
  - **`run` flags:**
    - `--timeout`: total elapsed time per request, checked in the stream loop.
    - `--max-drain`: seconds after the last arrival. It closes open streams so slots free, and writes an error row for every unfinished request.
    - Both are off by default (today's behavior) and are used only for the overload runs.
  - **`--out-dir`:** as above.
  - **`sim` options:**
    - `--deadlines trace` reads `deadline_s`/`ttft_deadline_s` from the trace.
    - Prompt tokens come from the trace's `prompt_tokens_est` when present.
    - `--service token` uses each request's output tokens from live `requests.csv` if logged, otherwise drawn once per request from the class's natural-output samples (the same on every node).
    - Runtime = `a[n,m] + b[n,m]·prompt + d[n]·output` × one residual factor per request, shared across nodes.
- **`router.py`:**
  - `fit_service_model` fits `d` only on rows with ≥16 output tokens.
  - Adds `ect-token` to `POLICIES`. `assign(run, now, prompt_tokens)` uses `costs[n][run] + b[n,m]·(prompt_tokens − median_prompt[run])`, floored at 0.1·`costs[n][run]`, for both the choice and the backlog. Otherwise it's identical to `ect`.
  - `replay()` and `sim` pass the service model and the trace's `prompt_tokens_est`. The estimate is logged as `predicted_s`.
- **`quality.py` (extended):**
  - VQA accuracy and CoQA F1 on 200 trace-pool requests each (c7a), plus the token spot check.
  - Cross-node agreement and answer lengths, read from the three nodes' profiling `answers_v2.jsonl`.
  - Writes only to `results/quality/macro/`.
- **New `src/macro_queue.sh`:**
  - Runs a list of (trace, policy) jobs back-to-back, with policy order rotated, and logs each job.
  - Skips jobs already in `results/macro/summary.csv` (same trace, policy and node file).
  - Refuses to start if the catalog or trace sha256 differs from the job list.
  - Shuts the nodes down on finish or error (same commands as the routing runbook).
- **`analysis/phase2/analyze.py`:**
  - **Grouping:** new names; `FAMILY` grouping; a `per_class` table grouped by `run` (the per-modality table merges ShareGPT s/m/l and image-2/4).
  - **Statistics:**
    - confidence intervals as in D10
    - paired policy comparisons (per-request differences on the same trace, 60-second block bootstrap within each seed)
    - median/p90 under the floor, with low-n labels
    - deadline re-scoring at factors 2–6 for commit-on-arrival policies
  - **Prediction error per class,** pooled across live runs: solo-time error (requests alone on their node, n reported) and loaded-completion error, separately.
  - **Attainment:** `met_ttft_tpot` is computed whenever `ttft_deadline_s` exists. TPOT is checked only when `tpot_slo_ms` is set and output is ≥4 tokens. Today every Phase 2 row has both deadlines, so Phase 2 tables don't change.
  - **Steady state:** non-steady runs are flagged by `backlog_slope`, with attainment-vs-arrival-time plots.
  - **Filtering:** `HISTORICAL_RUNS` only filters old Phase 2 run_ids, so new runs pass through.
  - **Invocation:** macro analysis uses `--batches results/macro --nodes results/macro/nodes-macro.json` (the bridge uses `nodes-bridge.json`), and the default invocation is unchanged. Overload analysis uses `--trim-start 0`.
- **`corun.py`:** unchanged.

### Profiling

- **Server configuration:** matches routing. The c7a and m8g use 2 slots, the c7i.xlarge 1 slot (`SLOTS=1`).
- **Output folders:** all rows go to `<node>-macro` folders (`--node c7a.2xlarge-macro`, `c7i.xlarge-macro`, `m8g.xlarge-macro`). The `-p2` folders are never written.
- **Commands, on each node:**
  1. `benchmark.py --runs 09 10 11 12 13 03 05 06 --repeats 20 --concurrency 1 --output natural --save-answers`. The 03/05/06 runs are a top-up: `-p2` has only 2 requests each.
  2. On the c7a and m8g only: `--runs 09 10 11 12 13 --repeats 5 --concurrency 1 2 --output fixed`. This records concurrency behavior; `slot_gain` itself is fixed in the node files.

### Traces (`tracegen make`, 900 s, seeds 1–3)

- **S1:** `--mix macro --slo $SLO_MACRO --ttft-slo $SLO_MACRO --arrivals poisson|onoff --load 0.6|0.8|1.0`. Loads are re-set after the pilot; the simulator adds 0.4, 1.2 and 1.4.
- **S2:** `--mix macro-long`, load 0.8.
- **Overload:**
  - Trace: `--arrivals step --step-at 60 --step-length 300 --step-factor <knee × 1.3 / rate at 0.6>`, with the base rate at load 0.6.
  - Run with `main run --timeout 600 --max-drain 900`, labeled as overload in the metadata.
- **Bridge:** `tracegen bridge` from the three Phase 2 live traces (D11), 8 runs. Compare with the existing `aws-p2` results.
- **Held-out mixes:** mainly in the simulator; optionally one live S1 Poisson 0.8 seed-1 run each with `ect`.

### Fail-loud checks

- **`catalog.py build` asserts that:**
  - every image file exists
  - no prompt exceeds 3,584 tokens
  - every class has its profiling pool and seed blocks
  - no `group_id` is in both splits
  - the output is deterministic (same sha256 on rebuild)
- **`tracegen` asserts that** every run in the mix has a deadline factor and profiles on every node in the node file, and that `cid`s are unique within a trace.
- **`main run` refuses to start if:**
  - any trace run lacks a profile on any node
  - the node file's `slots` disagree with the server's `/props`
  - `--out-dir` already has a completed run for the same (trace, policy, node file), unless `--force`
- **Every scheduled arrival produces exactly one row** (ok, error, timeout or unfinished). The summary reports `scheduled = ok + failed`, and analysis fails if they differ.
- **Analysis refuses to pool runs** whose catalog sha256, node file or cap differ, and labels any class under the floor as low-n.

### Code style and modularity

The aim is that teammates can switch any decision in `macrobenchmark-design.md` by changing a setting, not by rewriting code.

- **One place for every switchable decision:**
  - New `src/macro_config.py` holds named constants, each with a one-line comment: dataset sources and revisions, prompt templates, catalog filters (`MAX_PROMPT_TOKENS = 3584`), class boundaries, pool sizes, catalog seed, `MIXES` entries, `SLO_MACRO`, no-TPOT runs, default loads, arrival settings, durations, seeds, policies per tier and node-file paths.
  - Scripts import from it, and CLI flags override it. No decision value is repeated anywhere else.
- **Dataset adapters behind one interface:**
  - `src/catalog_sources/` has one module per dataset (`vqav2.py`, `coqa.py`, `sharegpt.py`), registered in a `SOURCES` dict.
  - Each implements `load(root) → records`, `build(record, rng) → (messages, image_path, reference)` and `score(answer, reference)` (or `None`).
  - Swapping ShareGPT for WildChat, or adding a dataset, takes one new module, one registry entry and one `RUNS` entry.
- **Derive, don't hard-code.** Modality lists, run-id lists, name abbreviations and family groups are derived from `RUNS` and `FAMILY`. This also fixes today's hard-coded lists in `main.py`, `tracegen.py` and `benchmark.py`.
- **New behavior goes behind flags or new names,** and defaults reproduce today's results. Never change an existing default, column meaning, file or results folder.
- **Match the existing code style:**
  - Standard library plus current dependencies. Add only `datasets`, `transformers` and `langdetect`, pinned in `requirements.txt`.
  - Small functions with docstrings, and type hints where the file already uses them.
  - A module docstring with usage lines, and argparse help on every flag.
  - Append-only CSV/JSON outputs, and UPPER_CASE constants at the top.
- **Tests** live in `tests/`, in the style of `analysis/phase2/test_*.py`, and run without AWS.

### Checks during coding (local, no AWS)

0. **Capture baselines first,** on the current `main` commit before any edit, into `tests/fixtures/baseline/`:
   - `tracegen make` outputs for each `traces/phase2/*.json` parameter set
   - `main.py capacity --nodes results/routing/nodes.json`
   - `main.py sim` on `traces/phase2/poisson-load0.8-s1.csv` (fixed seed, temporary output folder)
   - `analyze.py` tables on the existing results (temporary output folder)
   - `check_sim.py` output
   - JSON dumps of `load_costs` and `fit_service_model` for `results/routing/nodes.json`
   - the `benchmark.py` default run list
1. **After every change to an existing file,** rerun the regression tests that cover it. Stop and fix on any difference.
2. **Catalog:**
   - downloaded files match the recorded sizes and sha256
   - per-class counts, profiling pools and seed blocks meet the minimums
   - no `group_id` is in both splits, no prompt exceeds 3,584 tokens, and every image path exists
   - two builds give the same sha256
   - the `catalog.py stats` shares are copied into `macro_config.py`
   - 10 rendered requests per class are read by eye
3. **Loader:**
   - every class builds a `payload()` that `benchmark.messages_for` accepts
   - image data URLs decode to the right file
   - an out-of-range index raises an error instead of wrapping
4. **Tracegen:**
   - Macro traces have:
     - unique `cid`s and `prompt_tokens_est`
     - the configured factor per run
     - blank `tpot_slo_ms` for 09/10
     - disjoint seed blocks, including the 03/05/06 input blocks
     - per-run counts in `describe`
   - Bridge traces keep the source's arrival times, burst flags and order, with only the mapped runs swapped.
   - Old mixes are byte-identical to the baseline.
5. **Router and simulator:**
   - a unit test that `ect-token` equals `ect` at the class-median prompt and moves the right way otherwise
   - `sim` on a macro trace completes for `rr`/`least`/`ect`/`ect-token`/`slo` with `--deadlines trace --service token`
   - defaults reproduce the baseline
   - nothing is written under `results/routing/` when `--out-dir` points elsewhere
6. **Live runner, against a local mock server.** New `tests/mock_llama_server.py` serves `/v1/models`, `/props` with slots, and streamed tokens with configurable delays and failures. Check that:
   - every scheduled arrival yields exactly one row
   - the `--timeout` and `--max-drain` paths write error rows and free the stream
   - slot mismatches and duplicate (trace, policy, node file) runs are refused
   - `macro_queue.sh` in dry-run mode skips finished jobs, rotates policy order, checks hashes, and calls the shutdown hook on finish and on error
7. **Analysis, on synthetic results with known answers:**
   - the `per_class` table
   - VQA/CoQA rows count toward TTFT attainment without TPOT
   - paired differences and 60-second block bootstrap confidence intervals
   - low-n labels under the floor
   - refusal to pool mismatched catalog, node-file or cap
   - the non-steady flag on a synthetic growing backlog
   - deadline re-scoring at factors 2–6

### Regression tests

Each compares output on the current `main` commit, captured before any edit, with output after the changes, on the same inputs:

1. `tracegen make` with the parameters in each `traces/phase2/*.json` gives byte-identical CSV and JSON.
2. `main.py capacity --nodes results/routing/nodes.json` prints the same costs and capacity.
3. `main.py sim --trace traces/phase2/poisson-load0.8-s1.csv --nodes results/routing/nodes.json` with defaults reproduces the previous `sim_summary.csv` numbers (same seed).
4. `analysis/phase2/analyze.py` and `check_sim.py` on existing results give unchanged tables.
5. `fit_service_model` and `load_costs` on `results/routing/nodes.json` return identical values.
6. `benchmark.py --where` and the default run selection list only 00–08.
7. Rebuilding the catalog gives the same sha256, and macro trace generation is deterministic per seed.

### Tests after coding (before any AWS time)

- The full regression suite passes against the baselines.
- All new unit tests (checks 2–7 above) pass with one command (`python -m pytest tests analysis/phase2`), with no network or AWS access.
- **End-to-end dry run on a laptop,** producing every planned table and plot:
  1. Build the catalog on a small sample.
  2. Produce profiles from the mock server.
  3. Generate macro, S2, overload and bridge traces.
  4. Run `sim`.
  5. Run `main run` against three mock servers through `macro_queue.sh`.
  6. Run `analyze.py`.
- **Code review** of the full diff (`/code-review`), with fixes applied and tests rerun.

### Checks on AWS

- **Before the experiments:**
  - profiling into the `-macro` folders
  - the c7a accuracy, F1 and token spot checks
  - cross-node agreement from the profiling answers
  - a smoke test per scenario
  - `tracegen describe` on each trace
  - load-generator lateness under the heaviest setting
  - the Tier 0 pilot, which sets loads and confirms counts
- **After each tier:**
  - every run has `scheduled = ok + failed`
  - all runs in a comparison share catalog, trace, node-file and cap hashes
  - per-class counts against the floor are recorded
  - non-steady flags are reviewed
  - the simulator cross-check on the Tier 1 traces passes before the simulator is used for any claim

### Traps in the current code

- **New run ids break existing commands** unless the registry is split as above (`load_costs` exits on unprofiled runs).
- **Profile before you route.** Router and `tracegen` commands stop until every node has profiles for every run in the trace.
- **`profile_costs` keeps the latest row per run,** so never write check or top-up runs into the `-p2` folders.
- **Prompts must fit.** Each slot holds 4,096 tokens, including the 128-token answer; the catalog filter is 3,584.
- **The existing timeout is per read, not total** (`benchmark.py:233`).

## 8. Open questions for the team

1. When will `slo` run live on AWS?
2. When will stage-aware routing (`feature/stage-profiling`) and request moving be ready for S2 and M3?
3. How should these tiers fit role E's experiment matrix?
4. **Per-class counts:** accept 15 min × 3 seeds, where most classes fall under the ≈100 floor (section 2), or reallocate the same AWS time to fewer, longer runs?
   - **Reallocation:** live loads 0.8/1.0 at 30 min × 3 seeds, load 0.6 in the simulator and bridge only, bursts live at 0.8 only.
   - **Effect:** it roughly doubles per-class counts, but drops live load-0.6 and burst-at-1.0 data on the new mix.
   - **Timing:** decide before the first live run.

## 9. Limitations to state in the final report

- **Image requests aren't from real users:** crowdworker questions and our own description prompts, on clean COCO photos.
- **M2 natural variation is tested on text only;** image sizes vary in fixed steps (1, 2 or 4 images).
- **No audio in the core.**
- **Answer length:** answers are capped at 128 tokens, and the core has no long decodes.
- **Prompt sizes:** the content is real, but prompts are shorter than production's because of the 4,096-token slot.
- **Open-ended answers** (ShareGPT, image descriptions) aren't scored for quality, only for agreement and sanity.
- **Independent requests only:** without S3, nothing here says anything about cache-affinity routing.
- **Bursts are a stress pattern,** not calibrated to production.
- **Hardware:** three CPU nodes running one model. The results may not carry over to GPUs or larger models.
- **Statistics:** most classes fall under the ≈100-request floor at 15 min × 3 seeds, and are reported with median/p90 and confidence intervals.
- **ShareGPT** has selection bias (users shared conversations they found interesting) and an unclear license (academic use).
- **Simulator scope:** the simulator supports claims about baseline policies only.
- **Load generator:** request bodies are prebuilt, so online tokenization and image preparation aren't measured.

## 10. Completion criteria

Treat the macrobenchmark as complete only when all of these hold:
- The cluster configuration, catalog and traces are frozen, and their hashes are recorded with every run.
- The regression tests pass, so Phase 1/2 behavior is unchanged.
- Deadline and attainment definitions match between the simulator and the live runs.
- The load generator is validated and saturation is measured.
- At least one bounded live overload-and-recovery run exists per policy.
- Every strategy in a headline claim has live coverage, with the controlled comparisons from section 1.
- Headline metrics report uncertainty across runs, and classes under the floor are labeled.
- Every mechanism extrapolated through the simulator has been validated on live runs.

Prefer these checks and a few representative live comparisons over a bigger simulator grid. If something is unavailable, narrow the claim instead of stretching the evidence.
