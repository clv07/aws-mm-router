# Macrobenchmark design decisions

> Note (2026-12-09): the macro run ids 09–13 in this historical design note are now 20–24 (20 vqa, 21 coqa, 22/23/24 sharegpt s/m/l); 25 is the CoQA conversation turn.

The macrobenchmark replays a realistic mix of real user requests (images and text) through the whole routing system. It checks whether the routing conclusions from Phases 1–2 still hold for real traffic. The full plan and implementation spec are in [`macrobenchmark-plan.md`](macrobenchmark-plan.md).

Each decision below gives what was chosen, why, and how to change it. Most decisions are a single setting in `src/macro_config.py` or a command-line flag. "Before live runs" means the choice can be changed freely until the first live AWS run, but not after without re-running.

## Cluster and requests

**1. Node set:** c7a.2xlarge + c7i.xlarge (1 slot) + m8g.xlarge.
- **Why:** the same cluster as the Phase 1 routing and Phase 2 results, so results are comparable and profiles already exist. The m8g writes ≈2× faster than the c7a but reads images and long text slowest, which creates real read/write routing trade-offs.
- **Changeable later?** Yes: new node file, profile every run on the new nodes, regenerate traces, re-run. Results don't carry over between node sets.

**2. Datasets:** VQAv2 questions on COCO val2017, the existing COCO 2/4-image descriptions, CoQA and ShareGPT.
- **Why:** VQAv2 and CoQA were the group's picks. ShareGPT is the standard serving-benchmark chat set. The COCO images are already set up. VizWiz and VisionArena would be more realistic, but they break comparability with Phases 1–2.
- **Changeable later?** Yes: each dataset is one adapter module; swapping one means rebuilding the catalog and reprofiling that class.

**3. Audio:** left out of the core. The bridge experiment keeps the existing audio runs.
- **Why:** fewer classes means better statistics; the assignment lists text and images; LibriSpeech isn't real user audio and adds nothing beyond Phase 2.
- **Changeable later?** Yes: add runs 07/08 to the mix.

**4. Workload classes:** seven core classes:
- `vqa`
- image-2
- image-4
- `coqa`
- `sharegpt` short (<256 prompt tokens), medium (256–1,023) and long (1,024–3,584)

- **Why:** `ect` predicts from class medians, so classes must be fairly uniform; three ShareGPT classes give it a fair chance and test M2 within classes.
- **Changeable later?** Yes: class boundaries are a catalog parameter; changing them means relabeling and reprofiling the affected classes.

**5. Request formats:**
- **VQA:** one question per image, with "Answer the question using a single word or phrase."
- **CoQA:** one random turn per story, with earlier turns as history and a brief-answer instruction.
- **ShareGPT:** one random user turn per conversation, with history, oldest turns dropped to fit ≤3,584 tokens, English only.

- **Why:**
  - **VQA:** routing is reading-dominated either way, and the instruction gives clean accuracy scoring and a pure-reading class.
  - **CoQA:** keeps the conversational context and F1 scoring.
  - **ShareGPT with history:** produces more requests where both reading and writing matter, which is the hard routing case.
- **Changeable later?** Yes: prompt templates and turn selection live in `macro_config.py` and the dataset adapters; rebuild the catalog and reprofile.

**6. Sessions:** a later, optional scenario, not built now. The catalog keeps image, story and conversation IDs.
- **Why:** Phases 1–2 routed independent requests with caching off, and M1–M3 don't need sessions.
- **Changeable later?** Yes, but it needs new code: prompt caching, follow-up-aware traces and an affinity policy.

## Measurement setup

**7. Answer cap and slot size:** a 128-token cap and 4,096-token slots, with prompts filtered to ≤3,584 tokens.
- **Why:** continuity with Phases 1–2; the headroom allows a later 512-token cap without rebuilding the catalog.
- **Changeable later?** Yes: a higher cap means reprofiling every run, reported as a labeled extension.

**8. Long decode and M3:** deferred until the stage-aware routing and request-moving code runs live.
- **Why:** they depend on code that isn't ready.
- **Changeable later?** Yes: add those runs when the code lands.

**9. Long-context scenario (S2):** within 4,096 tokens: long ShareGPT, CNN/DailyMail 3,072-token documents and 4-image requests at 10% each, at load 0.8.
- **Why:** precise statistics for long prompts without distorting the core mix, using the existing setup. The c7i.xlarge is memory-limited.
- **Changeable later?** Yes: weights are a mix setting; contexts beyond 4,096 are an optional later extension that needs reprofiling.

**10. Correctness checks:**
- VQA official accuracy
- CoQA F1
- for open-ended answers: cross-node agreement, finish reasons, lengths and spot reads

- **Why:** correctness is a sanity gate, not a result. Different CPUs aren't bit-identical, so mismatches are investigated, not failed.
- **Changeable later?** —

**11. Profiling holdout:** a separate pool of 50 requests per class for profiling, split by image, story or conversation ID. Each seed uses its own disjoint block of trace requests.
- **Why:** prediction error is measured on requests the router has never seen, and the three seeds are truly independent samples.
- **Changeable later?** —

**12. What the router may know:** class and input token count, never output length. Adds `ect-token`: `ect` adjusted only for the request's prompt length.
- **Why:** this is what a real router can know, and `ect` vs `ect-token` isolates the value of knowing input length. That also splits a future `slo` win into "better information" vs "better scheduling".
- **Changeable later?** —

## Traffic

**13. Mix:** 50% image, 50% text.
- **Image half:** VQA 2/3, image-2 1/6, image-4 1/6.
- **Text half:** CoQA and ShareGPT split evenly, with ShareGPT's three classes at their natural shares.
- **Held-out mixes:** 70/30 and 30/70, mainly in the simulator.

- **Why:** the image share comes from production traffic, and the held-out mixes test whether policies still work when the mix changes.
- **Changeable later?** Yes: `tracegen --mix`.

**14. Load:** a pilot finds where the cluster saturates. Live runs at 0.6, 0.8 and 1.0 of capacity (adjusted after the pilot); the simulator covers 0.4–1.4. Absolute requests/second are always reported.
- **Why:** balanced coverage below, near and at saturation; matches Phase 2's grid in the simulator.
- **Changeable later?** Yes: `tracegen --load`.

**15. Arrivals:** Poisson plus Phase 2's on/off bursts (3× the rate for 20% of the time).
- **Why:** continuity with Phases 1–2. The bursts are burstier than production, so they're reported as a stress test.
- **Changeable later?** Yes: `tracegen --arrivals`.

**16. Deadlines:** factor × the class's fastest solo time:
- **3** for ShareGPT short and medium
- **4** for ShareGPT long, CoQA, CNN/DailyMail, VQA, image-2 and image-4

TTFT deadlines use the same factors. TPOT targets apply to every class except VQA and CoQA, whose answers are too short for TPOT to mean anything. Baseline policies are re-scored at factors 2–6.
- **Why:** the same rule as Phase 2, applied to the closest existing class.
- **Changeable later?** Yes: `tracegen --slo`; for commit-on-arrival policies, existing runs can even be re-scored.

## Experiments

**17. Run length:** 15-minute runs × 3 seeds, with policy order rotated per seed.
- **Why:** keeps AWS time down. Most classes fall under the ≈100-request floor and are reported with median/p90 and confidence intervals (open team question 4).
- **Changeable later?** Before live runs only: `tracegen --duration`.

**18. Overload and recovery:** one bounded live run per policy (5 minutes above saturation, then back to load 0.6).
- **Why:** the only live evidence of where each policy breaks and how it recovers.
- **Changeable later?** —

**19. Bridge to Phase 2:** 8 live runs replaying the exact Phase 2 live traces with real prompts, using the policies Phase 2 ran live.
- **Why:** any difference from Phase 2 is then caused by the workload content alone.
- **Changeable later?** —

**20. Simulator:**
- Used for breadth on baseline policies and checked against the live runs.
- Upgraded so simulated runtimes follow each request's token count, behind a flag (old behavior is the default).
- Reads deadlines from the trace.

- **Why:** cheap coverage of loads and mixes, and with the upgrade it can test M2. Claims about `slo` and M3 still need live runs.
- **Changeable later?** —

## Statistics and AWS time

**21. Statistics:**
- **Floor:** ≈100 requests per class per configuration, pooled over seeds.
- **Confidence intervals:** resample 60-second arrival blocks within each seed, and report each seed's own value next to the pooled value.
- **Headline results:** overall and by family (image, text).
- **Long-prompt class:** natural share with a lower floor (≈30); its precise statistics come from S2, and nothing is oversampled.
- **Small classes:** median/p90 with confidence intervals, labeled low-n.

- **Why:** requests within a run share queues, so the run is the real unit of replication; oversampling would distort the realistic workload.
- **Changeable later?** —

**22. Free analysis gains:** policies are compared request-by-request on identical traces, and prediction error is pooled per class across all live runs.
- **Why:** tighter M1 and M2 results at no AWS cost.
- **Changeable later?** —

**23. Free AWS savings:**
- correctness checks folded into profiling
- a simulator-guided pilot
- the bridge runs only the policies Phase 2 ran live
- all runs queued unattended, with automatic node shutdown

- **Why:** the same measurements for ≈3 fewer AWS hours, with no idle billing.
- **Changeable later?** —

**24. Decision rules fixed before any run:**
- **M1 holds** if every pairwise policy difference has the same sign as in Phase 2 and its confidence interval excludes 0.
- **M2 holds for a class** if `ect`'s median solo-time prediction error is at or below Phase 1's 29–34%.

- **Why:** fixing the rules before running keeps the analysis from being tuned to the results.
- **Changeable later?** Before live runs only.

## Code

**25. Existing behavior is protected:**
- New runs, profiles, node files and outputs live in separate folders.
- New behavior sits behind flags or new names whose defaults reproduce today.
- Regression tests compare old and new output on the same inputs.

- **Why:** Phase 1/2 results must stay reproducible.
- **Changeable later?** —

**26. Modularity:**
- Every switchable decision lives in `src/macro_config.py`.
- Each dataset is one adapter module behind a shared interface.
- Lists are derived from the run registry, never hard-coded.

- **Why:** teammates can switch any decision above by changing one setting.
- **Changeable later?** —

## Open questions for the team

1. When will `slo` run live on AWS?
2. When will stage-aware routing and request moving be ready for S2 and M3?
3. How should these tiers fit role E's experiment matrix?
4. **Per-class counts:** accept 15 min × 3 seeds (most classes under the floor), or reallocate the same AWS time to fewer, longer runs?
   - **Reallocation:** live loads 0.8/1.0 at 30 min, load 0.6 in the simulator and bridge only, bursts live at 0.8 only.
   - **Effect:** it roughly doubles per-class counts, but drops some live data points on the new mix.
   - **Timing:** decide before the first live run.

## Suggestions from review

- **Code readiness is the main risk.** Until `slo`, stage-aware routing and request moving run live, M3 and any `slo` claim stay open.
- **Redo the predictions** (plan section 6) once the new classes are profiled.
- **Per-class counts:** if the pilot shows a class under ≈50 pooled, run only the headline configuration (S1 Poisson 0.8) at 30 minutes, about 3 extra AWS hours.
- **Recheck ShareGPT class shares** after building the catalog. Including history makes prompts longer, so the short/medium/long split may differ from first-turn statistics.
- **Optional:** an Azure-calibrated burst setting in the simulator only. It costs no AWS time and shows whether realistic burstiness changes the ranking.
