# Stage-Aware Routing: Results

**Code:** [`src/router/stage.py`](../src/router/stage.py) (the `stage` and `stage-tpot` policies), [`src/stagesim.py`](../src/stagesim.py) (stage-level simulator), [`src/main.py`](../src/main.py) (`run --policy stage`). Tests: [`tests/test_stage_router.py`](../tests/test_stage_router.py).

**Results:** live runs in [`results/routing-stage/`](../results/routing-stage/) and, for `adaptive`, [`results/routing-adaptive/`](../results/routing-adaptive/) (comparison table in [`compare.txt`](../results/routing-stage/compare.txt)); simulator in [`results/stagesim/`](../results/stagesim/).

Builds on: the Phase 1 routing benchmark ([routing-benchmark.md](routing-benchmark.md)) and experiment 4, interference ([phase2-interference.md](phase2-interference.md)).

## 1. Summary

- **`stage` meets the most SLOs in every live run.** At full load (100% of predicted capacity), 47.8% of requests met all three SLOs, compared with 41.0% for `ect`, 24.2% for `rr` and 12.4% for `least`. At 60% load the figures were 83.0% vs 77.7%. On the bursty trace, `stage` tied `ect` (32.5%).
- **`stage` beats `adaptive` live, on the same cluster and trace.** At 100% load, 47.8% of requests met all SLOs under `stage` vs 34.8% under `adaptive`; median latency was 21.6 s vs 27.5 s and p95 80.9 s vs 104.9 s. `adaptive` was also behind `ect` (41.0%). It met TPOT slightly more often (71.9% vs 70.2%). See section 5.1.
- **Most of the gain is in TTFT and in meeting deadlines.** At 100% load, 69.1% of requests met their TTFT SLO under `stage` (61.8% for `ect`) and 82.0% met their deadline (69.7%). Median end-to-end latency fell from 31.0 s to 21.6 s.
- **The node model matches experiment 4.** The simulator predicts experiment 4's 56 measured pair slowdowns with a median error of 2.3%.
- **The policy is cheap to run.** Its median decision time was 0.3–1.0 ms per request.
- **Above capacity, `stage` makes TPOT worse.** In simulation at 120–140% load, `stage` still has the best TTFT, but its TPOT attainment drops to 23–45%, well below every other policy (59–68%). The trade-off is discussed in section 6.
- **Limits:** each live setting ran with one seed, `rr` is missing on the bursty trace, and `adaptive` ran live only at 100% load. See section 7.

## 2. Why route by stage

Experiment 4 measured how llama-server behaves when two requests share a node:

1. **Prompt work runs one request at a time.** Prompt work is image or audio encoding plus prefill.
2. **Prompt work freezes every other request's decode on that node.** On s41, a chat request paused about 9 s next to an audio request. On the m8g, chat ran 17–23× slower than alone when paired with long text or audio.
3. **Decoding together costs little on the c7a but a lot on the m8g.** Two chats decoding side by side slow by 1.03× on the c7a, 1.24× on the c7i and 1.89× on the m8g.

`ect` from Phase 1 sees none of this. It treats a node's backlog as one pool of work drained at an average slot gain, so it can send a 3,072-token prompt next to a chat that is decoding, and that chat then stalls. `adaptive` (in `router.py`) applies one fixed slowdown factor to each pair of modalities. `stage` instead tracks where each running request is in its stages (encode, prefill, decode).

## 3. The `stage` policy

**Node model.** For every node, the router keeps a predicted timeline for each running request: when its prompt work ends and when it finishes. The timeline follows the three rules in section 2. Times come from the node's Phase 1 profile, as the median time of each workload alone. Decode slowdown comes from the chat × chat cell of experiment 4's matrix.

**Scoring an option.** For a queued request *r*, the router considers two kinds of option on each node *n*: start now, if *n* has a free slot, or start at one of the times a request on *n* is predicted to finish. For each option (*n*, `start`) it predicts:

```
prompt_start = max(start, end of every earlier request's prompt work on n)
ttft         = prompt_start + P(r, n) - arrival
finish       = first token + decode of r, slowed by s(k) while k requests decode beside it
added delay  = freeze of every neighbour decoding during r's prompt work
               + extra decode time the neighbours lose by sharing decode with r
```

- *TTFT:* *r*'s prompt work starts once every earlier request on *n* has finished its prompt work. `P(r, n)` is *r*'s prompt time alone on *n*.
- *Finish:* first token, plus *r*'s decode time, slowed by the requests decoding beside it.
- *Added delay:* for a neighbour decoding from `pe` (its prompt end) to `fin` (its finish), the freeze is the overlap of that interval with *r*'s prompt work: `max(0, min(fin, prompt_end) − max(pe, prompt_start))`.

The router picks the option with the fewest predicted SLO violations. These count *r*'s own TTFT, TPOT and deadline, plus any neighbour that *r* pushes past its deadline. Ties go to the earliest finish + `reverse_weight` × added delay.

**TPOT protection (`stage-tpot`).** With `protect_tpot` on, the score adds the time *r* pushes neighbours over their TPOT budget, weighted by `tpot_weight` (1.0), to the time part of the score, but only while *r* is alone in the router queue (`tpot_max_queue`, 1): under load, holding *r* to spare a neighbour's TPOT costs more requests their SLO than it saves. A neighbour's TPOT is measured the way the evaluation measures it, its decode span over `tokens − 1`, so its budget is `target × (tokens − 1)`; a neighbour that *r* newly pushes over it adds `(fin − pe + delay) − budget` seconds, where `delay` is the added delay *r* causes it. Neighbours already over budget, already pushed past their deadline (counted once, as a deadline violation), or with no TPOT target or fewer than 2 expected tokens add nothing. A request is never held past its own TTFT target when starting now meets it. Every DISPATCH line logs `tpot_violated` (neighbours newly pushed over) and `tpot_over` (the seconds), but they only change placement under `stage-tpot` and `stage-both`. The aim is to stop the router from freezing decoding requests (chat most of all) past their TPOT target, which `stage` allows above capacity (section 6).

**Holding.** If the best option starts later, the router keeps *r* in its own queue instead of sending it now. For example, an image request may wait for the c7a to come free rather than run now on the m8g, where it takes 3.5× longer. The router only holds a request if waiting improves the score by more than `--hold-margin` (1 s), and it re-evaluates the request at each completion. It serves the queue least slack first.

**Online correction.** As the run goes on, the router corrects its predictions:
- A request with no first token yet is still in prompt work.
- The first token marks the exact end of prompt work.
- A request past its predicted finish is treated as finishing now.
- Prompt and decode times per node are adjusted using requests that ran alone.

**What it costs.** Unlike Phase 1's `ect`, this policy needs four things:
- the experiment 4 interference profile per node;
- a router-side queue;
- the first-token callback from the server stream;
- SLOs per request.

Flags: `--policy stage` (or `stage-tpot`), `--no-hold`, `--hold-margin`, `--reverse-weight`.

## 4. Setup

**Cluster `aws-p2`** ([`nodes.aws.json`](../results/routing-stage/nodes.aws.json)), us-west-2. Every node runs Qwen2.5-Omni-3B Q8_0, with 2 slots and llama-server's default `-b`/`-ub` (no chunked prefill).

| Node        | $/hour | Decode slowdown, 2 decoding |
| ----------- | ------ | --------------------------- |
| c7a.2xlarge | 0.41   | 1.03                        |
| c7i.2xlarge | 0.357  | 1.24                        |
| m8g.xlarge  | 0.18   | 1.89                        |

**Traces** come from `traces/phase2/` and are made with `tracegen.py`.
- *Mix:* 50% chat, 20% text, 15% image, 15% audio.
- *Duration:* 15 minutes.
- *Load:* given as a share of the cluster's predicted capacity of 0.183 req/s, so 1.0 means 100% of capacity.

| Trace                | Arrivals                                   | Requests |
| -------------------- | ------------------------------------------ | -------- |
| `poisson-load0.6-s1` | Poisson, 60%                               | 112      |
| `poisson-load1.0-s1` | Poisson, 100%                              | 178      |
| `onoff-load0.7-s1`   | On/off bursts at 3× rate, 70% on average   | 126      |

**SLOs.** Each SLO is a multiple of the fastest time anyone measured for that workload alone, on any node:
- *Deadline:* the request must finish within this time of arriving. The multiple is 3× for chat and 4× for text, image and audio.
- *TTFT:* the same multiples, applied to time to first token.
- *TPOT:* 3× the fastest time per output token.

A request **meets its SLO** only if it meets all three. For chat on this cluster, the limits are a 17.8 s deadline, a 0.62 s TTFT and a 133 ms TPOT.

The baselines `rr`, `least` and `ect` ran on the same cluster with the same traces (`results/routing/`, cluster `aws-p2`).

## 5. Results

### 5.1 Live runs

Columns are the share of requests meeting each SLO, then latency in seconds. *Met all* means all three SLOs; *Chat met all* is the same for chat requests only. Every run completed every request, except `rr` at 100% load, where 9 requests failed. In each column, the best value is in bold.

**Poisson, 60% load**

| Policy  | Met all   | TTFT met  | TPOT met  | Deadline met | Chat met all | Median e2e | p95 e2e  | p95 TTFT | Chat p95 TTFT |
| ------- | --------- | --------- | --------- | ------------ | ------------ | ---------- | -------- | -------- | ------------- |
| rr      | 50.0%     | 58.0%     | 81.2%     | 66.1%        | 54.2%        | 26.3       | 513.6    | 491.5    | 469.7         |
| least   | 61.6%     | 74.1%     | 83.0%     | 75.9%        | 54.2%        | 17.7       | 124.7    | 86.5     | 68.3          |
| ect     | 77.7%     | **93.8%** | 83.0%     | 97.3%        | **93.2%**    | **11.0**   | **63.1** | 34.2     | **0.7**       |
| stage   | **83.0%** | **93.8%** | **87.5%** | **98.2%**    | 89.8%        | 11.6       | 64.2     | **30.5** | **0.7**       |

**Poisson, 100% load**

| Policy  | Met all   | TTFT met  | TPOT met  | Deadline met | Chat met all | Median e2e | p95 e2e  | p95 TTFT | Chat p95 TTFT |
| ------- | --------- | --------- | --------- | ------------ | ------------ | ---------- | -------- | -------- | ------------- |
| rr      | 24.2%     | 32.6%     | 65.2%     | 38.8%        | 22.6%        | 67.7       | 847.0    | 819.1    | 796.5         |
| least   | 12.4%     | 19.1%     | 66.3%     | 29.2%        | 7.5%         | 66.2       | 216.3    | 193.5    | 163.1         |
| ect      | 41.0%     | 61.8%     | 66.9%     | 69.7%        | **54.8%**    | 31.0       | 89.9     | 66.1     | 48.6          |
| adaptive | 34.8%     | 48.9%     | **71.9%** | 67.4%        | 24.7%        | 27.5       | 104.9    | 64.8     | 23.3          |
| stage    | **47.8%** | **69.1%** | 70.2%     | **82.0%**    | 52.7%        | **21.6**   | **80.9** | **51.0** | **17.4**      |

`adaptive` ran on 2026-12-03 with the same nodes, server settings and trace (run `20261203T084043Z`, all 178 requests completed, after calibrating itself on the cluster).

**On/off bursts, 70% load (no `rr` run)**

| Policy  | Met all   | TTFT met  | TPOT met  | Deadline met | Chat met all | Median e2e | p95 e2e   | p95 TTFT  | Chat p95 TTFT |
| ------- | --------- | --------- | --------- | ------------ | ------------ | ---------- | --------- | --------- | ------------- |
| least   | 23.0%     | 24.6%     | 65.9%     | 34.1%        | 18.8%        | 100.9      | 509.1     | 463.1     | 514.5         |
| ect     | **32.5%** | **42.1%** | **71.4%** | 54.0%        | **37.5%**    | 51.7       | 238.1     | 181.3     | 175.4         |
| stage   | **32.5%** | **42.1%** | 70.6%     | **55.6%**    | 34.4%        | **33.1**   | **206.1** | **174.8** | **95.6**      |

**What the numbers show.**
- **The gain over `ect` grows with load.** It is +5.3 points at 60% and +6.8 at 100%. Meeting deadlines improves most: +12.3 points at 100% load.
- **Bursts flatten the difference in SLOs met.** On the bursty trace both policies meet 32.5%, but `stage` has a 36% lower median latency (33.1 s vs 51.7 s) and halves chat's p95 TTFT (95.6 s vs 175.4 s). During a burst, many requests miss their SLO under either policy. `stage` gets the ones that do miss done sooner.
- **`stage` vs `adaptive` (100% load).** `stage` meets 13 points more SLOs (85 vs 62 requests). The difference is mostly chat: `adaptive` sent only 17 of 93 chats to the m8g (`stage`: 75), and 76 to the c7a and c7i, where they waited behind long prompts. Chat met its SLOs 24.7% of the time under `adaptive` vs 52.7% under `stage`. `adaptive` did better on the heavier requests: text 48.6% vs 40.0%, image 40.9% vs 27.3%, though worse on audio (46.4% vs 57.1%). It also kept 112 of 178 requests in its router queue (median 3.2 s). In the simulator, `adaptive` was predicted at 25.3% at this load; it did better live (34.8%) but still ranked below `ect` and `stage`, as predicted.
- **Chat gains least.** Under `ect`, chat already met its SLOs 93.2% of the time at 60% load. Chat is where `stage` sometimes loses a few points (e.g. 89.8% vs 93.2%), because it occasionally holds a chat or sends it to a slower node to avoid freezing a neighbour.

### 5.2 Where `stage` sent requests

| Load | Chat → m8g | Image → c7a | Audio → c7a | Requests waiting in router queue (median wait) |
| ---- | ---------- | ----------- | ----------- | ---------------------------------------------- |
| 60%  | 49 / 59    | 10 / 12     | 14 / 16     | 4 of 112 (9.8 s)                               |
| 100% | 75 / 93    | 14 / 22     | 20 / 28     | 63 of 178 (11.3 s)                             |
| 70% on/off | 43 / 64 | 5 / 14   | 16 / 19     | 76 of 126 (29.2 s)                             |

At 60% load `stage` behaves almost like `ect`, sending each modality to its fast node and rarely queuing. At 100% load and in bursts, it starts holding requests and spreading text across all three nodes, so that long prefills avoid nodes where a chat is decoding. Its median decision time is 0.3 ms at 60%, 0.5 ms at 100% and 1.0 ms in bursts (p99 5.2 ms). That is negligible next to request times of several seconds.

### 5.3 Simulator

**Validation** ([`results/stagesim/validate.txt`](../results/stagesim/validate.txt)). The simulator replays experiment 4's closed-loop pairs with the node model from section 3. Its predicted slowdowns match the 56 measured cells with a **median error of 2.3%**, including the extreme m8g cells: chat next to 3,072-token text, measured 23.45× and predicted 22.71×. The largest misses are on the c7a, where the measured slowdowns of 1.90× and 2.24× were predicted at about 1.5× and 1.8×.

**Simulator vs live.** At 60% load the simulator predicts 84.8% of requests meeting all SLOs under `stage` and 83.9% under `ect`; live, the figures were 83.0% and 77.7%. At 100% load it predicts 53.9% and 50.6%; live, 47.8% and 41.0%. The simulator gets the ranking right but overestimates `ect` by 6–10 points, since `ect`'s co-running interference is exactly what the live run punishes.

**Load sweep** ([`results/stagesim/sweep.txt`](../results/stagesim/sweep.txt), [`summary.csv`](../results/stagesim/summary.csv)). Share of requests meeting all SLOs, two seeds per load. `adaptive` is the earlier interference-aware router.

| Load | Seed | rr    | least | ect   | adaptive | stage     | stage TPOT met / ect TPOT met |
| ---- | ---- | ----- | ----- | ----- | -------- | --------- | ----------------------------- |
| 0.4  | 1    | 72.0% | 86.7% | 88.0% | **92.0%**| **92.0%** | 92.0% / 88.0%                 |
| 0.4  | 2    | 69.1% | 77.9% | 86.8% | **95.6%**| 92.6%     | 92.6% / 88.2%                 |
| 0.6  | 1    | 61.6% | 69.6% | 83.9% | 80.4%    | **84.8%** | 85.7% / 83.9%                 |
| 0.6  | 2    | 51.5% | 68.3% | 82.2% | 73.3%    | **87.1%** | 87.1% / 84.2%                 |
| 0.8  | 1    | 51.8% | 48.2% | **70.1%** | 57.7% | 69.3%    | 75.9% / 78.1%                 |
| 0.8  | 2    | 32.4% | 37.9% | 62.1% | 37.9%    | **62.8%** | 69.7% / 75.2%                 |
| 1.0  | 1    | 37.1% | 28.7% | 50.6% | 25.3%    | **53.9%** | 64.6% / 70.8%                 |
| 1.0  | 2    | 22.9% | 14.0% | 31.3% | 16.2%    | **38.5%** | 53.1% / 59.8%                 |
| 1.2  | 1    | 26.4% | 10.5% | 25.9% | 10.9%    | **30.5%** | 44.5% / 67.7%                 |
| 1.2  | 2    | 10.7% | 8.4%  | 12.9% | 10.2%    | **13.8%** | 33.8% / 60.9%                 |
| 1.4  | 1    | 12.3% | 5.1%  | 9.5%  | 4.0%     | **15.4%** | 39.9% / 64.0%                 |
| 1.4  | 2    | 5.5%  | 4.3%  | 7.8%  | 5.1%     | 7.0%      | 23.0% / 59.0%                 |

- From 0.6 to 1.0 load, `stage` matches or beats every other policy. This is the range where routing decisions matter most.
- At 0.4 load, `adaptive` does as well or slightly better. The cluster is mostly idle, so the stage model has little to optimize.
- Above 1.0, the queue grows without limit. Every policy meets few SLOs, and the result mostly reflects how long the trace is.

## 6. Trade-off: TPOT under overload

`stage`'s TTFT attainment stays the best at every load, but its TPOT attainment falls faster than any other policy's once load passes about 80% (last column of the sweep table). The cause is in the scoring:
- Missing TTFT or a deadline counts as a violation when it happens.
- A TPOT miss usually comes from a later request's prompt work freezing this request's decode. The router only counts that in the *later* request's added delay, and only as a tie-breaker after the violation count.

So when the cluster is overloaded, `stage` starts each prompt as early as it can, which repeatedly interrupts decodes already running. Possible fixes, in order of effort:

1. Count a neighbour's predicted TPOT miss as a violation, not only a deadline miss.
2. Raise `--reverse-weight` above 1 when the router queue is long.
3. Use chunked prefill (section 7) so prompt work no longer fully freezes decode. That would change the node model itself.

### 6.1 `stage-tpot` (fix 1)

`stage-tpot` adds the seconds a new request pushes its neighbours over their TPOT budget to its score (section 3). Three rules keep this from costing more SLOs than it saves:
- **Only when the router queue is otherwise empty.** Under load, holding a request to protect a neighbour delays every request waiting behind it.
- **No hold past the request's own TTFT target.** The first version could hold a request without limit, and that was its only effect.
- **One violation per neighbour.** A neighbour already pushed past its deadline is not counted again for TPOT.

Both policies also include a fix to `start_times`: a request running past its predicted finish still holds its slot, so a new request can start there only after it ends. Before the fix, the router could start a request on a full node, which inflated results above capacity.

What still limits TPOT: a big prompt (audio, images, long text) freezes the decode of every request already running on the same node. Big prompts can only go to the x86 nodes (m8g prefill is about 3× slower), so the router has little room to place them elsewhere. Removing the freeze needs prefill/decode separation or chunked prefill (section 7), not a different score.

## 7. Limits and next steps

- **One seed per live setting.** At 60% load the gap to `ect` (5 points on 112 requests) is about 6 requests. The simulator's seed 2 gives the same ranking with a larger gap (38.5% vs 31.3% at 100% load), but a live seed 2 at 100% load is the most useful extra run.
- **`adaptive` live only at 100% load.** Its 60% and bursty runs are still missing.
- **No `rr` on the bursty trace.** Add it so all three traces have a full comparison.
- **No 80% live point.** The simulator places the crossover where `stage` stops beating `ect` near 80% load. A live 80% run would check it.
- **No chunked prefill.** All runs used default `-b`/`-ub`. With `-b 256 -ub 256`, text prefill gives way to decode between chunks, which weakens rule 2 in section 2 for text. Rule 2 still holds for images and audio, since llama-server encodes and prefills media in one call. Next, rerun experiment 4's chat × text pairs with chunking, then rerun `stage` with the best chunk size and its matching node profiles (`results/phase1/*-b256__*`).
- **Static profiles.** Node times come from offline profiles plus online correction from requests that ran alone. A change in model, quantization or server flags needs a new profile and a new experiment 4 matrix.

## 8. Reproducing

```bash
# simulator: node-model validation and the load sweep
python src/stagesim.py validate --nodes results/routing-stage/nodes.aws.json
for t in traces/phase2/poisson-load*.csv traces/phase2/onoff-load0.7-s1.csv; do
  python src/stagesim.py run --trace $t --nodes results/routing-stage/nodes.aws.json
done

# live (cluster from docs/routing-cluster-runbook.md, tunnels on ports 18080-18082)
for t in poisson-load0.6-s1 poisson-load1.0-s1 onoff-load0.7-s1; do
  python src/main.py run --trace traces/phase2/$t.csv --nodes results/routing-stage/nodes.aws.json \
    --policy stage --cluster aws-p2
done
```

Live runs append to `results/routing/` (as do the `rr`/`least`/`ect` baselines). The `stage` rows were then moved to `results/routing-stage/`, and the `adaptive` rows to `results/routing-adaptive/`. `--policy adaptive` calibrates on the nodes the first time (about 12 minutes) and caches it in `config/adaptive.json` (the one used is saved in `results/routing-adaptive/adaptive.json`); it also needs a `results/routing/requests.csv` in its own column format, so move an older one aside first. Each live run takes about 17 minutes. The cluster costs about $0.95/hour.
