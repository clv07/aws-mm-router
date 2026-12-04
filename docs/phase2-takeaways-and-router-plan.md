# Phase 2: profiling takeaways and router plan

Updated Dec 2, 2026. Deadline Dec 10. Replaces the Nov 30 meeting notes.
Numbers were rechecked against the result files on `main`, except rows marked *(notes)*.
Setup and commands: [phase2-experiment-plan.md](phase2-experiment-plan.md). Split method: [phase2-split.md](phase2-split.md).

## 1. Takeaways, by cost-model component

### Service time alone

| | c7a | c7i | m8g |
| --- | --- | --- | --- |
| Encode audio-40 | 7 s | 16 s | 66 s |
| Prefill, ms per token (1k / 3k prompt) | 6.8 / 7.7 | 16.5 / 17.8 | 19.5 / 39 |
| Decode, tok/s (chat) | 11.9 | 12.8 | 23.4 |

- **m8g is good at decode only.** Send it chat and short text.
- **One prefill rate per machine is enough** once encode time is taken out. Only the m8g needs a length term.
- **Image encode time follows image tokens, not image count.**
- **The c7i is probably running without AMX** (2.4-2.6x slower on text than its Phase 1 AMX-on run).

Change: image encode per token; m8g prefill length term; decide on AMX for the c7i and recalibrate.

### Interference

- **A request is blocked for about as long as its neighbour spends on encode + prefill.**
  Chat next to audio-40: +19 s on the c7a (neighbour's prompt time 18 s), +111 s on the m8g (104 s).
- **It is one-directional.** Chat slows 1.5-3.2x on the c7a and 5.6-23x on the m8g; the heavy neighbour at most 1.23x.
- **The block can hit before the first token,** so it breaks TTFT as well as TPOT.
- **Two decodes together:** free on the c7a (1.03x), costly on the m8g (1.87x).
- No data for the c7i. Each cell has only 3-5 requests.

Change: replace the flat 1.25x in `interference.py` with `extra time = neighbour's remaining encode + prefill time`,
in both directions. Add a decode-sharing factor per machine (c7a 1.0, m8g 1.9).

### Slots and queueing

- **More requests on one machine only wait** (c7a: 0.106 req/s at 2 requests, 0.074 at 4; small samples).
- **The m8g's second slot adds nothing** (pair gain 0.96-1.07).
- **Two large heavy requests on the c7a** gain little over running one after the other (0.97-1.2).

Change: treat the m8g as 1 slot. Do not pair two large heavy requests on the c7a.

### Network and split

- **Network is negligible:** under 50 ms per request *(notes)*. Leave it out.
- **Split is low priority:** the one working pair saves about 3 s and loses to the c7a alone.

### Calibration

- ECT still reads the old Phase 1 c7i profile, so its c7i predictions are too optimistic. Live calibration avoids this.

### Live routing so far (p95)

| Trace | ECT | `least` | RR |
| --- | --- | --- | --- |
| Poisson 0.6 | 63 s | 125 s | 514 s |
| Bursty 0.7 | 238 s | 509 s | not run |
| Poisson 1.0 | 90 s *(notes)* | 216 s *(notes)* | 847 s, 9 failed |

ECT wins everywhere, but bursts back up the c7i. The adaptive router has only a 2-node run *(notes)*.

## 2. Experiments still to run

| # | What | Why | Time |
| --- | --- | --- | --- |
| 1 | c7i: check AMX, new solo profile, interference pairs | No c7i matrix; ECT uses a stale profile | 1.5 h |
| 2 | Split rerun on c7a -> m8g and c7a -> c7i | All 42 rows failed; no `costs.json` yet | 1 h |
| 3 | Follow-up cost by where the KV cache is (section 3) | Where should a follow-up go? | about 1 h |
| 4 | `adaptive` on 3 nodes, same Nov 27 traces | Gives the "before" row | 1 h |
| 5 | Fixed-node baseline (all to c7a) | Required by the proposal | 20 min |
| 6 | Re-analyse `requests.csv` token times (no cluster) | Confirms the blocking rule per request | 0 |

**Done Dec 3–4** (`src/phase2_experiments.sh`, logs in `results/logs/2026-12-03/` and `2026-12-04/`). The c7i was
rebuilt with AMX on (probe: 203 AMX instructions, 8.85 ms/token prefill), so every c7i number before Dec 3 is AMX off.

| # | Results | Labels |
| --- | --- | --- |
| 1 | `results/phase1/c7i.2xlarge-p2__*`, `results/interference/c7i.2xlarge-p2__*` | AMX on |
| 2 | `results/split/aws-p3` (`costs.json`); c7a alone rows from an interrupted first try share the folder | `aws-check2` = quick check |
| 3 | `results/split/aws-rep` (idle), `aws-rep-load` (chat neighbour) | `aws-rep-check` = quick check |
| 4 | `results/routing/requests.csv`, `summary.csv` | cluster `aws-p2`, policy `adaptive` (AMX on, unlike the Nov 27 `aws-p2` rows) |
| 5 | same files | cluster `c7a-only`, policy `rr` |
| rerun | `ect`, `least`, `rr` on the same 3 traces | cluster `aws-p2-amx`; 11 `rr` requests timed out (900 s) on the m8g |

`requests.csv` and `summary.csv` were rewritten with the adaptive branch's new columns (empty for older rows).

## 3. Follow-up experiment

**Question.** When the next question about the same article, image or audio arrives, which machine should take it?
Method and command: [phase2-split.md](phase2-split.md).

**Variables**

| Variable | Values | Why |
| --- | --- | --- |
| Where the context's KV cache is (the main one) | In the slot; file on this machine; file on the other machine; nowhere | The router's choices for a follow-up |
| Which machine answers | m8g, c7i | Separates "reuse" from "which machine decodes" |
| Workload | Text 512, 1,024, 3,072; 4 images; audio-40 | Fetch time against KV size, and all three modalities |
| Load on the answering machine | Idle; a chat on its other slot | Does fetching a cache stall a neighbour, or get slowed by one? |

**Constants:** model, 128 output tokens, slot 0, one context per workload, the same question list, direct node-to-node
copy, `CACHE_RAM=0`. Requests run one at a time, one workload after another; workloads are never mixed.

**Three runs.** They use the same two machines in different roles:

| Run | Answers | Holds the copy | Other slot of the answering machine |
| --- | --- | --- | --- |
| 1 | m8g | c7i | Idle |
| 2 | c7i | m8g | Idle |
| 3 | m8g | c7i | Chat streaming |

Each run does all five workloads, with 2 follow-ups per reuse state and 2 with no reuse. Run 3 is the only place two
requests overlap: a text, image or audio follow-up next to a chat. Add the c7a once experiment 2 works.

**Measured:** time per follow-up, time to fetch the cache, prompt tokens actually processed (proof of reuse), and in
run 3 the chat's largest token gap against its gap alone.

**Expected takeaways** (guesses from the Nov 27 split run, to be confirmed):

1. **Reuse removes almost the whole prompt cost.** A follow-up should pay only the question and the answer, instead of
   up to about 100 s of prompt time for audio-40 on the m8g.
2. **Where the cache is hardly matters.** Loading took about 0.01 s and copying 0.5-1.2 s, so a file on another
   machine should cost about 1 s more than the slot.
3. **So a follow-up should go to the best decode machine,** not back to the machine that read the prompt. The router
   then only tracks which machine holds which file.
4. **Fetch time grows with KV size** as a straight line the router can use.
5. **Open:** whether fetching a cache stalls the chat next to it (run 3). If it does, the blocking rule of section 1
   needs a term for it.

If 2 turns out false (copies are slow under load, or loading is slow for big caches), follow-ups should stay on the
machine that holds the cache.

**What the router gets.** For a follow-up on machine n:

`finish = wait for n + fetch KV (0, restore, or copy + restore) + question prefill + decode on n`

Not tested on the cluster yet. Start with `--runs 01`: no WARNING lines expected.

## 4. Cost-model changes, in order

1. Blocking term in place of the 1.25x multiplier (both directions).
2. m8g = 1 slot; no two large heavy requests on the c7a.
3. Image encode per token; m8g prefill length term.
4. Same model in the simulator's `rate()`, then check simulated vs live p95 on the bursty trace.

## 5. Ablation (one change at a time)

| Variant | Question |
| --- | --- |
| ECT | Baseline |
| Stage predictor, no interference | Is stage modelling alone enough? |
| + flat 1.25x (current adaptive) | "Before" |
| + blocking term | Value of measured interference |
| - reverse delay | Does protecting running requests matter? |
| + m8g as 1 slot | Rule vs model |
| - TTFT/TPOT checks (deadline only) | Value of per-stage SLO checks |
| - live calibration (Phase 1 profiles) | Value of calibration |

Run all in the simulator; run ECT, current adaptive and the full model live on Poisson 1.0 and bursty 0.7.
Report SLO attainment, p50/p95, throughput, $ per 1k requests and decision time, per modality.
