# Stage-Aware Routing with EP+D Split (`stage-split`)

**Code:** [`src/router/stage.py`](../src/router/stage.py) (`StageRouter` with `split=True`), [`src/main.py`](../src/main.py) (`run --policy stage-split`). Tests: [`tests/test_stage_split.py`](../tests/test_stage_split.py).

**Builds on:** the `stage` policy ([routing-stage.md](routing-stage.md)) and the split measurements ([phase2-split.md](phase2-split.md), `results/split/aws-p3`).

**Results:** live runs on the AMX-on cluster (c7a.2xlarge, c7i.2xlarge with AMX, m8g.xlarge; router on a separate instance), Dec 5–6: [`results/routing-split/live-amx/`](../results/routing-split/live-amx/), all tables in [`tables.md`](../results/routing-split/live-amx/tables.md). The `rr`, `least`, `ect` and `adaptive` runs on seed-1 traces are the AMX-on runs on the `phase2-experiments` branch; every seed-2 run is from Dec 5–6. Where a point ran twice, tables show the mean and then each run.

## 1. Summary

- `stage-split` is `stage` plus one more kind of option: run a request's prompt work (encode + prefill) on one node, move its KV cache, and decode on another node.
- **Met all SLOs** (% of requests):

| Trace | `rr` | `least` | `ect` | `adaptive` | `stage` | `stage-split` |
| --- | --- | --- | --- | --- | --- | --- |
| Poisson 60%, seed 1 | 58.0 | 73.2 | **85.7** | 84.8 | **85.7** | 84.8 |
| Poisson 100%, seed 1 | 38.8 | 37.6 | 53.9 | 33.7 | 56.7 (52.8, 60.7) | **59.6** (56.2, 62.9) |
| Poisson 100%, seed 2 | 26.3 | 20.1 | 38.5 | 23.5 | **46.9** | 41.9 (37.4, 46.4) |
| Bursty 70%, seed 1 | 28.6 | 31.0 | 34.1 | 23.8 | 39.7 | **46.0** |

  - **Run-to-run variation is 7–9 points:** the same policy on the same trace gave 52.8 and 60.7 (`stage`), 56.2 and 62.9, and 37.4 and 46.4 (`stage-split`). Differences smaller than that are not reliable with one or two runs.
  - **At 100% load and on the bursty trace, `stage` and `stage-split` beat every baseline.** Over `adaptive`, `least` and `rr` the margin is 9–27 points (15–26 for `stage-split`). Over `ect`, the best baseline, it is +3 to +12: clear for `stage-split` on the bursty trace (+11.9) and `stage` at 100% load, seed 2 (+8.4), within the variation elsewhere. At 60% load `ect`, `adaptive`, `stage` and `stage-split` are within 1 point.
  - **`stage-split` vs `stage`:** ahead on the bursty trace (+6.3) and at 100% load, seed 1 (+2.9 on the mean; +3.4 and +2.2 when run in the same session); behind at 100% load, seed 2 (−5.0 on the mean). Only the bursty gap is close to the variation.
- **It fixes `stage`'s TPOT problem.** In `stage`, big prompts freeze the decodes already running on the same node. With the split, TPOT attainment is the best of all policies at 100% load and on the bursty trace: 85.7% vs 73.0% (bursty), 81.2% vs 73.9% and 76.8% vs 70.4% (100% load, seeds 1 and 2), and it also meets the most deadlines on those three traces.
- **What it gives up: TTFT, mostly chat's.** At 100% load, TTFT attainment is 71.9% vs 77.2% (seed 1) and 51.4% vs 61.5% (seed 2), and chat meets all SLOs 52% vs 59% and 43% vs 60% of the time. Image and audio gain most: at 100% load, seed 1, image meets all SLOs 68% vs 41% and audio 75% vs 61%.
- **Every split worked.** 34–49% of requests split (19–25% with `--no-hold`); all 807 splits in the 14 `stage-split` runs reused the KV cache on the decode node (`dst_prompt_n` = 1, no second encode), and none failed.
- **The copy is cheap.** Median 0.8 s, p95 1.2 s: 3% of a split request's TTFT at the median, 13% at p95. Fit from 807 live copies: 0.68 s + bytes ÷ 298 MB/s.
- **`rr` lost requests:** 9, 5 and 2 requests (Poisson 100% seeds 1 and 2, bursty) hit the 900 s read timeout on an overloaded node. They count as missing every SLO.

## 2. How the split option is scored

For a queued request *r*, `stage` scores (node, start) options ([routing-stage.md §3](routing-stage.md)). `stage-split` adds (src, dst, start) options for every allowed pair with src ≠ dst. Chat never splits.

| Step | Prediction |
| --- | --- |
| Prompt work on src | Starts once src's earlier prompt work is done, as in `stage`. It freezes src's decoding neighbours. |
| KV ready | End of prompt work + move time. Move time = save + copy + restore = 0.53 s + prompt tokens × 36.9 KB ÷ 247 MB/s (fit from `results/split/aws-p3`; save and restore take about 0.01 s each). |
| Decode on dst | Starts when dst first has a free slot after KV ready. A restored request does no prompt work, but dst's prompt work freezes its decode like any other. |
| TTFT | dst's first token − arrival, so the copy counts in the SLO. |
| Score | Same key as `stage`: fewest SLO violations (r's own, plus neighbours pushed past their deadline on src and on dst), then finish + `reverse_weight` × delay added to neighbours on both nodes. |

**Binding dst late.** At dispatch, the router only *plans* dst: a pending record holds a slot there from the predicted KV-ready time, so other requests see it. When the KV is ready, the request goes back into the router queue as a decode job. The job is scored like any other request, with three places it can decode:

- the planned dst (restore only);
- back on src (the slot file is still there; restore only);
- another node (one more copy).

This keeps a slot on dst free while src does the prompt work. In the sweeps, a few requests end up back on their src (`c7a>c7a` in the split counts).

**Slots.** With the split on, every request is sent with an explicit `id_slot`, and the router tracks which slot each one holds. That way a restore never lands in a slot that llama-server gave to another request.

For the same reason, `stage-split` starts a request "now" only when a slot is actually free. `stage` also starts one beside a running request that is overdue, and llama-server queues it.

## 3. Live run

**Prerequisites:**
- Every node runs llama-server with slot saving: `CACHE_RAM=0 ./src/run.sh qwen` (saves to `~/slots`). The router checks this at start and stops if a node refuses a slot action.
- The nodes file has `ssh` and `peer` for each node. For `--split-transport direct` (the default), each node can SSH to the others by their `peer` alias ([cluster-access.md](cluster-access.md)); `relay` copies through the router instead.
- Same model on every node.

**For each split request, the router:**
1. Sends the request to src with `max_tokens: 1`, `cache_prompt`, `id_slot`.
2. Saves the slot.
3. Copies the slot file to the planned dst.
4. Calls `kv_ready`, which places the decode.
5. Restores the slot on the chosen node; if that node is neither src nor the planned dst, it copies the file there first.
6. Streams the full request there with the same `id_slot`.
7. Deletes the slot files on every node involved.

**If something fails:**
- If the src request, save or copy fails, the request goes back into the queue and runs on a single node.
- If the restore fails, the request still runs on the chosen node, and llama-server recomputes the prompt.

**Output:**
- `results/routing/requests.csv`: as for other policies; `node` = where the request decoded, `queue_s` from its first dispatch, `ttft_s` = first token on dst.
- `results/routing/splits.csv`: one row per split:
  - src, planned and actual dst;
  - src prompt time and encode time;
  - save, copy and restore times, KV bytes;
  - when the KV was ready;
  - `restored`, `dst_prompt_n` (1 = the KV cache was reused) and `dst_encoding_ms` (0 = not re-encoded).

```bash
# AMX-on cluster profile (c7i Phase 1 and interference from Dec 3)
NODES=results/routing-split/nodes.aws-amx.json

# quick check: a few requests, then look for dst_prompt_n = 1 and restored = True in splits.csv
python src/main.py run --trace traces/phase2/poisson-load1.0-s1.csv --nodes $NODES \
  --policy stage-split --cluster aws-p2-amx --requests 15

# full runs (about 17 min each)
for t in poisson-load0.6-s1 poisson-load1.0-s1 poisson-load1.0-s2 onoff-load0.7-s1; do
  for p in stage stage-split; do
    python src/main.py run --trace traces/phase2/$t.csv --nodes $NODES --policy $p --cluster aws-p2-amx
  done
done
```

The `ect` baseline with AMX on already exists on the `phase2-experiments` branch (`results/routing`, cluster `aws-p2-amx`). `stage` has to be rerun with AMX on, because its live runs used the AMX-off c7i profile.

## 4. Ablation

Each component has its own switch, so every run changes one thing.

| Run | What it removes |
| --- | --- |
| `--policy stage-split` | Nothing: the full policy |
| `--policy stage` | EP+D split |
| `--policy stage-split --no-hold` | Holding at the router (requests still queue when every node is full) |
| `--policy stage-split --reverse-weight 0` | Delay added to neighbours, in the score |
| `--policy stage-split --no-learn` | Online correction of prompt and decode times per node |
| `--policy stage-split --no-interference` | Interference model: each request is predicted as if alone on its slot (no wait behind neighbours' prompt work, no decode freeze, no decode slowdown s(k)) |
| `--policy stage-split --split-pairs "c7a.2xlarge>m8g.xlarge"` | Split restricted to one pair |
| `--policy ect` | Stage model, router queue and split: the Phase 1 baseline |

**Live, met all SLOs (%)** (cluster labels `aws-p2-amx-nohold`, `-norev`, `-nolearn` on Dec 5 and `aws-p2-amx-abl-*` on Dec 6):

| Run | Poisson 100%, seed 1 | Bursty 70%, seed 1 |
| --- | --- | --- |
| `stage-split` (full) | 59.6 (56.2, 62.9) | 46.0 |
| `stage-split --no-hold` | **28.7** | **26.2** |
| `stage-split --reverse-weight 0` | 65.2 | 39.7 |
| `stage-split --no-learn` | 69.7 | 45.2 |
| `stage-split --no-interference` | 66.9 | 45.2 |
| `stage` (no split) | 56.7 (52.8, 60.7) | 39.7 |
| `ect` | 53.9 | 34.1 |

- **Holding at the router** is the one component whose effect is well beyond the 7–9 point run-to-run variation: −31 and −20 points without it.
- **The split** adds +2.9 and +6.3 points. Its clearer effect is on TPOT (§1).
- **The neighbour-delay term, online learning and the interference model** show no effect larger than the variation. Without them, `stage-split` scores 5–10 points higher at 100% load, seed 1, and 1–6 points lower on the bursty trace. Settling these needs 2–3 runs per point.

Not separable yet: the router queue itself, as opposed to holding. That needs a queue variant of `ect`; see experiment 6c in [phase2-experiment-plan.md](phase2-experiment-plan.md).

## 5. Limits and next steps

- **One or two runs per point.** Run-to-run variation is 7–9 points (§1), larger than most gaps between `stage`, `stage-split` and the ablation variants.
- **Chat TTFT.** The split costs chat TTFT, because split decodes land on the m8g, the node chats need free.
  - Possible fixes: keep one m8g slot for chat, or add a margin a split must beat the best single-node option by.
- **Wasted copies.** 25–40% of split requests decode back on their src, because the planned dst was full when the KV cache was ready; their copy to dst goes unused.
- **A split is decided once, at dispatch.** Only its decode node is chosen later, when the KV cache is ready.
- **Move cost** in the router is the fit from `aws-p3` (0.53 s + bytes ÷ 247 MB/s, idle nodes). The live fit is 0.68 s + bytes ÷ 298 MB/s; `--move-fixed 0.68 --move-mb-s 298` uses it.
