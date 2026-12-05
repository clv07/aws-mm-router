# Stage-Aware Routing with EP+D Split (`stage-split`)

**Code:** [`src/router/stage.py`](../src/router/stage.py) (`StageRouter` with `split=True`), [`src/main.py`](../src/main.py) (`run --policy stage-split`). Tests: [`tests/test_stage_split.py`](../tests/test_stage_split.py).

**Builds on:** the `stage` policy ([routing-stage.md](routing-stage.md)) and the split measurements ([phase2-split.md](phase2-split.md), `results/split/aws-p3`).

**Results:** live runs on the AMX-on cluster (c7a.2xlarge, c7i.2xlarge with AMX, m8g.xlarge; router on a separate instance), Dec 5: [`results/routing-split/live-amx/`](../results/routing-split/live-amx/), tables in [`tables.md`](../results/routing-split/live-amx/tables.md). The `rr`, `least`, `ect` and `adaptive` rows are the AMX-on runs on the `phase2-experiments` branch, except `ect` on Poisson 100% seed 2, which is from Dec 5. One run per point.

## 1. Summary

- `stage-split` is `stage` plus one more kind of option: run a request's prompt work (encode + prefill) on one node, move its KV cache, and decode on another node.
- **It fixes `stage`'s TPOT problem.** In `stage`, big prompts freeze the decodes already running on the same node. With the split, TPOT attainment goes up on every trace: 85.7% vs 73.0% on the bursty trace, 77.1% vs 70.4% and 78.7% vs 73.6% at 100% load.
- **Met all SLOs** (% of requests):

| Trace | `rr` | `least` | `ect` | `adaptive` | `stage` | `stage-split` |
| --- | --- | --- | --- | --- | --- | --- |
| Poisson 60%, seed 1 | 58.0 | 73.2 | **85.7** | 84.8 | **85.7** | 84.8 |
| Poisson 100%, seed 1 | 38.8 | 37.6 | 53.9 | 33.7 | 52.8 | **56.2** |
| Poisson 100%, seed 2 | – | – | 38.5 | – | **46.9** | 37.4 |
| Bursty 70%, seed 1 | 28.6 | 31.0 | 34.1 | 23.8 | 39.7 | **46.0** |

  - **Best** on the bursty trace (+6.3 over `stage`, +11.9 over `ect`) and at 100% load, seed 1 (+2.3 over `ect`).
  - **Ties** at 60% load; **loses** at 100% load, seed 2 (−9.5 vs `stage`).
- **What it gives up: TTFT, mostly chat's.** At 100% load, seed 2, TTFT attainment drops from 61.5% to 45.8% and chat meets all SLOs 35% of the time vs 60% under `stage`. Image and audio gain most: at 100% load, seed 1, audio meets all SLOs 71% of the time vs 50%.
- **Every split worked.** 37–47% of requests split; all 402 splits in the 7 `stage-split` runs reused the KV cache on the decode node (`dst_prompt_n` = 1, no second encode), and none failed.
- **The copy is cheap.** Median 0.8 s, p95 1.2 s: 3% of a split request's TTFT at the median, 12% at p95. Fit from 402 live copies: 0.69 s + bytes ÷ 306 MB/s.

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

**Live, Poisson 100%, seed 1** (the `aws-p2-amx-nohold`, `-norev` and `-nolearn` cluster labels):

| Run | Met all | TTFT | TPOT | Deadline |
| --- | --- | --- | --- | --- |
| `stage-split` | 56.2 | 69.7 | 78.7 | 86.0 |
| `stage-split --no-hold` | 28.7 | 39.9 | 69.7 | 59.6 |
| `stage-split --reverse-weight 0` | 65.2 | 73.6 | 87.1 | 88.8 |
| `stage-split --no-learn` | 69.7 | 81.5 | 85.4 | 93.8 |
| `stage` | 52.8 | 73.6 | 73.6 | 83.7 |
| `ect` | 53.9 | 74.7 | 72.5 | 82.0 |

- Holding at the router matters most: without it, `stage-split` falls to 28.7%.
- Turning off online learning or the neighbour-delay term scored higher than the full policy. With one run per point, this needs a repeat run before it can be read as a real effect.

Not separable yet: the router queue itself, as opposed to holding. That needs a queue variant of `ect`; see experiment 6c in [phase2-experiment-plan.md](phase2-experiment-plan.md).

## 5. Limits and next steps

- **One run per point.** Run-to-run variation is not measured yet.
- **Chat TTFT.** The split costs chat TTFT, because split decodes land on the m8g, the node chats need free.
  - Possible fixes: keep one m8g slot for chat, or add a margin a split must beat the best single-node option by.
- **Wasted copies.** 25–40% of split requests decode back on their src, because the planned dst was full when the KV cache was ready; their copy to dst goes unused.
- **A split is decided once, at dispatch.** Only its decode node is chosen later, when the KV cache is ready.
- **Move cost** in the router is the fit from `aws-p3` (0.53 s + bytes ÷ 247 MB/s, idle nodes). The live fit is 0.69 s + bytes ÷ 306 MB/s; `--move-fixed 0.69 --move-mb-s 306` uses it.
