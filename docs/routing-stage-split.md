# Stage-Aware Routing with EP+D Split (`stage-split`)

**Code:** [`src/router/stage.py`](../src/router/stage.py) (`StageRouter` with `split=True`), [`src/stagesim.py`](../src/stagesim.py) (simulator), [`src/main.py`](../src/main.py) (`run --policy stage-split`). Tests: [`tests/test_stage_split.py`](../tests/test_stage_split.py).

**Builds on:** the `stage` policy ([routing-stage.md](routing-stage.md)) and the split measurements ([phase2-split.md](phase2-split.md), `results/split/aws-p3`).

**Results:** simulator sweeps in [`results/routing-split/`](../results/routing-split/). No live run yet.

## 1. Summary

- `stage-split` is `stage` plus one more kind of option: run a request's prompt work (encode + prefill) on one node, move its KV cache, and decode on another node.
- **It fixes `stage`'s TPOT problem.** In `stage`, big prompts freeze the decodes already running on the same node. With the split, prompts run on the fast-prompt nodes and decodes move away from them.
  - With the c7i's AMX on, at 120–140% load, TPOT attainment is 78–82% with the split vs 24–50% under `stage`.
- **SLO attainment, simulator, AMX on** ([`sim-sweep-amx.txt`](../results/routing-split/sim-sweep-amx.txt)):
  - **Wins clearly:** 75.2% vs 62.8% at 80% load (seed 2), 65.7% vs 51.7% at 100% load (seed 1), 43.7% vs 36.5% on the bursty trace.
  - **Ties or loses by about 1 point:** at 40% load (seed 2), 100% (seed 2), 120% (seed 1) and 140% (seed 1).
  - **At 60% load (seed 1):** `ect` is best (85.7%, vs 84.8% for `stage-split` and 82.1% for `stage`).
  - **What it gives up:** some TTFT, mostly chat's. For example, at 80% load (seed 1) chat meets all SLOs 66.2% of the time vs 81.7% under `stage`.
- **With AMX off,** as in the live `stage` runs ([`sim-sweep-aws-p2.txt`](../results/routing-split/sim-sweep-aws-p2.txt)), the gain is larger: 71.3% vs 53.9% at 100% load (seed 1) and 49.2% vs 34.9% on the bursty trace. With AMX on, the c7i's prompt work is nearly as fast as the c7a's, so splitting has less to gain.
- **It holds up when the copy is slower than measured.** At 100% load (AMX off), a copy 3× slower gives 66.3% and 6× slower gives 64.6%, vs 53.9% for `stage`.
- **The router queue matters even more with the split.** With `--no-hold`, `stage-split` drops to 18.5% at 100% load (AMX off).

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

Each component has its own switch, so every run changes one thing. The same flags work in `stagesim.py run` and `main.py run`.

| Run | What it removes |
| --- | --- |
| `--policy stage-split` | Nothing: the full policy |
| `--policy stage` | EP+D split |
| `--policy stage-split --no-hold` | Holding at the router (requests still queue when every node is full) |
| `--policy stage-split --reverse-weight 0` | Delay added to neighbours, in the score |
| `--policy stage-split --no-learn` | Online correction of prompt and decode times per node |
| `--policy stage-split --split-pairs "c7a.2xlarge>m8g.xlarge"` | Split restricted to one pair |
| `--policy ect` | Stage model, router queue and split: the Phase 1 baseline |

**Simulator, AMX off, `stage-split` with one switch flipped:**

| Trace | Full | `--no-hold` | `--reverse-weight 0` | `--no-learn` | Copy 3× slower |
| --- | --- | --- | --- | --- | --- |
| Poisson 100%, seed 1 | 71.3% | 18.5% | 65.7% | 71.3% | 66.3% |
| Poisson 100%, seed 2 | 50.3% | 15.6% | 46.9% | 47.5% | 44.1% |
| On/off 70% | 49.2% | 21.4% | 42.9% | 52.4% | 46.0% |

Not separable yet: the router queue itself, as opposed to holding. That needs a queue variant of `ect`; see experiment 6c in [phase2-experiment-plan.md](phase2-experiment-plan.md).

## 5. Limits and next steps

- **Simulator only so far.** The simulator overestimated `ect` by 6–10 points against live runs ([routing-stage.md §5.3](routing-stage.md)). The split adds parts it doesn't model:
  - copies competing for the network;
  - a restore waiting behind a running batch;
  - variation in copy time (it uses the predicted move time as the actual one).
- **Chat TTFT.** At low and middle loads, the split costs chat a few TTFT points. Its decodes land on the m8g, the node chats need free.
  - Possible fixes: keep one m8g slot for chat, or add a margin a split must beat the best single-node option by.
- **A split is decided once, at dispatch.** Only its decode node is chosen later, when the KV cache is ready.
- **Move cost is a fixed fit** from `aws-p3` (one copy at a time, idle nodes). The live `splits.csv` gives copy times under load, to refit `--move-fixed` and `--move-mb-s`.
