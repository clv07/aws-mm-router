"""Stage-aware routing: the `stage` policy.

Built on the adaptive router's queue and live replay (router.py, main.py), but instead of a slowdown
factor per (new request's modality, running request's modality) it keeps a predicted timeline of
every request running on each node (when its prompt work ends and when it finishes) and schedules a
new request against where those requests are in their stages.

Node model (what experiment 4 measured on llama-server):
  * Prompt work (image/audio encoding + prefill) runs one request at a time, first come first served.
  * While any request on a node is in prompt work, every other request on that node produces no
    tokens (its decode is frozen). Chat's longest pause next to a neighbour ~= the neighbour's
    prompt time alone.
  * Requests decoding together each slow by the node's decode slowdown s(k), measured from the chat
    x chat cell of results/interference/<profile>/matrix.csv (c7a ~1.03, m8g ~1.89 for k = 2).

For a queued request r and a node n, the router considers starting r now (if n has a free slot) and
at each time a running request on n is predicted to finish (queue timing: wait for a slot, or wait
until n is past a neighbour's stage). For each (node, start time) it predicts
  prompt_start = max(start, end of every earlier request's prompt work on n)
  ttft         = prompt_start + P(r, n) - arrival
  finish       = ttft end + decode of r, with s(k) for the requests still decoding beside it
  added delay  = freeze of every neighbour that is decoding during r's prompt work
                 + extra decode time from sharing decode with r
and picks the option with the fewest SLO violations (r's TTFT, TPOT, deadline, plus deadlines it
pushes neighbours past), then the earliest finish + reverse_weight * added delay. If the best option
starts later than now, r is held in the router queue (it is re-evaluated at the next completion).
Requests are served least slack first.

Predicted timelines are corrected as the router observes them: a request with no first token yet is
still in prompt work, the first token marks the end of prompt work exactly, and a request past its
predicted finish is treated as finishing now.
"""
from __future__ import annotations

import csv
import logging
import math
from pathlib import Path
from statistics import median

from benchmark import RESULTS_DIR, RUNS

from .router import INF, Router
from .prefix import ResidentSlots, confirmed_prefix, observed_cached, resident_task

logger = logging.getLogger(__name__)

INTERFERENCE_DIR = Path("results/interference")
EPS = 1e-3
STAGE_POLICIES = {
    "stage": (False, False),
    "stage-tpot": (True, False),
    "stage-prefix": (False, True),
    "stage-both": (True, True),
}
STAGE_DEFAULTS = dict(
    reverse_weight=1.0,    # weight of the delay r adds to its neighbours in the score
    hold=True,             # may keep r in the queue for a better (node, later start)
    hold_margin_s=1.0,     # hold only if waiting beats starting now by more than this (s of score)
    max_hold_s=INF,        # never hold a request that has already waited this long
    learn=True,            # correct prompt and decode time per node from requests that ran alone
)


### node tables from Phase 1 / experiment 4 ###

def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def solo_rows(profile):
    """Successful concurrency-1 Phase 1 requests with server prompt timing (prompt_ms includes encoding)."""
    rows = []
    for name in ("requests.csv", "requests_v2.csv"):
        path = RESULTS_DIR / profile / name
        if path.exists():
            rows += [r for r in _read(path)
                     if r.get("concurrency") == "1" and r["status"] == "ok"
                     and r.get("server_prompt_ms") and r.get("tpot_ms") and r.get("output_tokens")]
    return rows


def load_stage_table(nodes, output_mode="natural"):
    """Per node and workload: median alone prompt_s (encode + prefill), tpot_s, output and prompt tokens.

    From the node's Phase 1 profile (nodes.json `profile`), rows of output_mode when there are any.
    A workload a node lacks is estimated from the other nodes x this node's median ratio to them."""
    table = {}
    for name, cfg in nodes.items():
        rows = solo_rows(cfg["profile"])
        own = {}
        for run in RUNS:
            rs = [r for r in rows if r["run"] == run]
            rs = [r for r in rs if r.get("output_mode", "natural") == output_mode] or rs
            if rs:
                own[run] = {
                    "prompt_s": median(float(r["server_prompt_ms"]) / 1000 for r in rs),
                    "tpot_s": median(float(r["tpot_ms"]) / 1000 for r in rs),
                    "out": median(float(r["output_tokens"]) for r in rs),
                    "prompt_tokens": median(float(r["prompt_tokens"]) for r in rs if r["prompt_tokens"]),
                }
        table[name] = own
    for name, own in table.items():
        for run in RUNS:
            if run in own:
                continue
            guesses = []
            for other, ref in table.items():
                shared = [r for r in own if r in ref]
                if other == name or run not in ref or not shared:
                    continue
                guesses.append({
                    key: ref[run][key] * (median(own[r][key] / ref[r][key] for r in shared)
                                          if key in ("prompt_s", "tpot_s") else 1.0)
                    for key in ref[run]})
            if not guesses:
                raise SystemExit(f"no Phase 1 profile has solo stage timing for run {run}")
            own[run] = {key: median(g[key] for g in guesses) for key in guesses[0]}
            logger.warning("STAGE_TABLE_ESTIMATED node=%s run=%s", name, run)
    return table


def load_decode_slowdown(nodes, default=1.5):
    """Per node, the decode slowdown of two requests decoding together.

    nodes.json `decode_slowdown` if given, else the chat x chat cell of experiment 4's matrix for
    the node's profile, else `default`."""
    out = {}
    for name, cfg in nodes.items():
        if cfg.get("decode_slowdown"):
            out[name] = float(cfg["decode_slowdown"])
            continue
        path = INTERFERENCE_DIR / cfg.get("interference_profile", cfg["profile"]) / "matrix.csv"
        cell = None
        if path.exists():
            cell = next((r for r in _read(path) if r["run"] == "00" and r["other_run"] == "00"
                         and r.get("decode_slowdown")), None)
        if cell:
            out[name] = float(cell["decode_slowdown"])
        elif (phase1 := phase1_decode_slowdown(cfg["profile"])) is not None:
            out[name] = phase1
        else:
            out[name] = default
            logger.warning("DECODE_SLOWDOWN_DEFAULT node=%s value=%.2f", name, default)
    return out


def phase1_decode_slowdown(profile):
    """Median chat tpot at concurrency 2 / concurrency 1 (2 slots, fixed output) in a Phase 1 profile."""
    path = RESULTS_DIR / profile / "requests_v2.csv"
    if not path.exists():
        return None
    rows = [r for r in _read(path) if r["status"] == "ok" and r["run"] == "00" and r.get("tpot_ms")
            and r.get("output_mode") == "fixed" and r.get("slots", "2") == "2"]
    tpot = {c: [float(r["tpot_ms"]) for r in rows if r["concurrency"] == c] for c in ("1", "2")}
    if not tpot["1"] or not tpot["2"]:
        return None
    return median(tpot["2"]) / median(tpot["1"])


def slowdown_k(s2, k):
    """Decode slowdown with k requests decoding together: 1 alone, s2 for two, linear beyond."""
    return 1.0 if k <= 1 else 1.0 + (k - 1) * (s2 - 1.0)


### the router ###

class StageRouter(Router):
    """Stage-aware router (policy `stage`); see the module docstring."""

    def __init__(self, nodes, stage_table, decode_slowdown, seed=0, params=None, policy="stage"):
        costs = {n: {run: t["prompt_s"] + t["out"] * t["tpot_s"] for run, t in stage_table[n].items()}
                 for n in nodes}
        super().__init__(policy, nodes, costs, {n: 1.0 for n in nodes}, seed)
        self.protect_tpot, self.reuse_prefix = STAGE_POLICIES[policy]
        self.slots_inventory = ResidentSlots(self.slots) if self.reuse_prefix else None
        self.slot_probe = None
        self.table = stage_table
        self.s2 = dict(decode_slowdown)
        self.params = {**STAGE_DEFAULTS, **(params or {})}
        self.c_prompt = {n: 1.0 for n in self.names}   # learned actual / table prompt time
        self.c_decode = {n: 1.0 for n in self.names}   # learned actual / table time per token
        self.output_estimates = {}
        self.prompt_tokens_by_run = {}
        first = self.names[0]
        for run in stage_table[first]:
            self.output_estimates[run] = median(stage_table[n][run]["out"] for n in self.names)
            self.prompt_tokens_by_run[run] = stage_table[first][run]["prompt_tokens"]

    # --- predicted state of a node ---

    def view(self, node, now):
        """Running requests on node as [(record, prompt_end, finish)], corrected by what was observed."""
        out = []
        for rec in self.active[node].values():
            pe, fin = rec["prompt_end"], rec["finish"]
            if rec.get("first_token_s") is None:
                if pe < now + EPS:          # no first token yet: still in prompt work
                    fin += now + EPS - pe
                    pe = now + EPS
            else:
                fin += rec["first_token_s"] - pe   # shift by the observed end of prompt work
                pe = rec["first_token_s"]
            out.append((rec, pe, max(fin, now + EPS, pe)))
        return out

    def predict_alone(self, request, node):
        """(prompt_s, tpot_s, expected output tokens) of request alone on node."""
        t = self.table[node][request.run]
        return (t["prompt_s"] * self.c_prompt[node], t["tpot_s"] * self.c_decode[node],
                self.estimate_output_tokens(request))

    def decode_end(self, node, start, tokens, tpot, peer_finishes):
        """When `tokens` tokens are decoded from `start`, sharing decode with peers until their finish."""
        t, left = start, tokens
        for f in sorted(x for x in peer_finishes if x > start) + [INF]:
            k = 1 + sum(x > t for x in peer_finishes)
            step = tpot * slowdown_k(self.s2[node], k)
            if t + left * step <= f:
                return t + left * step
            left -= (f - t) / step
            t = f
        return t

    def evaluate(self, request, node, start, now, view=None, slot=None):
        """Predicted outcome of starting request on node at `start` (now or a predicted finish time)."""
        view = self.view(node, now) if view is None else view
        peers = [(rec, pe, fin) for rec, pe, fin in view if fin > start + EPS]
        prompt_s, tpot_s, out = self.predict_alone(request, node)
        evidence = request.prefix_by_node.get(node) if self.reuse_prefix else None
        cached = 0
        if slot is not None and start <= now:
            warm_prompt = request.warm_prompt_by_node.get(node)
            if warm_prompt is not None and math.isfinite(warm_prompt) and warm_prompt > 0:
                cached = self.slots_inventory[node, slot].cached(evidence)
                if cached:
                    prompt_s = warm_prompt
        prompt_start = max([start] + [pe for _, pe, _ in peers])
        prompt_end = prompt_start + prompt_s
        finish = self.decode_end(node, prompt_end, out, tpot_s, [fin for _, _, fin in peers])

        # Reverse interference: freeze of decoding neighbours + shared decode.
        delays, pushed, peer_tpot_violations = {}, 0, 0
        s2 = self.s2[node]
        for i, (rec, pe, fin) in enumerate(peers):
            freeze = max(0.0, min(fin, prompt_end) - max(pe, prompt_start))
            new_fin = fin + freeze
            others = 1 + sum(f > prompt_end for j, (_, _, f) in enumerate(peers) if j != i)
            share = max(0.0, min(new_fin, finish) - max(pe, prompt_end))
            extra = share * (slowdown_k(s2, others + 1) / slowdown_k(s2, others) - 1.0)
            peer = rec["request"]
            delay = freeze + extra
            delays[peer.id] = delay
            if self.protect_tpot and delay > 0:
                expected = rec.get("expected_output_tokens")
                target = self.request_slos.get(peer.id, {}).get("tpot_s")
                if expected and expected > 0 and math.isfinite(expected) and target is not None:
                    peer_tpot_violations += (fin - pe) / expected <= target < (fin - pe + delay) / expected
            if fin <= peer.deadline < fin + delay:
                pushed += 1

        slo = self.request_slos.get(request.id, {})
        ttft = prompt_end - request.arrival
        tpot = (finish - prompt_end) / out if out else 0.0
        violations = (int(ttft > slo.get("ttft_s", INF)) + int(tpot > slo.get("tpot_s", INF))
                      + int(finish > request.deadline) + pushed + peer_tpot_violations)
        added = sum(delays.values())
        return {
            "node": node, "start": start, "prompt_s": prompt_s, "tpot_s": tpot_s, "out": out,
            "prompt_start": prompt_start, "prompt_end": prompt_end, "completion_s": finish,
            "ttft_s": ttft, "tpot": tpot, "violations": violations, "added_delay_s": added,
            "delays": delays, "queue_wait_s": max(0.0, now - request.arrival),
            "slot_id": slot, "cached_positions": cached,
            "uncached_positions": evidence.full_positions - cached if evidence else None,
            "hit_ratio": cached / evidence.full_positions if evidence else None,
            "key": (violations, finish + self.params["reverse_weight"] * added, finish),
        }

    def start_times(self, node, now, view):
        """Now if node has a free slot, and each predicted finish after which a slot is free."""
        slots = self.slots[node]
        times = [now] if len(view) < slots else []
        fins = sorted(fin for _, _, fin in view)
        for i, f in enumerate(fins):
            if len(fins) - (i + 1) < slots:
                times.append(f)
        return sorted(set(times))

    def options(self, request, now):
        """Every feasible (node, start) option for request, best first."""
        out = []
        for node in self.names:
            if not self.healthy[node] or request.run in self.mem_limit[node]:
                continue
            view = self.view(node, now)
            for t in self.start_times(node, now, view):
                if self.reuse_prefix and t == now:
                    out.extend(self.evaluate(request, node, t, now, view, slot)
                               for slot in range(self.slots[node])
                               if self.slots_inventory[node, slot].owner is None)
                else:
                    out.append(self.evaluate(request, node, t, now, view))
        return sorted(out, key=lambda c: (c["key"], c["start"]))

    def pick_adaptive(self, now):
        """The least-slack queued request that should start now, with its option; None if none."""
        best = None
        for request in self.queue:
            opts = self.options(request, now)
            if not opts:
                continue
            now_opts = [c for c in opts if c["start"] <= now + EPS]
            if not now_opts:
                continue                                   # every node is full: wait for a slot
            choice, top = now_opts[0], opts[0]
            if top is not choice and self.params["hold"] and now - request.arrival < self.params["max_hold_s"]:
                gain = (choice["key"][0] - top["key"][0], choice["key"][1] - top["key"][1])
                if gain[0] > 0 or gain[1] > self.params["hold_margin_s"]:
                    logger.debug("HOLD req=%s for=%s start=%.3f gain=%s", request.id, top["node"],
                                 top["start"], gain)
                    continue
            key = (request.deadline - choice["completion_s"], request.arrival, str(request.id))
            if best is None or key < best[0]:
                best = (key, request, choice)
        return best[1:] if best else None

    # --- events ---

    def dispatch(self, now, arrived=None, finished=None):
        return self.dispatch_adaptive(now, arrived, finished)

    def dispatch_adaptive(self, now, arrived=None, finished=None, telemetry=None):
        """Handle an arrival or completion, then start queued requests; returns [(request, node)]."""
        out = []
        with self.lock:
            snapshots = self.refresh_slots(finished) if self.slot_probe is not None else {}
            if arrived is not None:
                self.queue.append(arrived)
            if finished is not None:
                request, node, actual_s, success = finished
                rec = self.active[node].get(request.id)
                if rec is not None:
                    if self.reuse_prefix:
                        self.finish_slot(request, node, rec, success, telemetry or {}, snapshots.get(node))
                    start_s = rec.get("http_start_s")
                    self.completed_overlaps[request.id] = self._calculate_overlap_locked(request, node, now)
                    if start_s is not None and now >= start_s:
                        self.completed_intervals[node].append({
                            "id": request.id, "modality": request.modality,
                            "start_s": start_s, "end_s": now})
                    self.active[node].pop(request.id)
                    self.running[node].pop(request.id, None)
                    self.finished_records[request.id] = rec
                    logger.info("COMPLETE req=%s node=%s success=%s predicted=%.3fs actual=%.3fs",
                                request.id, node, success, rec["finish"] - rec["dispatch_s"], actual_s)
            while (choice := self.pick_adaptive(now)) is not None:
                request, c = choice
                node = c["node"]
                self.queue.remove(request)
                shared = bool(self.active[node])
                for rid, d in c["delays"].items():        # push neighbours' predicted timelines
                    rec = self.active[node][rid]
                    rec["finish"] += d
                    rec["shared"] = True
                self.active[node][request.id] = {
                    "request": request, "dispatch_s": now, "prompt_end": c["prompt_end"],
                    "finish": c["completion_s"], "prompt_s": c["prompt_s"], "tpot_s": c["tpot_s"],
                    "expected_output_tokens": c["out"], "predicted_finish": c["completion_s"],
                    "base_prediction": None, "first_token_s": None, "shared": shared,
                }
                if self.reuse_prefix:
                    slot = c["slot_id"]
                    state = self.slots_inventory[node, slot]
                    self.active[node][request.id].update(
                        slot_id=slot, slot_generation=state.reserve(request.id),
                        cached_positions=c["cached_positions"],
                        uncached_positions=c["uncached_positions"],
                        hit_ratio=c["hit_ratio"],
                        cache_prompt=node in request.prefix_by_node,
                    )
                self.running[node][request.id] = c["completion_s"]
                out.append((request, node))
                logger.info("DISPATCH req=%s run=%s node=%s wait=%.3fs prompt_start=%+.3fs "
                            "ttft=%.3fs finish=%+.3fs violations=%d reverse_delay=%.3fs queue=%d",
                            request.id, request.run, node, c["queue_wait_s"], c["prompt_start"] - now,
                            c["ttft_s"], c["completion_s"] - now, c["violations"],
                            c["added_delay_s"], len(self.queue))
        return out

    def refresh_slots(self, finished):
        """Refresh resident slots once per event, under the same lock as reservations."""
        names = {node for (node, _), state in self.slots_inventory.items() if state.retained}
        if finished is not None:
            request, node, _, success = finished
            if success and node in request.prefix_by_node:
                names.add(node)
        snapshots = {node: self.slot_probe(node) for node in names}
        for (node, slot), state in self.slots_inventory.items():
            if state.retained and not state.matches_server(snapshots[node].get(slot, {})):
                state.retained = None
                state.server_task_id = None
        return snapshots

    def finish_slot(self, request, node, rec, success, telemetry, snapshot):
        slot = rec["slot_id"]
        state = self.slots_inventory[node, slot]
        if state.owner != request.id or state.generation != rec["slot_generation"]:
            return
        credited = None
        if success and telemetry.get("actual_slot_id") == slot:
            credited = observed_cached(telemetry)
        else:
            self.slots_inventory.invalidate(node)
        retained = confirmed_prefix(request.prefix_by_node.get(node), slot, telemetry) if success else None
        rec["observed_cached_positions"] = credited
        task_id = None
        if retained is not None and self.slot_probe is not None:
            task_id = resident_task((snapshot or {}).get(slot, {}), retained.prefix_positions)
            if task_id is None:
                retained = None
        state.finish(request.id, rec["slot_generation"], retained, task_id)

    def mark_first_token(self, request, node, t):
        """Record the first output token: request's prompt work ended at t."""
        with self.lock:
            rec = self.active[node].get(request.id)
            if rec is not None and rec.get("first_token_s") is None:
                rec["finish"] += t - rec["prompt_end"]
                rec["prompt_end"] = t
                rec["first_token_s"] = t

    def apply_online_feedback(self, request, node, observation, overlaps, base_prediction,
                              expected_output_tokens, actual_output_tokens=None):
        """Output-length EWMA always; prompt and decode corrections from requests that ran alone."""
        fb = {"base_updated": False, "interference_updated": False, "output_updated": False}
        with self.lock:
            if actual_output_tokens and actual_output_tokens > 0:
                self.update_output_tokens(request, float(actual_output_tokens))
                fb["output_updated"] = True
            rec = self.finished_records.pop(request.id, None)
            if (not self.params["learn"] or rec is None or rec.get("shared") or overlaps
                    or not observation):
                return fb
            t = self.table[node][request.run]
            prompt_s = observation["prompt_ms"] / 1000
            per_token = observation["decode_ms"] / 1000 / observation["output_tokens"]
            cold = not rec.get("cache_prompt") or (
                rec["cached_positions"] == 0 and rec.get("observed_cached_positions") == 0
            )
            if cold and t["prompt_s"] > 0 and math.isfinite(prompt_s):
                self.c_prompt[node] = 0.9 * self.c_prompt[node] + 0.1 * prompt_s / t["prompt_s"]
            if t["tpot_s"] > 0 and math.isfinite(per_token):
                self.c_decode[node] = 0.9 * self.c_decode[node] + 0.1 * per_token / t["tpot_s"]
            fb["base_updated"] = True
        return fb

    @property
    def finished_records(self):
        if not hasattr(self, "_finished_records"):
            self._finished_records = {}
        return self._finished_records
