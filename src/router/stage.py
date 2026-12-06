"""Stage-aware routing: policies stage, stage-tpot, stage-prefix and stage-both.

Keeps a predicted timeline (prompt end, finish) of every request running on each node and places each
queued request on the (node, start time) with the fewest predicted SLO violations (its own and its
neighbours'), counting the delay of decode that its prompt work causes. 

Prefix reuse (`stage-prefix`, `stage-both`): docs/reuse-manifest.md.
"""
from __future__ import annotations

import csv
import logging
import math
from pathlib import Path
from statistics import median

from benchmark import RESULTS_DIR, RUNS

from .prefix import SlotInventory
from .router import INF, Router

logger = logging.getLogger(__name__)

INTERFERENCE_DIR = Path("results/interference")
EPS = 1e-3
N_CTX = 4096        # context positions per slot when the server does not report n_ctx
WARM_MATCH = 0.95   # warm prompt time only when cached covers this share of the reuse profile's saved positions
OBSERVED = ("usage_prompt_tokens", "processed_prompt_tokens", "cached_prompt_tokens", "output_tokens")
STAGE_DEFAULTS = dict(
    reverse_weight=1.0,    # weight of the delay r adds to its neighbours in the score
    hold=True,             # may keep r in the queue for a better (node, later start)
    hold_margin_s=1.0,     # hold only if waiting beats starting now by more than this (s of score)
    max_hold_s=INF,        # never hold a request that has already waited this long
    learn=True,            # correct prompt and decode time per node from requests that ran alone
    protect_tpot=False,    # add the time r pushes neighbours over their TPOT budget to the score
    tpot_weight=1.0,       # s of score per s over budget
    tpot_max_queue=1,      # ... only while at most this many requests wait in the router queue (r itself)
    reuse_prefix=False,    # pin requests to slots; follow-up turns may reuse the slot holding their prefix
    keep_s=600.0,          # a slot retaining a dialogue prompt with turns to come is kept this long (s)
    evict_weight=1.0,      # weight of the warm saving a kept slot's next turn loses when another request takes it
)
STAGE_POLICIES = {
    "stage": dict(protect_tpot=False, reuse_prefix=False),
    "stage-tpot": dict(protect_tpot=True, reuse_prefix=False),
    "stage-prefix": dict(protect_tpot=False, reuse_prefix=True),
    "stage-both": dict(protect_tpot=True, reuse_prefix=True),
}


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
    """Stage-aware router (policies in STAGE_POLICIES); see the module docstring."""

    def __init__(self, nodes, stage_table, decode_slowdown, seed=0, params=None, policy="stage", reuse=None):
        costs = {n: {run: t["prompt_s"] + t["out"] * t["tpot_s"] for run, t in stage_table[n].items()}
                 for n in nodes}
        super().__init__(policy, nodes, costs, {n: 1.0 for n in nodes}, seed)
        self.table = stage_table
        self.s2 = dict(decode_slowdown)
        self.params = {**STAGE_DEFAULTS, **(params or {})}
        self.c_prompt = {n: 1.0 for n in self.names}   # learned actual / table prompt time
        self.c_decode = {n: 1.0 for n in self.names}   # learned actual / table time per token
        # reuse: profile_reuse.load_reuse_profile, {(node, run, turn): cold/warm prompt_s, total, saved, ...}
        self.reuse = reuse or {}
        self.inventory = SlotInventory(self.slots) if self.params["reuse_prefix"] else None
        self.n_ctx = {n: int(nodes[n].get("n_ctx") or N_CTX) for n in nodes}
        self.output_estimates = {}
        self.prompt_tokens_by_run = {}
        first = self.names[0]
        for run in stage_table[first]:   # RUNS plus any reuse runs (loaders/multiturn.py)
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

    def turn_profile(self, request, node):
        """Reuse-profile row of a dialogue turn on node ({} otherwise) and the turn's own prompt positions, else the median."""
        p = self.reuse.get((node, request.run, request.turn_id), {})
        return p, p.get("totals", {}).get(request.context_id) or p.get("total")

    def eviction_cost(self, node, slot, now):
        """Cold minus warm prompt time (reuse profile) of the next turn of the dialogue a kept slot retains; 0 if not kept."""
        s = self.inventory.kept(node, slot, now)
        if s is None:
            return 0.0
        p = self.reuse.get((node, s["run"], s["turn_id"] + 1), {})
        if p.get("cold_prompt_s") is None or p.get("warm_prompt_s") is None:
            return 0.0
        return max(0.0, p["cold_prompt_s"] - p["warm_prompt_s"]) * self.c_prompt[node]

    def predict_alone(self, request, node, cached=0):
        """(prompt_s, tpot_s, expected output tokens) of request alone on node, `cached` positions reused."""
        t = self.table[node][request.run]
        p, total = self.turn_profile(request, node)
        prompt_s = p.get("cold_prompt_s") or t["prompt_s"]
        if (cached > 0 and p.get("warm_prompt_s") is not None and p.get("saved_frac")
                and cached >= WARM_MATCH * p["saved_frac"] * total):
            prompt_s = p["warm_prompt_s"]
        return (prompt_s * self.c_prompt[node], t["tpot_s"] * self.c_decode[node],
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

    def evaluate(self, request, node, start, now, view=None, cached=0):
        """Predicted outcome of starting request on node at `start` (now or a predicted finish time)."""
        view = self.view(node, now) if view is None else view
        peers = [(rec, pe, fin) for rec, pe, fin in view if fin > start + EPS]
        prompt_s, tpot_s, out = self.predict_alone(request, node, cached)
        prompt_start = max([start] + [pe for _, pe, _ in peers])
        prompt_end = prompt_start + prompt_s
        finish = self.decode_end(node, prompt_end, out, tpot_s, [fin for _, _, fin in peers])

        # Reverse interference: freeze of decoding neighbours + shared decode.
        delays, pushed, tpot_violated, tpot_over = {}, 0, 0, 0.0
        s2 = self.s2[node]
        for i, (rec, pe, fin) in enumerate(peers):
            freeze = max(0.0, min(fin, prompt_end) - max(pe, prompt_start))
            new_fin = fin + freeze
            others = 1 + sum(f > prompt_end for j, (_, _, f) in enumerate(peers) if j != i)
            share = max(0.0, min(new_fin, finish) - max(pe, prompt_end))
            extra = share * (slowdown_k(s2, others + 1) / slowdown_k(s2, others) - 1.0)
            rid = rec["request"].id
            delays[rid] = freeze + extra
            if fin <= rec["request"].deadline < fin + freeze + extra:
                pushed += 1   # r makes this neighbour miss its deadline
                continue      # one violation per neighbour: skip its TPOT check
            # time r pushes it over its TPOT budget, TPOT = (finish - first token) / (out - 1);
            # none if it was already over
            target = self.request_slos.get(rid, {}).get("tpot_s")
            n_out = rec.get("expected_output_tokens") or 0
            if delays[rid] > 0 and target is not None and n_out > 1 and fin > pe:
                budget = target * (n_out - 1)
                if fin - pe <= budget < fin - pe + delays[rid]:
                    tpot_violated += 1
                    tpot_over += fin - pe + delays[rid] - budget

        slo = self.request_slos.get(request.id, {})
        ttft = prompt_end - request.arrival
        tpot = (finish - prompt_end) / (out - 1) if out > 1 else 0.0
        violations = (int(ttft > slo.get("ttft_s", INF)) + int(tpot > slo.get("tpot_s", INF))
                      + int(finish > request.deadline) + pushed)
        added = sum(delays.values())
        score = finish + self.params["reverse_weight"] * added
        if self.params["protect_tpot"] and len(self.queue) <= self.params["tpot_max_queue"]:
            score += self.params["tpot_weight"] * tpot_over
        return {
            "node": node, "start": start, "prompt_s": prompt_s, "tpot_s": tpot_s, "out": out,
            "prompt_start": prompt_start, "prompt_end": prompt_end, "completion_s": finish,
            "ttft_s": ttft, "tpot": tpot, "violations": violations, "tpot_violated": tpot_violated,
            "tpot_over_s": tpot_over, "added_delay_s": added,
            "delays": delays, "queue_wait_s": max(0.0, now - request.arrival), "predicted_cached": cached,
            "key": (violations, score, finish),
        }

    def start_times(self, node, now, view):
        """Now if node has a free slot, and each predicted finish after which a slot is free."""
        slots = self.slots[node]
        times = [now] if len(view) < slots else []
        fins = sorted(fin for _, _, fin in view)
        for i, f in enumerate(fins):
            if len(fins) - (i + 1) < slots:
                times.append(max(f, now + 2 * EPS))   # an overdue peer still holds its slot: later, not now
        return sorted(set(times))

    def options(self, request, now):
        """Every feasible (node, start) option for request, best first."""
        out = []
        for node in self.names:
            if not self.healthy[node] or request.run in self.mem_limit[node]:
                continue
            view = self.view(node, now)
            for t in self.start_times(node, now, view):
                if self.inventory is None or t > now + EPS:
                    out.append(self.evaluate(request, node, t, now, view))
                    continue
                # start now: a warm option per free slot retaining the parent's prompt, then one cold option
                _, total = self.turn_profile(request, node)
                n_out = self.estimate_output_tokens(request)
                warm = []
                for slot in self.inventory.free(node):
                    cached = self.inventory.cached(node, slot, request.parent_hash, total, n_out,
                                                   self.n_ctx[node])
                    if cached > 0:
                        warm.append(slot)
                        out.append({**self.evaluate(request, node, t, now, view, cached), "slot": slot})
                cold = [k for k in self.inventory.free(node) if k not in warm]
                if cold:   # slots retaining nothing first, then ones not kept, then the kept one expiring first
                    slot = min(cold, key=lambda k: (self.inventory.kept(node, k, now) is not None,
                                                    self.inventory.slots[(node, k)]["valid"],
                                                    self.inventory.slots[(node, k)]["keep_until"], k))
                    c = self.evaluate(request, node, t, now, view)
                    evict = self.eviction_cost(node, slot, now)
                    if evict:   # taking a kept slot costs its dialogue's next turn the warm saving
                        k = c["key"]
                        c = {**c, "evict_s": evict, "key": (k[0], k[1] + self.params["evict_weight"] * evict, k[2])}
                    out.append({**c, "slot": slot})
        return sorted(out, key=lambda c: (c["key"], c["start"]))   # stable sort: warm wins ties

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
                ttft_slo = self.request_slos.get(request.id, {}).get("ttft_s", INF)
                keeps_ttft = top["ttft_s"] <= ttft_slo or choice["ttft_s"] > ttft_slo   # never hold r past its TTFT
                if keeps_ttft and (gain[0] > 0 or gain[1] > self.params["hold_margin_s"]):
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

    def dispatch_adaptive(self, now, arrived=None, finished=None):
        """Handle an arrival or completion, then start queued requests; returns [(request, node)]."""
        out = []
        with self.lock:
            if arrived is not None:
                self.queue.append(arrived)
            if finished is not None:
                request, node, actual_s, success = finished
                rec = self.active[node].get(request.id)
                if rec is not None and rec.get("slot") is not None:
                    # update the slot before the pick loop below can hand it out
                    positions = rec.get("usage_prompt_tokens") if success else None
                    if positions and positions + (rec.get("output_tokens") or 0) >= self.n_ctx[node]:
                        positions = None   # the context may have shifted
                    keep = now + self.params["keep_s"] if request.more_turns else 0.0
                    self.inventory.complete(node, rec["slot"], request.id, rec["slot_gen"],
                                            request.prompt_hash, positions, request.run, request.turn_id, keep)
                    if not success:   # forget what every slot of the node retains
                        for (n, _), s in self.inventory.slots.items():
                            if n == node:
                                s.update(valid=False, prompt_hash=None, positions=0)
                if rec is not None:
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
                rec = {
                    "request": request, "dispatch_s": now, "prompt_end": c["prompt_end"],
                    "finish": c["completion_s"], "prompt_s": c["prompt_s"], "tpot_s": c["tpot_s"],
                    "expected_output_tokens": c["out"], "predicted_finish": c["completion_s"],
                    "base_prediction": None, "first_token_s": None, "shared": shared,
                    "slot": c.get("slot"), "slot_gen": None, "predicted_cached": c["predicted_cached"],
                }
                if rec["slot"] is not None:
                    rec["slot_gen"] = self.inventory.reserve(node, rec["slot"], request.id)
                self.active[node][request.id] = rec
                self.running[node][request.id] = c["completion_s"]
                out.append((request, node))
                logger.info("DISPATCH req=%s run=%s node=%s wait=%.3fs prompt_start=%+.3fs "
                            "ttft=%.3fs finish=%+.3fs violations=%d tpot_violated=%d tpot_over=%.3fs reverse_delay=%.3fs "
                            "slot=%s predicted_cached=%d evict=%.3fs queue=%d",
                            request.id, request.run, node, c["queue_wait_s"], c["prompt_start"] - now,
                            c["ttft_s"], c["completion_s"] - now, c["violations"], c["tpot_violated"], c["tpot_over_s"],
                            c["added_delay_s"], c.get("slot"), c["predicted_cached"], c.get("evict_s", 0.0),
                            len(self.queue))
        return out

    def mark_first_token(self, request, node, t):
        """Record the first output token: request's prompt work ended at t."""
        with self.lock:
            rec = self.active[node].get(request.id)
            if rec is not None and rec.get("first_token_s") is None:
                rec["finish"] += t - rec["prompt_end"]
                rec["prompt_end"] = t
                rec["first_token_s"] = t

    def note_result(self, request, node, result):
        """Store the server's observed prompt counters of a finished request on its record."""
        with self.lock:
            rec = self.active[node].get(request.id)
            if rec is not None:
                rec.update({key: result.get(key) for key in OBSERVED})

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
            cold_s = self.turn_profile(request, node)[0].get("cold_prompt_s") or t["prompt_s"]
            prompt_s = observation["prompt_ms"] / 1000
            per_token = observation["decode_ms"] / 1000 / observation["output_tokens"]
            # a warm sample's prompt time is not the cold prompt time predict_alone starts from
            warm = rec.get("predicted_cached") or (rec.get("cached_prompt_tokens") or 0) > 0
            if cold_s > 0 and math.isfinite(prompt_s) and not warm:
                self.c_prompt[node] = 0.9 * self.c_prompt[node] + 0.1 * prompt_s / cold_s
            if t["tpot_s"] > 0 and math.isfinite(per_token):
                self.c_decode[node] = 0.9 * self.c_decode[node] + 0.1 * per_token / t["tpot_s"]
            fb["base_updated"] = True
        return fb

    @property
    def finished_records(self):
        if not hasattr(self, "_finished_records"):
            self._finished_records = {}
        return self._finished_records
