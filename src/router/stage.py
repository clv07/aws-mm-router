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

Without the interference model (params interference=False, the ablation switch) every request is
predicted as if alone on its slot: no waiting behind neighbours' prompt work, no freeze, s(k) = 1.

EP+D split (policy `stage-split`, params split=True): a request may also run its prompt work
(encode + prefill) on one node (src) and its decode on another (dst), with the slot's KV cache
saved, copied node to node and restored in between (src/split.py, results/split/aws-p3). For each
(src, dst, start) the router predicts
  src prompt   = as above, on src; freezes src's decoding neighbours only
  kv_ready     = src prompt end + move time (save + copy + restore: fixed + bytes / bandwidth)
  dst decode   = from the first time dst has a free slot after kv_ready; a restored request does no
                 prompt work, but its decode is frozen like any other by dst's prompt work
  ttft         = first token on dst - arrival (so the copy counts in the SLO)
and scores it with the same key as a single-node option. src's slot is held until kv_ready. dst is
not bound at dispatch: the router plans on dst (a pending record that occupies a slot from the
predicted kv_ready), and when the KV is ready the request goes back into the router queue as a
decode job, which is placed on the planned dst, back on src (the slot file is still there) or on
another node (one more copy), by the same scoring and hold rules. With split on, every request is
pinned to a slot id (id_slot), so a restore never lands in a slot llama-server gave to another
request.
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
    "stage-split": (False, False),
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
    interference=True,     # predict FIFO prompt work, decode freeze and s(k); False = each request alone
    split=False,           # EP+D: may run prompt work on one node and decode on another
    split_pairs=None,      # allowed (src, dst) pairs; None = every ordered pair of nodes
    move_fixed_s=0.53,     # save + copy + restore of a slot file, fixed part (results/split/aws-p3)
    move_bytes_per_s=247e6,  # ... and its bandwidth
    kv_bytes_per_token=36.9e3,  # slot file size per prompt token (Qwen2.5-Omni-3B Q8_0)
    restore_s=0.05,        # restore of a slot file already on the node (save/restore are ~0.01 s)
    tpot_weight=1.0,       # stage-tpot: s of score per s a neighbour is pushed over its TPOT budget
    tpot_max_queue=1,      # ... only while at most this many requests wait in the router queue (r itself)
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


### command line ###

def split_pairs(text):
    """--split-pairs "c7a.2xlarge>m8g.xlarge,c7i.2xlarge>m8g.xlarge" -> [(src, dst), ...]; None = all."""
    return [tuple(p.split(">")) for p in text.split(",") if p] or None if text else None


def stage_params(args, policy):
    """StageRouter params from the command line (main.py run and stagesim.py run)."""
    return dict(hold=not args.no_hold, hold_margin_s=args.hold_margin,
                reverse_weight=args.reverse_weight, learn=not args.no_learn,
                interference=not args.no_interference,
                split=policy == "stage-split", split_pairs=split_pairs(args.split_pairs),
                move_fixed_s=args.move_fixed, move_bytes_per_s=args.move_mb_s * 1e6)


def add_stage_args(p):
    """Command-line options of the stage and stage-split policies (main.py run, stagesim.py run)."""
    p.add_argument("--no-hold", action="store_true", help="stage: never hold a request for a busy node")
    p.add_argument("--hold-margin", type=float, default=1.0,
                   help="stage: hold only if waiting beats starting now by more than this (s)")
    p.add_argument("--reverse-weight", type=float, default=1.0,
                   help="stage: weight of the delay a request adds to the ones already running")
    p.add_argument("--no-learn", action="store_true",
                   help="stage: no online correction of prompt/decode time per node")
    p.add_argument("--no-interference", action="store_true",
                   help="stage: predict each request as if alone (no prompt queue, freeze or s(k))")
    p.add_argument("--split-pairs", default="",
                   help='stage-split: allowed src>dst pairs, e.g. "c7a.2xlarge>m8g.xlarge" (default all)')
    p.add_argument("--move-fixed", type=float, default=0.53,
                   help="stage-split: fixed seconds to save + copy + restore a slot file")
    p.add_argument("--move-mb-s", type=float, default=247.0,
                   help="stage-split: slot file copy bandwidth, MB/s")


### the router ###

class StageRouter(Router):
    """Stage-aware router (policies `stage` and `stage-split`); see the module docstring."""

    def __init__(self, nodes, stage_table, decode_slowdown, seed=0, params=None, policy="stage"):
        costs = {n: {run: t["prompt_s"] + t["out"] * t["tpot_s"] for run, t in stage_table[n].items()}
                 for n in nodes}
        super().__init__(policy, nodes, costs, {n: 1.0 for n in nodes}, seed)
        self.protect_tpot, self.reuse_prefix = STAGE_POLICIES[policy]
        self.slots_inventory = ResidentSlots(self.slots) if self.reuse_prefix else None
        self.slot_probe = None
        self.table = stage_table
        self.params = {**STAGE_DEFAULTS, **(params or {})}
        self.s2 = (dict(decode_slowdown) if self.params["interference"]
                   else {n: 1.0 for n in nodes})
        self.c_prompt = {n: 1.0 for n in self.names}   # learned actual / table prompt time
        self.c_decode = {n: 1.0 for n in self.names}   # learned actual / table time per token
        self.output_estimates = {}
        self.prompt_tokens_by_run = {}
        first = self.names[0]
        for run in stage_table[first]:
            self.output_estimates[run] = median(stage_table[n][run]["out"] for n in self.names)
            self.prompt_tokens_by_run[run] = stage_table[first][run]["prompt_tokens"]
        pairs = self.params["split_pairs"]
        self.split_pairs = ({(a, b) for a in self.names for b in self.names if a != b}
                            if pairs is None else {tuple(p) for p in pairs})
        self.splits = {}           # request id -> {src, dst, dispatch_s, kv_ready_s, bound}
        self.decode_jobs = set()   # split requests in the queue whose KV is ready
        self.no_split = set()      # requests whose split failed: rerun on one node
        self.slot_ids = {n: {} for n in self.names}   # request id -> llama-server slot id

    @property
    def pins_slots(self):
        """Whether every request is sent with an explicit id_slot (needed by the split)."""
        return bool(self.params["split"])

    def move_s(self, request):
        """Predicted save + copy + restore of request's KV cache between two nodes."""
        p = self.params
        return p["move_fixed_s"] + request.prompt_tokens * p["kv_bytes_per_token"] / p["move_bytes_per_s"]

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

    def neighbour_delays(self, node, peers, prompt_start, prompt_end, finish):
        """Delay a request with prompt work [prompt_start, prompt_end] and decode until finish adds to
        each peer (freeze + shared decode), how many peers it pushes past their deadline, how many it
        newly pushes over their TPOT budget, and by how many seconds."""
        delays, pushed, tpot_violated, tpot_over = {}, 0, 0, 0.0
        s2 = self.s2[node]
        for i, (rec, pe, fin) in enumerate(peers):
            freeze = (max(0.0, min(fin, prompt_end) - max(pe, prompt_start))
                      if self.params["interference"] else 0.0)
            new_fin = fin + freeze
            others = 1 + sum(f > prompt_end for j, (_, _, f) in enumerate(peers) if j != i)
            share = max(0.0, min(new_fin, finish) - max(pe, prompt_end))
            extra = share * (slowdown_k(s2, others + 1) / slowdown_k(s2, others) - 1.0)
            peer = rec["request"]
            delay = freeze + extra
            delays[peer.id] = delay
            if fin <= peer.deadline < fin + delay:
                pushed += 1   # r makes this neighbour miss its deadline
                continue      # one violation per neighbour: skip its TPOT check
            # time r pushes it over its TPOT budget, TPOT = (finish - first token) / (out - 1);
            # none if it was already over
            target = self.request_slos.get(peer.id, {}).get("tpot_s")
            n_out = rec.get("expected_output_tokens") or 0
            if delay > 0 and target is not None and n_out > 1 and math.isfinite(n_out) and fin > pe:
                budget = target * (n_out - 1)
                if fin - pe <= budget < fin - pe + delay:
                    tpot_violated += 1
                    tpot_over += fin - pe + delay - budget
        return delays, pushed, tpot_violated, tpot_over

    def score(self, finish, added, tpot_over):
        """Time part of an option's key; stage-tpot adds TPOT overshoot while the queue is short."""
        s = finish + self.params["reverse_weight"] * added
        if self.protect_tpot and len(self.queue) <= self.params["tpot_max_queue"]:
            s += self.params["tpot_weight"] * tpot_over
        return s

    def prompt_start(self, start, peers):
        """Prompt work is first come first served; a restored request has none to wait for."""
        if not self.params["interference"]:
            return start
        return max([start] + [pe for rec, pe, _ in peers if not rec.get("decode_only")])

    def evaluate(self, request, node, start, now, view=None, prompt_s=None, *, slot=None):
        """Predicted outcome of starting request on node at `start` (now or a predicted finish time).

        prompt_s overrides the predicted prompt time (0 for a restored split request)."""
        view = self.view(node, now) if view is None else view
        peers = [(rec, pe, fin) for rec, pe, fin in view if fin > start + EPS]
        alone_prompt_s, tpot_s, out = self.predict_alone(request, node)
        prompt_s = alone_prompt_s if prompt_s is None else prompt_s
        evidence = request.prefix_by_node.get(node) if self.reuse_prefix else None
        cached = 0
        if slot is not None and start <= now:
            warm_prompt = request.warm_prompt_by_node.get(node)
            if warm_prompt is not None and math.isfinite(warm_prompt) and warm_prompt > 0:
                cached = self.slots_inventory[node, slot].cached(evidence)
                if cached:
                    prompt_s = warm_prompt
        prompt_start = self.prompt_start(start, peers)
        prompt_end = prompt_start + prompt_s
        finish = self.decode_end(node, prompt_end, out, tpot_s, [fin for _, _, fin in peers])

        # Reverse interference: freeze of decoding neighbours + shared decode.
        delays, pushed, tpot_violated, tpot_over = self.neighbour_delays(
            node, peers, prompt_start, prompt_end, finish)

        slo = self.request_slos.get(request.id, {})
        ttft = prompt_end - request.arrival
        tpot = (finish - prompt_end) / (out - 1) if out > 1 else 0.0
        violations = (int(ttft > slo.get("ttft_s", INF)) + int(tpot > slo.get("tpot_s", INF))
                      + int(finish > request.deadline) + pushed)
        added = sum(delays.values())
        return {
            "kind": "single", "node": node, "start": start, "prompt_s": prompt_s, "tpot_s": tpot_s,
            "out": out, "prompt_start": prompt_start, "prompt_end": prompt_end, "completion_s": finish,
            "ttft_s": ttft, "tpot": tpot, "violations": violations, "tpot_violated": tpot_violated,
            "tpot_over_s": tpot_over, "added_delay_s": added,
            "delays": delays, "queue_wait_s": max(0.0, now - request.arrival),
            "slot_id": slot, "cached_positions": cached,
            "uncached_positions": evidence.full_positions - cached if evidence else None,
            "hit_ratio": cached / evidence.full_positions if evidence else None,
            "key": (violations, self.score(finish, added, tpot_over), finish),
        }

    def free_at(self, node, t, view):
        """Earliest time >= t at which node has a free slot (pending split decodes hold one from
        their predicted kv_ready)."""
        def busy(x):
            return sum(rec.get("occupy_from", -INF) <= x + EPS and fin > x + EPS
                       for rec, _, fin in view)
        for x in [t] + sorted(fin for _, _, fin in view if fin > t):
            if busy(x) < self.slots[node]:
                return x
        return max([t] + [fin for _, _, fin in view])

    def evaluate_split(self, request, src, dst, start, now, view_src=None, view_dst=None):
        """Predicted outcome of prompt work on src from `start`, then decode on dst."""
        view_src = self.view(src, now) if view_src is None else view_src
        view_dst = self.view(dst, now) if view_dst is None else view_dst
        peers = [(rec, pe, fin) for rec, pe, fin in view_src if fin > start + EPS]
        prompt_s = self.predict_alone(request, src)[0]
        prompt_start = self.prompt_start(start, peers)
        prompt_end = prompt_start + prompt_s
        move_s = self.move_s(request)
        kv_ready = prompt_end + move_s
        # src: freezes its decoding neighbours during the prompt; no decode of its own there.
        src_delays, src_pushed, src_violated, src_over = self.neighbour_delays(
            src, peers, prompt_start, prompt_end, prompt_end)
        dst_start = self.free_at(dst, kv_ready, view_dst)
        c = self.evaluate(request, dst, dst_start, now, view_dst, prompt_s=0.0)
        violations = c["violations"] + src_pushed
        added = c["added_delay_s"] + sum(src_delays.values())
        tpot_over = c["tpot_over_s"] + src_over
        c.update({
            "kind": "split", "node": src, "dst": dst, "start": start, "dst_start": dst_start,
            "src_prompt_s": prompt_s, "src_prompt_start": prompt_start, "src_prompt_end": prompt_end,
            "move_s": move_s, "kv_ready_s": kv_ready, "src_delays": src_delays,
            "violations": violations, "added_delay_s": added,
            "tpot_violated": c["tpot_violated"] + src_violated, "tpot_over_s": tpot_over,
            "key": (violations, self.score(c["completion_s"], added, tpot_over), c["completion_s"]),
        })
        return c

    def start_times(self, node, now, view):
        """Now if node has a free slot, and each predicted finish after which a slot is free."""
        slots = self.slots[node]
        held_now = sum(rec.get("occupy_from", -INF) <= now + EPS for rec, _, _ in view)
        times = [now] if held_now < slots else []
        fins = sorted(fin for _, _, fin in view)
        for i, f in enumerate(fins):
            if len(fins) - (i + 1) < slots:
                times.append(max(f, now + 2 * EPS))   # an overdue peer still holds its slot: later, not now
        return sorted(set(times))

    def feasible(self, request, node):
        return self.healthy[node] and request.run not in self.mem_limit[node]

    def options(self, request, now):
        """Every feasible (node, start) option for request, and (src, dst, start) split options when
        split is on, best first."""
        if request.id in self.decode_jobs:
            return self.decode_options(request, now)
        views = {n: self.view(n, now) for n in self.names if self.feasible(request, n)}
        out = []
        for node, view in views.items():
            for t in self.start_times(node, now, view):
                if self.reuse_prefix and t == now:
                    out.extend(self.evaluate(request, node, t, now, view, slot=slot)
                               for slot in range(self.slots[node])
                               if self.slots_inventory[node, slot].owner is None)
                else:
                    out.append(self.evaluate(request, node, t, now, view))
        if (self.params["split"] and request.modality != "chat"
                and request.id not in self.no_split):
            for src, dst in self.split_pairs:
                if src in views and dst in views:
                    for t in self.start_times(src, now, views[src]):
                        out.append(self.evaluate_split(request, src, dst, t, now,
                                                       views[src], views[dst]))
        return sorted(out, key=lambda c: (c["key"], c["start"]))

    def decode_options(self, request, now):
        """Where a split request whose KV is ready can decode: its planned dst or src (restore only)
        or any other node (one more copy from src)."""
        job = self.splits[request.id]
        out = []
        for node in self.names:
            if not self.feasible(request, node):
                continue
            bind_s = (self.params["restore_s"] if node in (job["dst"], job["src"])
                      else self.move_s(request))
            view = self.view(node, now)
            for t in self.start_times(node, now, view):
                c = self.evaluate(request, node, t + bind_s, now, view, prompt_s=0.0)
                c.update(kind="decode", start=t, bind_s=bind_s)
                out.append(c)
        return sorted(out, key=lambda c: (c["key"], c["start"]))

    def pick_adaptive(self, now):
        """The least-slack queued request that should start now, with its option; None if none."""
        best = None
        for request in self.queue:
            opts = self.options(request, now)
            if not opts:
                continue
            # An overdue request's finish is clamped to now + EPS. Split and prefix policies
            # need a free slot at dispatch, so predicted releases only inform holding decisions.
            limit = now if self.pins_slots or self.reuse_prefix else now + EPS
            now_opts = [c for c in opts if c["start"] <= limit]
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

    # --- slots ---

    def take_slot(self, node, rid):
        """Lowest llama-server slot id on node not held by a running request."""
        held = set(self.slot_ids[node].values())
        slot = next((k for k in range(self.slots[node]) if k not in held), None)
        if slot is None:
            raise RuntimeError(f"no free slot id on {node} for request {rid}")
        self.slot_ids[node][rid] = slot
        return slot

    def slot_of(self, node, rid):
        """The slot id request rid holds on node (None when slots are not pinned)."""
        return self.slot_ids[node].get(rid)

    def role(self, node, rid):
        """What request rid does on node: single, split_src (prompt work + save), split_dst
        (restore + decode)."""
        with self.lock:
            rec = self.active[node].get(rid)
            return rec.get("role", "single") if rec else None

    # --- events ---

    def dispatch(self, now, arrived=None, finished=None):
        return self.dispatch_adaptive(now, arrived, finished)

    def dispatch_adaptive(self, now, arrived=None, finished=None, telemetry=None):
        """Handle an arrival or completion, then start queued requests; returns [(request, node)]."""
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
                    self.slot_ids[node].pop(request.id, None)
                    self.splits.pop(request.id, None)
                    self.finished_records[request.id] = rec
                    logger.info("COMPLETE req=%s node=%s success=%s predicted=%.3fs actual=%.3fs",
                                request.id, node, success, rec["finish"] - rec["dispatch_s"], actual_s)
            return self._start_queued(now)

    def kv_ready(self, request, now, ok=True):
        """A split request's prompt work is done and its KV is saved (and copied to the planned dst).
        Frees its src slot and queues it as a decode job; if ok is False (save or copy failed), it is
        queued again to run on one node. Returns the requests that start now, as dispatch does."""
        with self.lock:
            job = self.splits[request.id]
            src = job["src"]
            self.active[src].pop(request.id, None)
            self.running[src].pop(request.id, None)
            self.slot_ids[src].pop(request.id, None)
            self.active[job["dst"]].pop(request.id, None)      # the pending dst plan
            if ok:
                job["kv_ready_s"] = now
                self.decode_jobs.add(request.id)
                logger.info("KV_READY req=%s src=%s planned_dst=%s move_wait=%.3fs",
                            request.id, src, job["dst"], now - job["dispatch_s"])
            else:
                self.splits.pop(request.id)
                self.no_split.add(request.id)
                logger.warning("SPLIT_FAILED req=%s src=%s dst=%s: rerun on one node",
                               request.id, src, job["dst"])
            self.queue.append(request)
            return self._start_queued(now)

    def _record(self, request, now, c, **extra):
        return {"request": request, "dispatch_s": now, "prompt_end": c["prompt_end"],
                "finish": c["completion_s"], "prompt_s": c["prompt_s"], "tpot_s": c["tpot_s"],
                "expected_output_tokens": c["out"], "predicted_finish": c["completion_s"],
                "base_prediction": None, "first_token_s": None, **extra}

    def _push(self, node, delays):
        """Push neighbours' predicted timelines by the delay a new request adds to them."""
        for rid, d in delays.items():
            rec = self.active[node][rid]
            rec["finish"] += d
            rec["shared"] = True

    def _start_queued(self, now):
        """Start queued requests while one should start now (caller holds the lock)."""
        out = []
        while (choice := self.pick_adaptive(now)) is not None:
            request, c = choice
            node = c["node"]
            self.queue.remove(request)
            shared = bool(self.active[node])
            if c["kind"] == "split":
                dst = c["dst"]
                self._push(node, c["src_delays"])
                self._push(dst, c["delays"])
                # src: prompt work, then save + copy; the slot is held until kv_ready.
                self.active[node][request.id] = self._record(
                    request, now, c, role="split_src", dst=dst, shared=shared,
                    prompt_end=c["src_prompt_end"], finish=c["kv_ready_s"], prompt_s=c["src_prompt_s"])
                # dst: planned decode, holding a slot from the predicted kv_ready.
                self.active[dst][request.id] = self._record(
                    request, now, c, role="pending", src=node, decode_only=True,
                    occupy_from=c["kv_ready_s"], shared=True)
                self.splits[request.id] = {"src": node, "dst": dst, "dispatch_s": now,
                                           "kv_ready_s": None, "bound": None}
                self.running[node][request.id] = c["kv_ready_s"]
                if self.pins_slots:
                    self.take_slot(node, request.id)
            else:
                self._push(node, c["delays"])
                extra = {"shared": shared}
                if c["kind"] == "decode":
                    job = self.splits[request.id]
                    job["bound"] = node
                    self.decode_jobs.discard(request.id)
                    extra.update(role="split_dst", src=job["src"], planned_dst=job["dst"],
                                 decode_only=True, bind_s=c["bind_s"], shared=True)
                if self.reuse_prefix:
                    slot = c["slot_id"]
                    state = self.slots_inventory[node, slot]
                    extra.update(
                        slot_id=slot, slot_generation=state.reserve(request.id),
                        cached_positions=c["cached_positions"],
                        uncached_positions=c["uncached_positions"],
                        hit_ratio=c["hit_ratio"],
                        cache_prompt=node in request.prefix_by_node,
                    )
                self.active[node][request.id] = self._record(request, now, c, **extra)
                self.running[node][request.id] = c["completion_s"]
                if self.pins_slots:
                    self.take_slot(node, request.id)
            out.append((request, node))
            logger.info("DISPATCH req=%s run=%s kind=%s node=%s%s wait=%.3fs prompt_start=%+.3fs "
                        "ttft=%.3fs finish=%+.3fs violations=%d tpot_violated=%d tpot_over=%.3fs "
                        "reverse_delay=%.3fs queue=%d",
                        request.id, request.run, c["kind"], node,
                        f">{c['dst']}" if c["kind"] == "split" else "", c["queue_wait_s"],
                        c["prompt_start"] - now, c["ttft_s"], c["completion_s"] - now,
                        c["violations"], c["tpot_violated"], c["tpot_over_s"],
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
        """Output-length EWMA always; prompt and decode corrections from requests that ran alone
        on one node."""
        fb = {"base_updated": False, "interference_updated": False, "output_updated": False}
        with self.lock:
            if actual_output_tokens and actual_output_tokens > 0:
                self.update_output_tokens(request, float(actual_output_tokens))
                fb["output_updated"] = True
            rec = self.finished_records.pop(request.id, None)
            if (not self.params["learn"] or rec is None or rec.get("shared") or rec.get("role")
                    or overlaps or not observation):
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
