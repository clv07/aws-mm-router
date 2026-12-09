#!/usr/bin/env python3
"""Stage-level simulator: compare routing policies offline on a node model with encode/prefill/decode.

Each node runs up to `slots` requests. Prompt work (encode + prefill) runs one request at a time,
first come first served, and freezes every other request's decode while it runs; requests decoding
together each slow by the node's decode slowdown (router/stage.py). Alone times are drawn from the
node's Phase 1 concurrency-1 requests, so every policy sees the same service times.

  python src/stagesim.py validate --nodes results/routing/nodes.json      # model vs experiment 4
  python src/stagesim.py run --trace traces/phase2/poisson-load0.6-s1.csv \\
      --nodes results/routing/nodes.json --policies rr,least,ect,adaptive,stage

Policies: rr, least, ect, random (commit on arrival, queue at the node), adaptive (Lilian's
stage-/interference-aware queue router), stage, stage-tpot and stage-split (router/stage.py;
stage-split: stage with EP+D split, prompt work on one node, decode on another). The adaptive
and stage routers get the same events as live: dispatch, HTTP start, first token, completion
with stage timings, and for a split the moment its KV cache is ready on the other node.

A split request's prompt work runs on src like any other; its KV is ready the router's predicted
move time later (save + copy + restore, results/split/aws-p3); it then waits for its restore on the
node the router binds it to, holding a slot there but doing no prompt work, and decodes with that
node's alone time per token, frozen by the node's prompt work like any other decode.
"""
from __future__ import annotations

import argparse
import csv
import logging
import random
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from benchmark import RUNS, append_rows
from router.calibrate import calibrate_node
from router.interference import InterferencePredictor
from router.models import Request
from router.router import INF, POLICIES, Router, load_nodes, node_model
from router.stage import (INTERFERENCE_DIR, STAGE_POLICIES, StageRouter, add_stage_args,
                          load_decode_slowdown, load_stage_table, slowdown_k, solo_rows,
                          stage_params)

OUT_DIR = Path("results/stagesim")
SLOTS = {"c7i.xlarge": 1}
QUEUE_ROUTERS = tuple(["adaptive", *STAGE_POLICIES])


### node physics ###

class Job:
    __slots__ = ("rid", "prompt_left", "tokens_left", "tpot", "out", "prompt_s", "enc_s",
                 "admit", "first", "finish", "role", "wait_left")

    def __init__(self, rid, sample, admit, role="single", wait_s=0.0):
        self.rid = rid
        self.prompt_s, self.enc_s, self.tpot, self.out = sample
        self.prompt_left, self.tokens_left = self.prompt_s, float(self.out)
        self.admit, self.first, self.finish = admit, None, None
        self.role, self.wait_left = role, wait_s
        if role == "split_src":          # prompt work only; the decode runs where the KV goes
            self.tokens_left = 0.0
        elif role == "split_dst":        # restore (wait_s), then decode; no prompt work
            self.prompt_s = self.prompt_left = 1e-9


class Node:
    def __init__(self, name, slots, s2):
        self.name, self.slots, self.s2 = name, slots, s2
        self.jobs = []            # admission order
        self.waiting = deque()    # commit-on-arrival policies queue here

    def head(self):
        return next((j for j in self.jobs if j.prompt_left > 0 and j.wait_left <= 0), None)

    def decoders(self):
        return [j for j in self.jobs if j.prompt_left <= 0 and j.wait_left <= 0]

    def next_event(self, now):
        waits = [j.wait_left for j in self.jobs if j.wait_left > 0]
        t_wait = now + min(waits) if waits else INF
        h = self.head()
        if h is not None:
            return min(t_wait, now + h.prompt_left)
        dec = self.decoders()
        if not dec:
            return t_wait
        step = slowdown_k(self.s2, len(dec))
        return min(t_wait, now + min(j.tokens_left * j.tpot * step for j in dec))

    def advance(self, dt):
        h, dec = self.head(), self.decoders()
        for j in self.jobs:               # restores run beside prompt work and decode
            if j.wait_left > 0:
                j.wait_left = j.wait_left - dt if j.wait_left - dt > 1e-9 else 0.0
        if h is not None:
            h.prompt_left -= dt
            return
        step = slowdown_k(self.s2, len(dec))
        for j in dec:
            j.tokens_left -= dt / (j.tpot * step)


def simulate(policy, nodes, reqs, samples, table, s2, args, slos):
    """Replay reqs with one policy; returns {rid: row}."""
    sim = {n: Node(n, cfg["slots"], s2[n]) for n, cfg in nodes.items()}
    by_id = {r.id: r for r in reqs}
    arrivals = deque(sorted(reqs, key=lambda r: r.arrival))
    log, now = {}, 0.0
    router = make_router(policy, nodes, table, s2, args)

    kv_events = []                # (time, request id): a split's KV is ready on its planned dst

    def admit(r, n):
        role = router.role(n, r.id) if hasattr(router, "role") else "single"
        if role == "split_dst":
            rec = router.active[n][r.id]
            job = Job(r.id, samples[r.id, n], now, role, rec["bind_s"])
            log[r.id].update(node=f"{rec['src']}>{n}")
        else:
            job = Job(r.id, samples[r.id, n], now, role)
            log[r.id].update(node=n, dispatch=now)
        sim[n].jobs.append(job)
        if policy in QUEUE_ROUTERS:
            router.mark_http_start(r, n, now)

    def queue_dispatch(**kw):
        for r, n in router.dispatch_adaptive(now, **kw):
            admit(r, n)

    while arrivals or kv_events or any(n.jobs or n.waiting for n in sim.values()):
        t_node = min((n.next_event(now), name) for name, n in sim.items())
        t_arr = arrivals[0].arrival if arrivals else INF
        t = min(t_node[0], t_arr, min(kv_events)[0] if kv_events else INF)
        if t == INF:
            raise RuntimeError(f"{policy}: {sum(len(n.waiting) for n in sim.values())} waiting, "
                               f"{len(router.queue) if hasattr(router, 'queue') else 0} queued, nothing running")
        for n in sim.values():
            n.advance(t - now)
        now = t
        # Node events: prompt done (first token), decode done (completion).
        for n in sim.values():
            for j in list(n.jobs):
                if j.first is None and j.prompt_left <= 1e-9 and j.wait_left <= 0:
                    j.prompt_left, j.first = 0.0, now
                    if policy in QUEUE_ROUTERS and hasattr(router, "mark_first_token"):
                        router.mark_first_token(by_id[j.rid], n.name, now)
                    if j.role == "split_src":   # save + copy, then the router places the decode
                        n.jobs.remove(j)
                        r = by_id[j.rid]
                        kv_events.append((now + router.move_s(r) - router.params["restore_s"], r.id))
                        continue
                if j.first is not None and j.tokens_left <= 1e-9:
                    j.finish = now
                    n.jobs.remove(j)
                    finish(policy, router, n, j, by_id[j.rid], now, log, admit, queue_dispatch)
        for ev in sorted(e for e in kv_events if e[0] <= now + 1e-9):
            kv_events.remove(ev)
            for r, n in router.kv_ready(by_id[ev[1]], now):
                admit(r, n)
        if arrivals and arrivals[0].arrival <= now:
            r = arrivals.popleft()
            router.request_slos[r.id] = slos[r.id]
            log[r.id] = {}
            if policy in QUEUE_ROUTERS:
                queue_dispatch(arrived=r)
            else:
                name = router.assign(r.run, now)[0]
                if len(sim[name].jobs) < sim[name].slots:
                    admit(r, name)
                else:
                    sim[name].waiting.append(r)
    return log


def finish(policy, router, n, j, r, now, log, admit, queue_dispatch):
    log[r.id].update(first=j.first, finish=now, out=j.out, prompt_s=j.prompt_s, tpot_alone=j.tpot)
    if policy not in QUEUE_ROUTERS:
        router.done(n.name, now)
        if n.waiting:
            admit(n.waiting.popleft(), n.name)
        return
    queue_dispatch(finished=(r, n.name, now - log[r.id]["dispatch"], True))
    # Server-side timing as llama-server would report it: prompt and decode wall time.
    prompt_ms = (j.first - j.admit) * 1000
    obs = {"modality": r.modality, "image_count": int(RUNS[r.run][1]) if r.modality == "image" else 0,
           "audio_duration_s": float(RUNS[r.run][1]) if r.modality == "audio" else 0.0,
           "prompt_tokens": r.prompt_tokens, "output_tokens": j.out,
           "encoding_ms": prompt_ms * j.enc_s / j.prompt_s if j.prompt_s else 0.0,
           "prompt_ms": prompt_ms, "decode_ms": (now - j.first) * 1000}
    obs["prefill_ms"] = obs["prompt_ms"] - obs["encoding_ms"]
    for k in ("encoding", "prefill", "decode"):
        obs[f"{k}_s"] = obs[f"{k}_ms"] / 1000
    with router.lock:
        rec_base = getattr(router, "_sim_base", {}).pop(r.id, None)
    router.apply_online_feedback(
        request=r, node=n.name, observation=obs, overlaps=router.pop_completed_overlap(r.id),
        base_prediction=rec_base[0] if rec_base else None,
        expected_output_tokens=rec_base[1] if rec_base else None, actual_output_tokens=j.out)


### routers ###

def offline_stage_params(nodes, table):
    """Lilian's per-node stage parameters (calibrate_node) from Phase 1 alone timings.

    Phase 1 has prompt time (encode + prefill) but no encoding split; encoding of image/audio is
    estimated as prompt time - prompt tokens x the node's text prefill time per token."""
    params = {}
    for name, cfg in nodes.items():
        per_token = median(table[name][run]["prompt_s"] / table[name][run]["prompt_tokens"]
                           for run in ("01", "02", "03"))
        rows = []
        for run, (modality, size) in RUNS.items():
            t = table[name][run]
            enc = max(0.0, t["prompt_s"] - per_token * t["prompt_tokens"]) if modality in ("image", "audio") else 0.0
            rows.append({"modality": modality, "size": size, "prompt_tokens": t["prompt_tokens"],
                         "output_tokens": t["out"], "encoding_ms": enc * 1000,
                         "prefill_ms": (t["prompt_s"] - enc) * 1000,
                         "decode_ms": t["tpot_s"] * t["out"] * 1000})
        params[name] = calibrate_node(rows)
    return params


class SimAdaptiveRouter(Router):
    """Lilian's adaptive router, remembering each dispatch's base prediction for feedback."""

    def dispatch_adaptive(self, now, arrived=None, finished=None):
        out = super().dispatch_adaptive(now, arrived, finished)
        base = self.__dict__.setdefault("_sim_base", {})
        for r, n in out:
            rec = self.active[n][r.id]
            base[r.id] = (rec["base_prediction"], rec["expected_output_tokens"])
        return out


def make_router(policy, nodes, table, s2, args):
    if policy in POLICIES:
        costs, _, gains = node_model(nodes)
        return Router(policy, nodes, costs, gains, args.seed)
    if policy == "adaptive":
        r = SimAdaptiveRouter("adaptive", nodes, {n: {} for n in nodes}, {n: 1.0 for n in nodes},
                              args.seed, stage_params=offline_stage_params(nodes, table),
                              interference_predictor=InterferencePredictor())
        r.output_estimates = {run: median(table[n][run]["out"] for n in nodes) for run in RUNS}
        return r
    if policy in STAGE_POLICIES:
        if STAGE_POLICIES[policy]["reuse_prefix"]:
            raise SystemExit(f"{policy}: prefix reuse is not modeled in the simulator")
        return StageRouter(nodes, table, s2, args.seed, stage_params(args, policy), policy)
    raise SystemExit(f"unknown policy {policy!r}")


### inputs and evaluation ###

def setup_nodes(path, slots_arg):
    nodes = load_nodes(path)
    slots = {**SLOTS, **{k: int(v) for k, _, v in (p.partition("=") for p in slots_arg.split(",") if p)}}
    for name, cfg in nodes.items():
        cfg["slots"] = slots.get(name, 2)
    return nodes


def draw_samples(nodes, reqs, table, seed, output_mode):
    """Alone (prompt_s, encoding_s estimate, tpot_s, output tokens) per (request, node), drawn once."""
    rng = random.Random(seed)
    pool = {}
    for name, cfg in nodes.items():
        rows = solo_rows(cfg["profile"])
        for run in RUNS:
            rs = [r for r in rows if r["run"] == run]
            rs = [r for r in rs if r.get("output_mode", "natural") == output_mode] or rs
            pool[name, run] = [(float(r["server_prompt_ms"]) / 1000, float(r["tpot_ms"]) / 1000,
                                int(float(r["output_tokens"]))) for r in rs]
    out = {}
    for r in reqs:
        for name in nodes:
            t = table[name][r.run]
            prompt_s, tpot, n_out = rng.choice(pool[name, r.run] or [(t["prompt_s"], t["tpot_s"], int(t["out"]))])
            out[r.id, name] = (prompt_s, 0.0, tpot, max(1, n_out))
    return out


def build(trace_path, nodes, table, n=None):
    trace = list(csv.DictReader(open(trace_path, newline="", encoding="utf-8")))[:n]
    first = next(iter(nodes))
    reqs, slos = [], {}
    for q in trace:
        arrival = float(q["arrival_s"])
        r = Request(int(q["id"]), q["run"], q["modality"], table[first][q["run"]]["prompt_tokens"],
                    arrival, arrival + float(q["deadline_s"]))
        reqs.append(r)
        slos[r.id] = {"ttft_s": float(q["ttft_deadline_s"]), "tpot_s": float(q["tpot_slo_ms"]) / 1000}
    return reqs, slos


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    i = (len(xs) - 1) * q
    lo = int(i)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (i - lo)


def evaluate(policy, log, reqs, slos):
    rows = []
    for r in reqs:
        e = log[r.id]
        ttft = e["first"] - r.arrival
        tpot = (e["finish"] - e["first"]) / max(1, e["out"] - 1) if e["out"] > 1 else 0.0
        ok = (e["finish"] <= r.deadline, ttft <= slos[r.id]["ttft_s"], tpot <= slos[r.id]["tpot_s"])
        rows.append(dict(policy=policy, id=r.id, run=r.run, modality=r.modality, node=e["node"],
                         arrival_s=r.arrival, queue_s=e["dispatch"] - r.arrival, ttft_s=ttft,
                         tpot_ms=tpot * 1000, e2e_s=e["finish"] - r.arrival,
                         completion_slo_met=ok[0], ttft_slo_met=ok[1], tpot_slo_met=ok[2],
                         overall_slo_met=all(ok)))
    return rows


def summarize(rows, makespan):
    def att(k, rs):
        return sum(r[k] for r in rs) / len(rs)
    chat = [r for r in rows if r["modality"] == "chat"]
    return dict(requests=len(rows), slo=att("overall_slo_met", rows), ttft_slo=att("ttft_slo_met", rows),
                tpot_slo=att("tpot_slo_met", rows), deadline_slo=att("completion_slo_met", rows),
                chat_slo=att("overall_slo_met", chat) if chat else None,
                median_e2e_s=pct([r["e2e_s"] for r in rows], .5), p95_e2e_s=pct([r["e2e_s"] for r in rows], .95),
                p95_ttft_s=pct([r["ttft_s"] for r in rows], .95),
                chat_p95_ttft_s=pct([r["ttft_s"] for r in chat], .95) if chat else None,
                mean_queue_s=sum(r["queue_s"] for r in rows) / len(rows), makespan_s=makespan)


def cmd_run(args):
    nodes = setup_nodes(args.nodes, args.slots)
    table = load_stage_table(nodes, args.output)
    s2 = load_decode_slowdown(nodes)
    reqs, slos = build(args.trace, nodes, table, args.requests)
    samples = draw_samples(nodes, reqs, table, args.seed, args.output)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    print(f"{len(reqs)} requests of {args.trace}; nodes "
          + ", ".join(f"{n} ({c['slots']} slots, decode slowdown {s2[n]:.2f})" for n, c in nodes.items()))
    cols = ["slo", "ttft_slo", "tpot_slo", "deadline_slo", "chat_slo", "median_e2e_s", "p95_e2e_s",
            "p95_ttft_s", "chat_p95_ttft_s", "mean_queue_s", "makespan_s"]
    print(f"{'policy':<12}" + "".join(f"{c:>16}" for c in cols))
    for policy in args.policies.split(","):
        log = simulate(policy, nodes, reqs, samples, table, s2, args, slos)
        rows = evaluate(policy, log, reqs, slos)
        s = summarize(rows, max(e["finish"] for e in log.values()))
        print(f"{policy:<12}" + "".join(f"{s[c]:>16.3f}" if s[c] is not None else f"{'-':>16}" for c in cols))
        splits = Counter(r["node"] for r in rows if ">" in r["node"])
        if splits:
            print(f"{'':<12}split: {sum(splits.values())} of {len(rows)} requests "
                  + ", ".join(f"{k} {v}" for k, v in splits.most_common()))
        if not args.no_save:
            meta = dict(run_id=run_id, trace=Path(args.trace).stem, seed=args.seed)
            append_rows(OUT_DIR / "requests.csv", list(meta) + list(rows[0]), [{**meta, **r} for r in rows])
            append_rows(OUT_DIR / "summary.csv", list(meta) + ["policy"] + list(s),
                        [{**meta, "policy": policy, **s}])


def cmd_validate(args):
    """Simulate experiment 4's closed-loop pairs and compare each slowdown with the measured matrix."""
    nodes = setup_nodes(args.nodes, "")
    table = load_stage_table(nodes, "fixed")
    s2 = load_decode_slowdown(nodes)
    print(f"{'node':<14}{'run':>5}{'other':>7}{'measured':>10}{'model':>9}")
    errs = []
    for name, cfg in nodes.items():
        path = INTERFERENCE_DIR / cfg["profile"] / "matrix.csv"
        if not path.exists():
            continue
        for cell in csv.DictReader(open(path, newline="", encoding="utf-8")):
            if cell["other_run"] == "solo" or not cell["slowdown"]:
                continue
            model = pair_slowdown(table[name], s2[name], cell["run"], cell["other_run"])
            measured = float(cell["slowdown"])
            errs.append(abs(model / measured - 1))
            print(f"{name:<14}{cell['run']:>5}{cell['other_run']:>7}{measured:>10.2f}{model:>9.2f}")
    if errs:
        print(f"median |model / measured - 1| = {median(errs):.1%} over {len(errs)} cells")


def pair_slowdown(table, s2, run, other, horizon=4000.0):
    """Mean e2e of `run` with `other` streaming back to back beside it, / alone, on one 2-slot node."""
    node = Node("x", 2, s2)
    streams = {0: run, 1: other}
    t_by = {}
    now, e2e, rid = 0.0, [], 0

    def start(stream):
        nonlocal rid
        t = table[streams[stream]]
        job = Job(rid, (t["prompt_s"], 0.0, t["tpot_s"], int(t["out"])), now)
        node.jobs.append(job)
        t_by[rid] = stream
        rid += 1

    start(0)
    start(1)
    while now < horizon:
        t = node.next_event(now)
        node.advance(t - now)
        now = t
        for j in list(node.jobs):
            if j.first is None and j.prompt_left <= 1e-9:
                j.prompt_left, j.first = 0.0, now
            if j.first is not None and j.tokens_left <= 1e-9:
                node.jobs.remove(j)
                if t_by[j.rid] == 0:
                    e2e.append(now - j.admit)
                start(t_by.pop(j.rid))
    alone = table[run]["prompt_s"] + table[run]["out"] * table[run]["tpot_s"]
    return median(e2e) / alone


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="simulate a trace with each policy")
    r.add_argument("--trace", required=True)
    r.add_argument("--nodes", default="results/routing/nodes.json")
    r.add_argument("--policies", default="rr,least,ect,adaptive,stage")
    r.add_argument("--slots", default="", help="slots per node as name=k,... (c7i.xlarge 1, others 2)")
    r.add_argument("--output", choices=("natural", "fixed"), default="natural")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--requests", type=int)
    add_stage_args(r)
    r.add_argument("--no-save", action="store_true")
    v = sub.add_parser("validate", help="node model vs experiment 4's measured slowdowns")
    v.add_argument("--nodes", default="results/routing/nodes.json")
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
    {"run": cmd_run, "validate": cmd_validate}[args.command](args)


if __name__ == "__main__":
    main()
