#!/usr/bin/env python3
"""Macrobenchmark traces and live-run queue (plan §4, §7): everything from macro_config.py.

  python src/macro_queue.py traces --tier tier1                # write the tier's traces (macro_trace.py)
  python src/macro_queue.py plan --tier tier1 --out jobs.json  # job list, policy order rotated per seed
  ./src/macro_queue.sh run jobs.json --shutdown-cmd './stop-nodes.sh'   # run all, then shut the nodes down
  python src/macro_queue.py run jobs.json --dry-run            # show what would run / be skipped

Tiers: pilot (ect at 4 loads, 10 min), smoke (10 requests per scenario), tier1 (S1 Poisson x loads x
rr/least/ect, plus ect-token at TOKEN_LOAD), tier1b (bridge), tier2 (S1 on/off, S2, overload),
team (the team's six selected policies on the Azure-arrival traces at loads 1.0 and 1.4, main.py run).
`run` skips jobs already complete in <out-dir> (summary.csv or summary_dialogue.csv: same trace
hash, policy, node file, whole trace), refuses to start if the catalog, a trace, or the pilot or manifest a
conversation trace was built from changed since planning, logs every job to <out-dir>/queue.log, and
calls --shutdown-cmd when the queue ends or fails (also on Ctrl-C), so nodes never bill idle.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import signal
import subprocess
import sys

import macro_config as C

SRC = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def trace_path(scenario, arrivals, load, seed):
    return C.MACRO_TRACES / f"{scenario}-{arrivals}-load{load:g}-s{seed}.csv"


def team_traces(loads=None):
    """[(arrivals, load, seed)] of the team tier in TEAM_TRACES order (every load-1.0 trace before
    load 1.4), each entry at its own load, or at each of `loads` if given (no duplicates)."""
    out = []
    for _scenario, arrivals, load, seed in C.TEAM_TRACES:
        for load_val in (loads or [load]):
            if (arrivals, load_val, seed) not in out:
                out.append((arrivals, load_val, seed))
    return out


def team_trace_path(arrivals, load, seed):
    return C.MACRO_TRACES / f"team-mixed-{arrivals}-load{load:g}-s{seed}.csv"


def trace_specs(tier, knee=None, loads=None, duration=None):
    """[(path, macro_trace make args)] of a tier. Loads default to macro_config.LIVE_LOADS (team tier:
    the loads of TEAM_TRACES)."""
    team_loads = loads
    loads = loads or C.LIVE_LOADS
    duration = duration or C.DURATION_S
    common = ["--slo", "macro", "--ttft-slo", "macro", "--nodes", str(C.NODES_MACRO), "--duration", str(duration)]
    onoff = ["--burst-factor", str(C.ONOFF["burst_factor"]), "--burst-fraction", str(C.ONOFF["burst_fraction"]),
             "--burst-length", str(C.ONOFF["burst_length"])]
    if tier == "team":   # each TEAM_TRACES entry's own load unless --loads is given
        return [(team_trace_path(arrivals, load, seed),
                 ["--slo", "macro", "--ttft-slo", "macro", "--nodes", str(C.NODES_AMX),
                  "--duration", str(duration), "--mix", "macro", "--arrivals", arrivals,
                  "--load", str(load), "--seed", str(seed), "--no-tpot", "",
                  "--fixed-sessions", "--reuse-profile", str(C.TEAM_REUSE_PROFILE),
                  "--manifest-dir", str(C.TEAM_MANIFEST_DIR)])
                for arrivals, load, seed in team_traces(team_loads)]
    specs = []
    for seed in C.SEEDS:
        if tier in ("tier1", "smoke"):
            for load in loads:
                specs.append((trace_path("s1", "poisson", load, seed),
                              ["--mix", "macro", "--arrivals", "poisson", "--load", str(load), "--seed", str(seed)]))
        if tier in ("tier2", "smoke"):
            for load in C.ONOFF_LOADS:
                specs.append((trace_path("s1", "onoff", load, seed),
                              ["--mix", "macro", "--arrivals", "onoff", "--load", str(load), "--seed", str(seed), *onoff]))
            specs.append((trace_path("s2", "poisson", C.S2_LOAD, seed),
                          ["--mix", "macro-long", "--arrivals", "poisson", "--load", str(C.S2_LOAD), "--seed", str(seed)]))
    if tier in ("tier2", "smoke"):
        if knee is None and tier == "tier2":
            raise SystemExit("tier2 overload traces need --knee <req/s> (the knee measured by the pilot)")
        o = C.OVERLOAD
        for seed in o["seeds"]:
            # Smoke test without a knee: a 2x step. Otherwise knee_multiple x the knee (overload_factor).
            factor = f"{overload_factor(knee):g}" if knee else "2"
            specs.append((C.MACRO_TRACES / f"overload-step-s{seed}.csv",
                          ["--mix", "macro", "--arrivals", "step", "--load", str(o["base_load"]), "--seed", str(seed),
                           "--step-at", str(o["step_at"]), "--step-length", str(o["step_length"]),
                           "--step-factor", factor]))
    if tier == "pilot":
        for load in loads:
            specs.append((trace_path("pilot", "poisson", load, 1),
                          ["--mix", "macro", "--arrivals", "poisson", "--load", str(load), "--seed", "1",
                           "--duration", "600"]))
    return [(p, common + a) for p, a in specs]


def make_traces(args):
    """Write the tier's traces with macro_trace.py (bridge traces from the Phase 2 traces)."""
    import macro_trace
    if args.tier == "tier1b":
        for name in C.BRIDGE_TRACES:
            macro_trace.main(["bridge", "--from", f"traces/phase2/{name}.csv", "--nodes", str(C.NODES_BRIDGE)])
        return
    for path, make_args in trace_specs(args.tier, args.knee, args.loads, args.duration):
        macro_trace.main(["make", *make_args, "--out", str(path)])


def overload_factor(knee):
    """Step factor so the overload rate is knee_multiple x the knee, over the base rate at base_load."""
    import macro_core
    import macro_trace
    import tracegen
    with macro_core.active():
        mix = tracegen.parse_mix(macro_trace.MIXES["macro"])
        _, capacity = macro_trace.best_costs(str(C.NODES_MACRO), list(mix))
    base_rate = C.OVERLOAD["base_load"] * capacity(mix)
    return knee * C.OVERLOAD["knee_multiple"] / base_rate


def run_cli(fn, argv):
    old = sys.argv
    try:
        sys.argv = argv
        fn()
    finally:
        sys.argv = old


def rotate(policies, seed):
    """Policy order for a seed: rotated by seed - 1, so drift in the cluster favors no policy."""
    k = (seed - 1) % len(policies)
    return list(policies[k:]) + list(policies[:k])


def plan_jobs(tier, loads=None, requests=None):
    """Jobs of a tier: {trace, policy, nodes, args}."""
    jobs = []

    def add(trace, policies, seed, nodes=C.NODES_MACRO, extra=()):
        for p in rotate(policies, seed):
            jobs.append({"trace": str(trace), "policy": p, "nodes": str(nodes), "args": list(extra), "seed": seed})

    smoke = ["--requests", str(requests)] if requests else []
    if tier == "team":
        selected = None
        for arrivals, load, seed in team_traces(loads):
            trace = team_trace_path(arrivals, load, seed)
            contexts = validate_team_trace(trace, load, seed)
            if selected is not None and selected != contexts:
                raise ValueError("team loads have different dialogue contexts; rebuild both traces")
            selected = contexts
            inputs = dialogue_inputs(trace)
            sidecar = trace.with_suffix(".json")
            inputs[str(sidecar)] = sha(sidecar)
            macro = dialogue_meta(trace)
            manifest = Path(macro["manifest_dir"]) / "manifest.jsonl"
            for line in manifest.read_text().splitlines():
                for asset in json.loads(line).get("media", []):
                    inputs[str(manifest.parent / asset["path"])] = asset["sha256"]
            inputs.update(macro["profile_inputs"])
            inputs[str(C.NODES_AMX)] = macro["nodes_sha256"]
            inputs[str(C.CATALOG_FILE)] = macro["catalog_sha256"]
            for p in C.TEAM_POLICIES_LIVE:
                job = {"trace": str(trace), "policy": p, "nodes": str(C.NODES_AMX),
                       "args": [*smoke, *C.TEAM_EXTRA_ARGS.get(p, []), *dialogue_args(trace, p)], "seed": seed}
                if inputs:
                    job["inputs"] = inputs
                jobs.append(job)
        return jobs
    if tier == "tier1" and C.TOKEN_LOAD not in (loads or C.LIVE_LOADS):
        raise SystemExit(f"TOKEN_LOAD {C.TOKEN_LOAD} is not one of the loads {loads or C.LIVE_LOADS}: "
                         "ect-token would never run; set macro_config.TOKEN_LOAD to one of them")
    for seed in C.SEEDS:
        if tier in ("tier1", "smoke"):
            for load in loads or C.LIVE_LOADS:
                policies = C.TIER_POLICIES["tier1"] + (C.TIER_POLICIES["tier1-token"] if load == C.TOKEN_LOAD else ())
                add(trace_path("s1", "poisson", load, seed), policies, seed, extra=smoke)
        if tier in ("tier2", "smoke"):
            for load in C.ONOFF_LOADS:
                add(trace_path("s1", "onoff", load, seed), C.TIER_POLICIES["tier2"], seed, extra=smoke)
            add(trace_path("s2", "poisson", C.S2_LOAD, seed), C.TIER_POLICIES["tier2"], seed, extra=smoke)
            o = C.OVERLOAD
            if seed in o["seeds"]:
                add(C.MACRO_TRACES / f"overload-step-s{seed}.csv", C.TIER_POLICIES["tier2"], seed,
                    extra=[*smoke, "--timeout", str(o["timeout_s"]), "--max-drain", str(o["max_drain_s"])])
    if tier == "tier1b":
        for i, (name, policies) in enumerate(C.BRIDGE_TRACES.items()):
            add(C.MACRO_TRACES / "bridge" / f"bridge-{name}.csv", policies, i + 1, nodes=C.NODES_BRIDGE, extra=smoke)
    if tier == "pilot":
        for load in loads or C.LIVE_LOADS:
            add(trace_path("pilot", "poisson", load, 1), ("ect",), 1)
    if tier == "smoke":
        jobs = smoke_jobs(jobs, loads or C.LIVE_LOADS)
    return jobs


def validate_team_trace(trace, load, seed):
    import macro_core as core
    from macro_mixed import checked_capabilities, cohort, cohort_summary
    from macro_dialogues import verify_mixed
    sidecar = trace.with_suffix(".json")
    if not trace.is_file() or not sidecar.is_file():
        raise ValueError(f"{trace}: build the fixed-session team trace and sidecar before planning")
    meta = json.loads(sidecar.read_text())
    params = meta["params"]
    macro = meta["macro"]
    azure = meta.get("azure", {})
    if (azure.get("seconds_sha256") != C.AZURE_SECONDS_SHA256 or azure.get("source_sha256") != C.AZURE_2023["sha256"]
            or azure.get("offset") != C.AZURE_OFFSET):
        raise ValueError(f"{trace}: expected the pinned Azure Conversation window")
    if (not params.get("fixed_sessions") or params["arrivals"] != "azure" or params["load"] != load
            or params["seed"] != seed or sha(trace) != macro["trace_sha256"]
            or macro["catalog_sha256"] != sha(C.CATALOG_FILE)
            or not macro.get("capabilities_sha256")):
        raise ValueError(f"{trace}: stale or incompatible fixed-session trace; rebuild it")
    if macro.get("nodes_sha256") != sha(C.NODES_AMX):
        raise ValueError(f"{trace}: node configuration changed since trace generation; rebuild both traces")
    if macro.get("profile_inputs") != core.profile_input_hashes(C.NODES_AMX):
        raise ValueError(f"{trace}: profile inputs changed since trace generation; rebuild both traces")
    if (params.get("duration") != C.DURATION_S or params.get("mix") != "macro"
            or params.get("slo") != "macro" or params.get("ttft_slo") != "macro"
            or params.get("no_tpot") != "" or params.get("tpot_slo") != 3
            or params.get("capacity") is not None or params.get("rate") is not None):
        raise ValueError(f"{trace}: team queue requires the configured window, measured capacity and team SLOs")
    with trace.open(newline="") as f, core.active():
        rows = list(csv.DictReader(f))
        core.runner.validate_live_trace(rows, trace)
        contexts = cohort(rows)
    expected = cohort_summary(contexts, len(rows))
    if any(macro.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{trace}: dialogue counts or selected contexts differ from trace rows")
    if meta["stats"]["requests"] != len(rows) or azure.get("requests") != len(rows):
        raise ValueError(f"{trace}: request counts differ from the Azure window")
    if verify_mixed(macro["manifest_dir"]) != macro["manifest_sha256"]:
        raise ValueError(f"{trace}: unexpected contexts or changed manifest")
    checked_capabilities(Path(macro["reuse_profile"]), json.loads(C.NODES_AMX.read_text()))
    return contexts


def dialogue_meta(trace):
    """The sidecar's macro section of a trace with conversation rows, else {} (none, or not built)."""
    meta_path = Path(trace).with_suffix(".json")
    meta = json.loads(meta_path.read_text()).get("macro", {}) if meta_path.exists() else {}
    return meta if meta.get("dialogue_requests") else {}


def dialogue_args(trace, policy):
    """main.py run flags for a trace with conversation rows (its sidecar names the pilot and
    manifest it was built with); none for a trace without them or not yet built. --max-drain-s
    only for the policies main.py enforces it on (replay_adaptive: the stage policies)."""
    meta = dialogue_meta(trace)
    if not meta:
        return []
    drain = ["--max-drain-s", f"{C.TEAM_MAX_DRAIN_S:g}"] if policy in C.TEAM_DRAIN_POLICIES else []
    return ["--reuse-profile", meta["reuse_profile"], "--manifest-dir", meta["manifest_dir"], *drain]


def dialogue_inputs(trace):
    """{file: sha256} of the pilot and manifest a conversation trace was built from (its sidecar);
    refused if either changed since the trace was built: the trace's deadlines come from them."""
    meta = dialogue_meta(trace)
    if not meta:
        return {}
    # Keys as check_job_inputs rebuilds them: str(Path(...)) ("./a//b" -> "a/b").
    inputs = {str(Path(meta["reuse_profile"])): meta["pilot_sha256"],
              str(Path(meta["manifest_dir"]) / "manifest.jsonl"): meta["manifest_sha256"]}
    capabilities = Path(meta["reuse_profile"]).with_name("capabilities.json")
    if not capabilities.is_file():
        raise SystemExit(f"{capabilities} missing: restore the merged pilot before planning")
    # Older traces recorded the pilot hash only. Pin their capabilities when creating the job list.
    inputs[str(capabilities)] = meta.get("capabilities_sha256") or sha(capabilities)
    for path, digest in inputs.items():
        if not Path(path).exists() or sha(path) != digest:
            raise SystemExit(f"{path} changed or missing since {Path(trace).name} was built: rebuild the trace")
    return inputs


def smoke_jobs(jobs, loads):
    """Seed 1 only: every tier 1 policy on one S1 Poisson trace (TOKEN_LOAD if planned, else the first
    load), and one job for each other scenario (S1 on/off, S2, overload)."""
    load = C.TOKEN_LOAD if C.TOKEN_LOAD in loads else loads[0]
    s1 = str(trace_path("s1", "poisson", load, 1))
    seen, kept = set(), []
    for j in jobs:
        scenario = tuple(Path(j["trace"]).name.split("-")[:2])   # scenario and arrival pattern
        if j["seed"] != 1 or (scenario == ("s1", "poisson") and j["trace"] != s1):
            continue
        if scenario == ("s1", "poisson") or scenario not in seen:
            seen.add(scenario)
            kept.append(j)
    return kept


def plan(args):
    requests = args.requests or (10 if args.tier == "smoke" else None)   # a smoke test is short by definition
    jobs = plan_jobs(args.tier, args.loads, requests)
    catalog = json.loads(C.CATALOG_META.read_text())["sha256"]
    for j in jobs:
        if not Path(j["trace"]).exists():
            raise SystemExit(f"{j['trace']} missing: run `macro_queue.py traces --tier {args.tier}` first")
        j["trace_sha256"] = sha(j["trace"])
        j["catalog_sha256"] = catalog
    out_dir = args.out_dir or (C.SMOKE_OUT if args.tier == "smoke" else C.TEAM_OUT if args.tier == "team" else C.MACRO_OUT)
    cluster = args.cluster or ("aws-p2-amx-macro" if args.tier == "team" else "macro")
    out = {"tier": args.tier, "out_dir": str(out_dir), "cluster": cluster, "jobs": jobs}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}: {len(jobs)} jobs")


def done_keys(out_dir):
    """(trace_sha256, policy, nodes file) of runs that replayed their whole trace in out_dir
    (smoke runs with --requests N and interrupted runs do not count)."""
    from macro_run import complete, read_summaries
    return {(r.get("trace_sha256"), r["policy"], r.get("nodes_file"), r.get("trace_sidecar_sha256") or "") for r in read_summaries(out_dir)
            if complete(r)}


def log(out_dir, text):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {text}"
    print(line, flush=True)
    with (Path(out_dir) / "queue.log").open("a") as f:
        f.write(line + "\n")


def check_hashes(spec):
    catalog = json.loads(C.CATALOG_META.read_text())["sha256"]
    for j in spec["jobs"]:
        if j["catalog_sha256"] != catalog:
            raise SystemExit(f"catalog changed since planning ({j['catalog_sha256'][:12]} -> {catalog[:12]}): re-plan")
        check_job_inputs(j)


def check_job_inputs(job):
    if not Path(job["trace"]).is_file() or sha(job["trace"]) != job["trace_sha256"]:
        raise SystemExit(f"{job['trace']} changed or missing since planning: re-plan")
    inputs = job.get("inputs", {})
    args = job["args"]
    if "--reuse-profile" in args:
        pilot = Path(args[args.index("--reuse-profile") + 1])
        manifest = Path(args[args.index("--manifest-dir") + 1]) / "manifest.jsonl"
        if any(str(path) not in inputs for path in (pilot, pilot.with_name("capabilities.json"), manifest)):
            raise SystemExit("conversation job lacks pinned replay inputs: re-plan before running")
    for path, digest in inputs.items():
        actual = sha(path) if Path(path).is_file() else None
        if actual != digest:
            raise SystemExit(f"{path} changed or missing since planning: rebuild the trace and re-plan")


def command(spec, job, python):
    cmd = [python, str(SRC / "macro_run.py"), "run", "--trace", job["trace"], "--nodes", job["nodes"],
           "--policy", job["policy"], "--cluster", spec["cluster"], "--out-dir", spec["out_dir"],
           "--seed", "0", *job["args"]]
    return cmd


def run_queue(args):
    """Run every job not yet done; shut the nodes down when finished, on error or interruption."""
    spec = json.loads(Path(args.jobs).read_text())
    out_dir = spec["out_dir"]
    failed = None

    def stop(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, stop)
    try:
        check_hashes(spec)
        done = done_keys(out_dir)
        for k, job in enumerate(spec["jobs"], 1):
            sidecar_hash = job.get("inputs", {}).get(str(Path(job["trace"]).with_suffix(".json")), "")
            key = (job["trace_sha256"], job["policy"], Path(job["nodes"]).name, sidecar_hash)
            cmd = command(spec, job, args.python)
            if key in done and "--requests" not in job["args"]:
                log(out_dir, f"[{k}/{len(spec['jobs'])}] skip (done): {job['policy']} {job['trace']}")
                continue
            log(out_dir, f"[{k}/{len(spec['jobs'])}] {'would run' if args.dry_run else 'run'}: {shlex.join(cmd)}")
            if args.dry_run:
                continue
            check_job_inputs(job)
            result = subprocess.run(cmd)
            if result.returncode != 0:
                raise RuntimeError(f"job {k} exited with {result.returncode}: {shlex.join(cmd)}")
            log(out_dir, f"[{k}/{len(spec['jobs'])}] finished")
        log(out_dir, "queue finished")
    except BaseException as exc:   # also SystemExit (hash checks) and Ctrl-C: log, then shut down
        failed = exc
        log(out_dir, f"queue stopped: {exc}")
    finally:
        if args.shutdown_cmd and not args.dry_run:
            log(out_dir, f"shutdown: {args.shutdown_cmd}")
            subprocess.run(args.shutdown_cmd, shell=True)
    if failed:
        raise SystemExit(1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    tiers = ("pilot", "smoke", "tier1", "tier1b", "tier2", "team")
    s = sub.add_parser("traces", help="write a tier's traces")
    s.add_argument("--tier", required=True, choices=tiers)
    s.add_argument("--knee", type=float, help="tier2 overload: knee from the pilot, req/s")
    s.add_argument("--loads", type=float, nargs="+", help=f"default {C.LIVE_LOADS}")
    s.add_argument("--duration", type=float, help=f"arrival window, s (default {C.DURATION_S})")
    s.set_defaults(func=make_traces)
    s = sub.add_parser("plan", help="write a job list for a tier")
    s.add_argument("--tier", required=True, choices=tiers)
    s.add_argument("--loads", type=float, nargs="+", help=f"default {C.LIVE_LOADS}")
    s.add_argument("--requests", type=int, help="replay only the first N requests per job (default: all; smoke tier 10)")
    s.add_argument("--cluster", default=None, help="cluster label in the results (default macro, aws-p2-amx-macro for team)")
    s.add_argument("--out-dir", help=f"results folder (default {C.MACRO_OUT}; smoke tier {C.SMOKE_OUT}, "
                                     "so short smoke runs never mix with real ones)")
    s.add_argument("--out", required=True, help="job list file (JSON)")
    s.set_defaults(func=plan)
    s = sub.add_parser("run", help="run a job list back to back")
    s.add_argument("jobs", help="job list written by `plan`")
    s.add_argument("--dry-run", action="store_true", help="print what would run or be skipped")
    s.add_argument("--shutdown-cmd", help="shell command run when the queue ends or fails (stop the nodes)")
    s.add_argument("--python", default=sys.executable, help="interpreter for macro_run.py (default: this one)")
    s.set_defaults(func=run_queue)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
