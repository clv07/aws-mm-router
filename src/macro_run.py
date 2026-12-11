#!/usr/bin/env python3
"""Replay a macrobenchmark trace on the live nodes (`run`) or in the simulator (`sim`), with
main.py's unchanged replay loop, router policies, simulator and evaluation.

  python src/macro_run.py run --trace traces/macro/s1-poisson-load0.8-s1.csv \
      --nodes results/macro/nodes-macro.json --policy ect --cluster macro --out-dir results/macro
  python src/macro_run.py sim --trace traces/macro/s1-poisson-load0.8-s1.csv \
      --nodes results/macro/nodes-macro.json --policies rr,least,ect,ect-token,slo --out-dir results/macro-sim

Differences from `main.py run/sim`, all for the macrobenchmark:
  - node files with a `profiles` list (macro_core's profile view) and a `slots` check against /props;
  - ect-token (ect with the cost adjusted for the request's prompt length);
  - --timeout / --max-drain: close a request after N s in total / N s after the last arrival
    (also while it still waits in llama-server's queue); it then ends as an error row;
  - rows also record the node file, catalog, trace hash, answer cap and trace length, and a run that
    already completed in --out-dir is refused (unless --force);
  - sim: --deadlines trace (the trace's deadline_s) and --service token (alone time from each
    request's prompt and output tokens).
Every scheduled arrival yields exactly one row (ok, error, timeout or unfinished).
"""
from __future__ import annotations

import argparse
from argparse import Namespace
import json
from pathlib import Path
import random
import sys

import benchmark
import macro_config as C
import macro_core as core
import main as runner


# ---------------------------------------------------------------- shared

def read_csv(path):
    return core.R.read_csv(path)


REQUEST_FILES = ('requests.csv', 'requests_stage.csv', 'requests_dialogue.csv')
SUMMARY_FILES = ('summary.csv', 'summary_dialogue.csv')


def read_union(out_dir, names):
    """Rows of every existing file of `names` in out_dir, one column set (missing columns blank).
    The team runner writes stage and dialogue runs to their own files (main.py)."""
    rows, fields = [], {}
    for name in names:
        path = Path(out_dir) / name
        if path.exists():
            part = read_csv(path)
            rows += part
            fields.update(dict.fromkeys(k for r in part for k in r))
    return [{k: r.get(k) if r.get(k) is not None else '' for k in fields} for r in rows]


def read_requests(out_dir):
    """Request rows of out_dir: requests.csv, requests_stage.csv and requests_dialogue.csv."""
    return read_union(out_dir, REQUEST_FILES)


def read_summaries(out_dir):
    """Summary rows of out_dir: summary.csv and summary_dialogue.csv."""
    return read_union(out_dir, SUMMARY_FILES)


def trace_runs(trace):
    """Run ids of the trace's macro/Phase 1 rows; conversation rows (`dataset` set, run 25) have no
    macro profile by design (their costs come from the pilot) and are skipped."""
    return list(dict.fromkeys(q['run'] for q in trace if not q.get('dataset')))


def complete(summary_row):
    """A summary row of a run that replayed its whole trace (not --requests N, not interrupted)."""
    return (summary_row.get('group') == 'all' and summary_row.get('trace_requests') not in (None, '')
            and int(summary_row['requests']) == int(summary_row['trace_requests']))


def run_labels(args):
    """What a macro run depends on: node file, catalog, trace, answer cap, trace length."""
    meta_path = Path(args.trace).with_suffix('.json')
    meta = json.loads(meta_path.read_text()).get('macro', {}) if meta_path.exists() else {}
    labels = {'nodes_file': Path(args.nodes).name, 'catalog_sha256': meta.get('catalog_sha256', ''),
            'trace_sha256': core.file_sha256(args.trace), 'output_cap': benchmark.OUTPUT_TOKENS,
            'trace_requests': len(read_csv(args.trace))}
    if meta.get('selected_contexts'):
        labels['trace_sidecar_sha256'] = core.file_sha256(meta_path)
    return labels


def unique_run_id(out_dir):
    """main.new_run_id(), suffixed if that second's id is already used in out_dir (fast queues)."""
    run_id = runner.new_run_id()
    used = {r['run_id'] for r in read_requests(out_dir)} | {r['run_id'] for r in read_summaries(out_dir)}
    k, candidate = 1, run_id
    while candidate in used:
        k += 1
        candidate = f'{run_id}-{k}'
    return candidate


# ---------------------------------------------------------------- run

def check_run_allowed(args, nodes, server_slots, extra):
    """Refuse a run whose node file disagrees with the servers, or that already completed."""
    for name, cfg in nodes.items():
        if cfg.get('slots') is not None and server_slots[name] is not None and int(cfg['slots']) != server_slots[name]:
            raise SystemExit(f'{args.nodes}: {name} has slots {cfg["slots"]} but its server reports '
                             f'{server_slots[name]}; restart it with SLOTS={cfg["slots"]} or fix the node file')
    summary = Path(args.out_dir) / 'summary*.csv'
    if not args.force and not args.requests:
        for r in read_summaries(args.out_dir):
            if (complete(r) and r.get('policy') == args.policy
                    and r.get('trace_sha256') == extra['trace_sha256'] and r.get('nodes_file') == extra['nodes_file']):
                if extra.get('trace_sidecar_sha256') != (r.get('trace_sidecar_sha256') or None):
                    raise SystemExit(f'{summary}: prior run used different pilot metadata; use a fresh output directory')
                raise SystemExit(f'{summary} already has a completed {args.policy} run of this trace with '
                                 f'{extra["nodes_file"]} (run_id {r["run_id"]}); pass --force to run it again')


def check_cids(trace, datasets=None):
    """Verify catalog row cids match the trace (rows without cid are skipped)."""
    trace = [q for q in trace if not q.get('dataset')]   # conversation rows have no catalog row
    if not any(q.get('cid') for q in trace):
        return
    datasets = datasets or {
        m: core.dataset_for(m, 'trace')
        for m in dict.fromkeys(q['modality'] for q in trace if q.get('cid'))
    }
    for q in trace:
        if not q.get('cid'):
            continue
        ds, size = datasets[q['modality']], core.RUNS[q['run']][1]
        if ds.cid(size, int(q['input'])) != q['cid']:   # catalog changed since the trace
            raise SystemExit(f"trace row {q['id']}: catalog row {q['input']} of run {q['run']} is "
                             f"{ds.cid(size, int(q['input']))}, trace expects {q['cid']}")


def require_stage_rows(nodes, runs):
    """Require >= 3 solo stage rows (any output mode) per (node, run) inside active()."""
    if core.STAGE is None:
        return
    short = []
    for name, cfg in nodes.items():
        rows = core.STAGE.solo_rows(cfg['profile'])
        for r in dict.fromkeys(runs):
            if sum(x.get('run') == r for x in rows) < 3:
                short.append(f'({name}, {r})')
    if short:
        raise SystemExit('too few solo stage rows (< 3) for (node, run): '
                         + ', '.join(short) + ' - profile more natural repeats of this run')


def build_bodies(args, trace, nodes):
    """HTTP body per trace request (catalog rows checked against the trace's cid), then warm-up."""
    datasets = {m: core.dataset_for(m, 'trace') for m in dict.fromkeys(q['modality'] for q in trace)}
    check_cids(trace, datasets)
    print('building requests', flush=True)
    bodies = {}
    for q in trace:
        ds, size = datasets[q['modality']], core.RUNS[q['run']][1]
        bodies[q['id']] = benchmark.payload(ds, q['modality'], size, int(q['input']), args.output)
    if not args.no_warmup:
        runner.warm_up(nodes, datasets, args.output)
    return bodies


def verify_mixed_replay(args, extra_argv):
    """Check the actual replay inputs before contacting any server, including for a short smoke."""
    path = Path(args.trace)
    sidecar = path.with_suffix('.json')
    meta = json.loads(sidecar.read_text()).get('macro', {}) if sidecar.is_file() else {}
    if not (meta.get('selected_contexts') or path.stem.startswith(C.TEAM_TRACE_PREFIX + '-')):
        return
    from macro_dialogues import verify_mixed
    from macro_mixed import checked_capabilities
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument('--reuse-profile', required=True, type=Path)
    options.add_argument('--manifest-dir', required=True, type=Path)
    actual, _ = options.parse_known_args(extra_argv)
    if args.output != 'natural':
        raise ValueError(f'{path}: mixed replay requires natural output')
    for file, field in ((path, 'trace_sha256'), (Path(args.nodes), 'nodes_sha256'),
                        (C.CATALOG_FILE, 'catalog_sha256'), (actual.reuse_profile, 'pilot_sha256'),
                        (actual.reuse_profile.with_name('capabilities.json'), 'capabilities_sha256')):
        if not file.is_file() or core.file_sha256(file) != meta.get(field):
            raise ValueError(f'{file}: missing or differs from {sidecar} ({field}); restore the pinned input')
    if meta.get('profile_inputs') != core.profile_input_hashes(args.nodes):
        raise ValueError(f'{path}: profile inputs changed since trace generation; rebuild both traces')
    checked_capabilities(actual.reuse_profile, json.loads(Path(args.nodes).read_text()))
    if verify_mixed(actual.manifest_dir) != meta.get('manifest_sha256'):
        raise ValueError(f'{actual.manifest_dir}: manifest differs from {sidecar}')


def team_run(args, extra_argv):
    """The team's live runner (main.main) on this trace, inside macro mode: stage*, adaptive, and
    least/ect with --runner team."""
    verify_mixed_replay(args, extra_argv)
    nodes = core.load_nodes(args.nodes)
    trace = runner.read_trace(args.trace, args.requests)
    runs = trace_runs(trace)
    core.require_profiles(nodes, runs, args.nodes)
    require_stage_rows(nodes, runs)
    check_cids(trace)
    extra = run_labels(args)
    server_slots = {n: benchmark.server_info(c['url'])[2] for n, c in nodes.items()}
    check_run_allowed(args, nodes, server_slots, extra)
    argv = ['main.py', 'run', '--trace', args.trace, '--nodes', str(core.view_file(args.nodes)),
            '--policy', args.policy, '--cluster', args.cluster, '--seed', str(args.seed),
            '--output', args.output, *extra_argv]
    if args.requests:
        argv += ['--requests', str(args.requests)]
    if args.no_warmup:
        argv.append('--no-warmup')
    if args.policy == 'adaptive' and not any(a == '--adaptive-config' or a.startswith('--adaptive-config=')
                                            for a in extra_argv):
        argv += ['--adaptive-config', str(Path(args.out_dir) / f'adaptive-{Path(args.nodes).stem}.json')]
    rid = unique_run_id(args.out_dir)
    core.RUN_META.update(extra)
    old_argv, old_new_run_id = sys.argv, runner.new_run_id
    sys.argv = argv
    runner.new_run_id = lambda: rid
    try:
        with core.runs_scope(runs):
            runner.main()
    finally:
        sys.argv = old_argv
        runner.new_run_id = old_new_run_id
        core.RUN_META.clear()
    new = [r for r in read_requests(args.out_dir) if r['run_id'] == rid]
    if len(new) != len(trace):
        raise SystemExit(f'{len(trace)} requests scheduled but {len(new)} rows written')


def inputs_cmd(args):
    """`inputs`: print stage table, decode slowdown and ect cost; compare against --ref outside active()."""
    if core.STAGE is None:
        raise SystemExit('inputs requires router.stage on this branch')
    ref_table = ref_s2 = ref_costs = None
    if args.ref:
        ref_nodes = core.R.load_nodes(args.ref)
        ref_runs = [r for r in (args.runs or list(core.PHASE1_RUNS)) if r in core.PHASE1_RUNS]
        with core.runs_scope(ref_runs):
            ref_table = core.STAGE.load_stage_table(ref_nodes, 'natural')
            ref_costs, _ = core.R.load_costs(ref_nodes)
        ref_s2 = core.STAGE.load_decode_slowdown(ref_nodes)
    with core.active():
        nodes = core.load_nodes(args.nodes)
        runs = list(dict.fromkeys(args.runs)) if args.runs else sorted(
            {r for c in nodes.values() for r in core.R.profile_costs(c['profile'])},
            key=list(core.RUNS).index,
        )
        if not runs:
            raise SystemExit(f'{args.nodes}: no runs found in profiles')
        with core.runs_scope(runs):
            table = core.STAGE.load_stage_table(nodes, 'natural')
            costs, _ = core.R.load_costs(nodes)
        s2 = core.STAGE.load_decode_slowdown(nodes)
    print('decode slowdown:')
    for n in nodes:
        print(f'  {n:<16} {s2[n]:.4f}')
    print(f'{"node":<16}{"run":>4}{"prompt_s":>10}{"tpot_s":>10}{"out":>8}{"prompt_tok":>12}{"ect_s":>10}')
    for n in nodes:
        for r in runs:
            t = table[n][r]
            print(f'{n:<16}{r:>4}{t["prompt_s"]:>10.4f}{t["tpot_s"]:>10.5f}'
                  f'{t["out"]:>8.1f}{t["prompt_tokens"]:>12.1f}{costs[n][r]:>10.4f}')
    if args.ref:
        diffs = []
        for n in set(nodes) & set(ref_s2):
            if s2[n] != ref_s2[n]:
                diffs.append(f'decode_slowdown[{n}]: {s2[n]} != {ref_s2[n]}')
        for n in set(nodes) & set(ref_table):
            for r in runs:
                if r in ref_table[n]:
                    if table[n][r] != ref_table[n][r]:
                        diffs.append(f'stage_table[{n}][{r}]: {table[n][r]} != {ref_table[n][r]}')
                    if costs[n][r] != ref_costs[n][r]:
                        diffs.append(f'ect_cost[{n}][{r}]: {costs[n][r]} != {ref_costs[n][r]}')
        if diffs:
            raise SystemExit('inputs differ from --ref:\n  ' + '\n  '.join(diffs))


def live(args):
    """`run`: replay the trace over the live nodes with one policy (main.replay), then evaluate."""
    nodes = core.load_nodes(args.nodes)
    trace = runner.read_trace(args.trace, args.requests)
    if any(q.get('dataset') for q in trace):
        raise SystemExit(f'{args.trace} has conversation rows: replay it with --runner team')
    runs = trace_runs(trace)
    # Profiles first: a missing (node, run) profile stops the run before any request is sent.
    costs, _estimated, gains = core.node_model(nodes, runs)
    core.MacroRouter.model = core.fit_service_model(nodes) if args.policy == 'ect-token' else None
    extra = run_labels(args)
    server_slots = {}
    for name, cfg in nodes.items():
        cfg['model'], _, server_slots[name], _ = benchmark.server_info(cfg['url'])
    check_run_allowed(args, nodes, server_slots, extra)
    for name, cfg in nodes.items():
        cfg['slots'] = server_slots[name] or 1
    mix = {r: sum(q['run'] == r for q in trace) / len(trace) for r in runs}
    offered = len(trace) / float(trace[-1]['arrival_s'])
    import macro_trace
    cap = macro_trace.print_model(nodes, costs, gains, mix)
    print(f'trace {args.trace}: {len(trace)} requests, offered {offered:.3f} req/s '
          f'= {offered / cap:.0%} of predicted capacity', flush=True)
    bodies = build_bodies(args, trace, nodes)
    labels = {'run_id': unique_run_id(args.out_dir), 'cluster': args.cluster, 'trace': Path(args.trace).stem,
              'policy': args.policy, 'seed': args.seed, 'output_mode': args.output, **extra}
    core.queue_prompts([{'run': q['run'], 'prompt': q.get('prompt_tokens_est') or None, 'id': q['id']} for q in trace])
    core.Limits.reset(args.timeout, args.max_drain, bodies, trace)
    try:
        rows, makespan, monitors = runner.replay(args, nodes, trace, costs, gains, bodies, labels)
    finally:
        core.Limits.reset()
    if len(rows) != len(trace):
        raise SystemExit(f'internal error: {len(trace)} requests scheduled but {len(rows)} rows written')
    runner.evaluate_run(rows, nodes, labels, offered, makespan, monitors)


# ---------------------------------------------------------------- sim

def logged_requests(out_dir, trace_path):
    """{trace id: row} of successful live requests of this trace in the output folder."""
    stem, path = Path(trace_path).stem, Path(out_dir) / 'requests.csv'
    logged = {}
    if path.exists():
        for r in read_csv(path):
            if r['trace'] == stem and r['status'] == 'ok' and r['prompt_tokens']:
                logged.setdefault(r['id'], r)
    return logged


def sim_requests(args, trace, nodes, costs, model):
    """A Request per trace row (prompt tokens, deadline) and each one's actual alone time per node."""
    logged = logged_requests(args.out_dir, args.trace)
    first = model[next(iter(nodes))]
    reqs = []
    for q in trace:
        arrival = float(q['arrival_s'])
        if args.deadlines == 'trace':
            if not q.get('deadline_s'):
                raise SystemExit(f'--deadlines trace: trace row {q["id"]} has no deadline_s (make it with --nodes)')
            slo = float(q['deadline_s'])
        else:
            slo = args.slo * min(costs[n][q['run']] for n in nodes)   # x alone time on the fastest node
        # Prompt tokens as logged live, else the trace's estimate, else the profile median.
        prompt = (float(logged[q['id']]['prompt_tokens']) if q['id'] in logged
                  else float(q['prompt_tokens_est']) if q.get('prompt_tokens_est')
                  else first['prompt'].get(q['run'], 0.0))
        reqs.append(core.R.Request(int(q['id']), q['run'], q['modality'], prompt, arrival, arrival + slo))
    rng = random.Random(args.seed)
    if args.service == 'token':
        actual = token_service_times(reqs, nodes, model, logged, rng)
    else:   # Phase 2: alone time drawn once from the profile requests, the same for every policy
        actual = {(r.id, n): rng.choice(model[n]['samples'].get(r.run) or [costs[n][r.run]])
                  for r in reqs for n in nodes}
    return reqs, actual, len(logged)


def token_service_times(reqs, nodes, model, logged, rng):
    """--service token: alone time on node n = (a[n,m] + b[n,m] * prompt + d[n] * output) x residual.

    Output tokens: as logged live for this request, else drawn once per request from the class's
    natural-output profile samples (pooled over nodes, so the same on every node). The residual is
    one actual/predicted ratio per request, drawn from the profiles and shared by all nodes."""
    pooled, residuals = {}, {}
    for name, cfg in nodes.items():
        fit = model[name]
        for r in core.R.phase1_requests(cfg['profile']):
            if r['output_mode'] != 'natural':
                continue
            pooled.setdefault(r['run'], []).append(float(r['output_tokens']))
            m = r['modality']
            pred = fit['a'][m] + fit['b'][m] * float(r['prompt_tokens']) + fit['d'] * float(r['output_tokens'])
            if pred > 0:
                residuals.setdefault(m, []).append(float(r['e2e_s']) / pred)
    actual = {}
    for r in reqs:
        out = (float(logged[str(r.id)]['output_tokens']) if str(r.id) in logged and logged[str(r.id)]['output_tokens']
               else rng.choice(pooled.get(r.run) or [model[next(iter(nodes))]['out'].get(r.run, 0.0)]))
        factor = rng.choice(residuals.get(r.modality) or [1.0])
        for n in nodes:
            fit = model[n]
            if r.modality not in fit['a']:
                raise SystemExit(f'--service token: node {n} has no profile for modality {r.modality}')
            base = fit['a'][r.modality] + fit['b'][r.modality] * r.prompt_tokens + fit['d'] * out
            actual[r.id, n] = max(0.05, base * factor)
    return actual


def simulate(args):
    """`sim`: main.sim_policy for each policy on the same requests and service times, then evaluate."""
    nodes = core.load_nodes(args.nodes)
    slots = {k: int(v) for k, _, v in (p.partition('=') for p in args.slots.split(',') if p)}
    for name, cfg in nodes.items():
        cfg['slots'] = slots.get(name, int(cfg.get('slots') or 2))
    trace = runner.read_trace(args.trace, args.requests)
    costs, _estimated, gains = core.node_model(nodes, trace_runs(trace))
    model = core.fit_service_model(nodes)
    policies = args.policies.split(',')
    known = tuple(runner.POLICIES) + tuple(core.R.QUEUE_POLICIES)
    for p in policies:
        if p not in known:
            raise SystemExit(f'unknown policy {p!r}: use {", ".join(known)}')
    reqs, actual, n_logged = sim_requests(args, trace, nodes, costs, model)
    label = args.slo if args.deadlines == 'factor' else 'trace'
    print(f'simulating {len(reqs)} requests of {args.trace}; deadlines: {args.deadlines}; service: {args.service}; '
          f'{n_logged} prompt/output token counts from {args.out_dir}/requests.csv')
    run_id = runner.new_run_id()
    by_arrival = sorted(reqs, key=lambda r: r.arrival)
    results = []
    for p in policies:
        core.queue_prompts([{'run': r.run, 'prompt': r.prompt_tokens, 'id': r.id} for r in by_arrival])
        results.append((p, *runner.sim_policy(p, nodes, costs, gains, model, reqs, actual, args.seed)))
    export_sim(args, nodes, reqs, actual, results, run_id, label)
    runner.evaluate_sim(results, reqs, nodes, Namespace(trace=args.trace, seed=args.seed, slo=label), run_id)


def export_sim(args, nodes, reqs, actual, results, run_id, label):
    """sim_requests.csv and sim_decisions.csv rows, as main.py sim writes them, plus service and node file."""
    out = Path(args.out_dir)
    for policy, log, decisions in results:
        rows = [dict(source='sim', run_id=run_id, trace=Path(args.trace).stem, policy=policy, seed=args.seed,
                     slo_mult=label, id=r.id, run=r.run, modality=r.modality, arrival_s=r.arrival,
                     node=log[r.id]['node'], node_slots=nodes[log[r.id]['node']]['slots'],
                     start_s=log[r.id]['dispatch'], finish_s=log[r.id]['finish'],
                     solo_s=actual[r.id, log[r.id]['node']], sim_deadline_s=r.deadline, predicted_finish_s=None,
                     service=args.service, nodes_file=Path(args.nodes).name) for r in reqs]
        benchmark.append_rows(out / 'sim_requests.csv', list(rows[0]), rows)
        benchmark.append_rows(out / 'sim_decisions.csv', ['run_id', 'policy', 'n', 'duration_us'],
                              [dict(run_id=run_id, policy=policy, n=i, duration_us=d * 1e6)
                               for i, d in enumerate(decisions)])


# ---------------------------------------------------------------- CLI

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run', help='replay a trace over the live nodes with one policy')
    p.add_argument('--trace', required=True)
    p.add_argument('--nodes', required=True, help='node file, e.g. results/macro/nodes-macro.json')
    p.add_argument('--policy', required=True,
                   choices=tuple(dict.fromkeys(tuple(core.R.POLICIES) + ('ect-token',) + core.TEAM_POLICIES)))
    p.add_argument('--runner', choices=('macro', 'team'), default='macro',
                   help="team: the team's runner (main.py run; always for stage*/adaptive); "
                        "macro: macro's own replay (rr/least/ect/ect-token, with --timeout/--max-drain)")
    p.add_argument('--cluster', required=True, help='label for this set of nodes, e.g. macro')
    p.add_argument('--out-dir', required=True, help='results folder, e.g. results/macro')
    p.add_argument('--seed', type=int, default=0, help='random policy and tie-breaks')
    p.add_argument('--output', choices=('natural', 'fixed'), default='natural')
    p.add_argument('--requests', type=int, help='replay only the first N requests (smoke tests)')
    p.add_argument('--no-warmup', action='store_true')
    p.add_argument('--timeout', type=float, help='close a request after this many seconds in total (overload: 600)')
    p.add_argument('--max-drain', type=float,
                   help='close every request still open this many seconds after the last arrival (overload: 900)')
    p.add_argument('--force', action='store_true', help='run even if --out-dir already has this run')
    p.set_defaults(func=live)
    p = sub.add_parser('sim', help='simulate a trace over the nodes with several policies')
    p.add_argument('--trace', required=True)
    p.add_argument('--nodes', required=True)
    p.add_argument('--policies', default='random,rr,least,ect,ect-token,slo')
    p.add_argument('--slots', default='', help='slots per node as name=k,... (default: the node file, else 2)')
    p.add_argument('--slo', type=float, default=5.0, help='--deadlines factor: SLO x the fastest alone time')
    p.add_argument('--deadlines', choices=('factor', 'trace'), default='trace',
                   help="trace: the trace's deadline_s (default); factor: --slo x fastest alone time (Phase 2)")
    p.add_argument('--service', choices=('sample', 'token'), default='token',
                   help='token: from prompt and output tokens via the token model (default); sample: Phase 2')
    p.add_argument('--out-dir', required=True, help='results folder; live rows here give logged token counts')
    p.add_argument('--seed', type=int, default=0, help='service time draws and tie-breaks')
    p.add_argument('--requests', type=int, help='simulate only the first N requests')
    p.set_defaults(func=simulate)
    p = sub.add_parser('inputs', help='print router inputs (stage table, decode slowdown, ect cost) and compare with --ref')
    p.add_argument('--nodes', required=True)
    p.add_argument('--ref', help='team node file to compare against (outside macro mode)')
    p.add_argument('--runs', nargs='+', help='run ids to inspect (default: all profiled runs)')
    p.set_defaults(func=inputs_cmd)
    args, extra = parser.parse_known_args(argv)
    if args.cmd == 'inputs':
        if extra:
            parser.error(f'unrecognized arguments: {" ".join(extra)}')
        inputs_cmd(args)
    elif args.cmd == 'run' and (args.runner == 'team' or args.policy in core.TEAM_ONLY_POLICIES):
        if args.policy not in core.TEAM_POLICIES:
            parser.error(f'--runner team does not run {args.policy}')
        if args.timeout is not None or args.max_drain is not None:
            parser.error('--timeout and --max-drain are not supported for team policies (use --max-drain-s)')
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        with core.active(out_dir=args.out_dir):
            team_run(args, extra)
    else:
        if extra:
            parser.error(f'unrecognized arguments: {" ".join(extra)}')
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        with core.active(out_dir=args.out_dir):
            args.func(args)


if __name__ == '__main__':
    main()
