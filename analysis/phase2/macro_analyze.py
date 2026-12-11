"""Macrobenchmark analysis: analyze.py's standard tables (unchanged code) plus the macro tables.

  python analysis/phase2/macro_analyze.py --batches results/macro --nodes results/macro/nodes-macro.json \
      --out results/macro/analysis
  python analysis/phase2/macro_analyze.py --batches results/macro-sim --nodes results/macro/nodes-macro.json \
      --out results/macro-sim/analysis

What differs from `analyze.py --batches ... --nodes ...`:
  - node files with a `profiles` list work (macro_core's profile view), and costs are loaded only for
    the runs in the batches (20-24 have no Phase 1 folders to estimate from);
  - met_ttft_tpot (attainment_ttft_tpot) also scores requests without a TPOT target (VQA, CoQA: TTFT
    only) and skips the TPOT check for answers under MIN_TPOT_TOKENS tokens;
  - the macro tables (macro_tables.py): per class and family, seed-pooled with block-bootstrap CIs,
    paired policy differences, deadline re-scoring, prediction error, steady state, lateness,
    simulator cross-check; partial runs are excluded unless --include-partial.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / 'src'), str(HERE)]

import analyze                     # noqa: E402  (analysis/phase2/analyze.py, unchanged)
import macro_config as C           # noqa: E402
import macro_core as core          # noqa: E402
import macro_run                   # noqa: E402
import macro_tables                # noqa: E402

_orig_read = analyze.read


def union_read(path):
    """analyze.read, but a batch's requests.csv / summary.csv stand for every request / summary
    file the team runner writes (requests_stage.csv, requests_dialogue.csv, summary_dialogue.csv)."""
    path = Path(path)
    if path.name == 'requests.csv':
        return macro_run.read_requests(path.parent)
    if path.name == 'summary.csv':
        return macro_run.read_summaries(path.parent)
    return _orig_read(path)


def batch_runs(batches):
    """Run ids in the batches' request files (costs are needed for these only). The CoQA conversation
    run has no profile cost (its rows carry trace deadlines) and is left out."""
    runs = {r['run'] for b in batches for name in ('requests.csv', 'sim_requests.csv')
            for r in union_read(Path(b) / name) if not r.get('dataset') and r['run'] != core.DIALOGUE_DATASET[1][0]}
    if not runs:
        raise SystemExit(f'no requests.csv or sim_requests.csv rows in {", ".join(map(str, batches))}')
    return sorted(runs, key=list(core.RUNS).index)


class TraceRows:
    """Trace rows by (trace stem, id), found under --traces as analyze.normalize finds them."""
    def __init__(self, roots):
        self.roots, self.cache = roots, {}
        self.hashes, self.sidecar_hashes, self.metadata = {}, {}, {}

    def get(self, trace, rid):
        if trace not in self.cache:
            paths = {p.resolve() for root in self.roots for p in Path(root).rglob(trace + '.csv')}
            if len(paths) != 1:
                raise ValueError(f'ambiguous/missing trace {trace}: {paths}')
            path = paths.pop()
            self.cache[trace] = analyze.unique(analyze.read(path), ('id',))
            self.hashes[trace] = core.file_sha256(path)
            sidecar = path.with_suffix('.json')
            self.sidecar_hashes[trace] = core.file_sha256(sidecar) if sidecar.exists() else None
            self.metadata[trace] = json.loads(sidecar.read_text()).get('macro', {}) if sidecar.exists() else {}
        return self.cache[trace][(rid,)]


def score_ttft_tpot(r, q):
    """Joint TTFT/TPOT attainment of a live request: both must hold and failures miss; TPOT only
    where the trace sets a target and the answer has at least MIN_TPOT_TOKENS tokens."""
    ttft_deadline, tpot_slo = analyze.number(q, 'ttft_deadline_s'), analyze.number(q, 'tpot_slo_ms')
    if r['source'] != 'aws' or ttft_deadline is None:
        return
    tokens = analyze.number(r, 'output_tokens')
    check_tpot = tpot_slo is not None and (tokens is None or tokens >= C.MIN_TPOT_TOKENS)
    r['met_ttft_tpot'] = (r['status'] == 'ok' and r['ttft'] is not None and r['ttft'] <= ttft_deadline
                          and (not check_tpot or (r['tpot'] is not None and r['tpot'] <= tpot_slo)))


def runner_timing(r):
    """Undo analyze.normalize's second count of the router wait on rows of the current team runner.

    main.py (replay and replay_adaptive) writes e2e_s and ttft_s measured from the request's
    arrival, queue_s as the router wait (dispatch - arrival) and the server's queue estimate as
    server_queue_est_s; such rows carry router_queue_s. analyze.normalize was written for rows whose
    e2e_s/ttft_s/queue_s were HTTP-side times from sent_s, so on these rows it adds sent - arrival
    a second time (finish, latency, ttft, met, slowdown) and reads the router wait as server queue
    (busy, node_wait_net_s). Rows without router_queue_s (older runs) are left unchanged."""
    if r.get('source') != 'aws' or r.get('router_queue_s') in (None, ''):
        return
    arrival, old_latency = r['arrival'], r['latency']
    r['finish'] = arrival + float(r['e2e_s'])
    r['latency'] = r['finish'] - arrival
    r['ttft'] = float(r['ttft_s']) if r.get('ttft_s') not in (None, '') else None
    if r.get('slowdown') is not None and old_latency:   # same baseline: rescale
        r['slowdown'] = r['slowdown'] * r['latency'] / old_latency
    if r.get('deadline') is not None:
        r['met'] = r['status'] == 'ok' and r['latency'] <= r['deadline']
    server_queue = analyze.number(r, 'server_queue_est_s')
    r['node_wait_net_s'] = server_queue
    r['busy'] = r['sent'] + server_queue if server_queue is not None and r.get('server_prompt_ms') else None
    if 'net_s' in r:   # --link: the node queue is the server wait minus the network time
        r['node_queue_s'] = max(0.0, server_queue - r['net_s']) if server_queue is not None else None


def collecting_normalize(collected, traces):
    """analyze.normalize, then the runner timing fix and the macro scoring on its rows (also used by
    the standard tables)."""
    original = analyze.normalize

    def normalize(batch, roots, costs, link=None):
        rows = original(batch, roots, costs, link)
        for r in rows:
            runner_timing(r)
            trace = r['trace']
            q = traces.get(trace, r['id'])
            if r['source'] == 'aws' and trace.startswith(C.TEAM_TRACE_PREFIX + '-'):
                meta = traces.metadata[trace]
                digest = traces.hashes[trace]
                if (r.get('trace_sha256') != digest or meta.get('trace_sha256') != digest
                        or not r.get('trace_sidecar_sha256') or r['trace_sidecar_sha256'] != traces.sidecar_hashes[trace]):
                    raise ValueError(f'{trace}: result/sidecar hash differs from the CSV used to score deadlines')
                if q.get('dataset') and any(q[k] != r.get(k) for k in ('dataset', 'context_id', 'turn_id', 'session_id')):
                    raise ValueError(f'{trace} request {r["id"]}: replayed dialogue differs from trace')
                r['_cold_encoding'] = meta.get('cold_encoding_ms', {}).get(r['id'], {})
            score_ttft_tpot(r, q)
            factor = analyze.number(traces.get(r['trace'], r['id']), 'slo_factor')
            r['_baseline'] = r['deadline'] / factor if r['deadline'] is not None and factor and factor > 0 else None
        collected.extend(rows)
        return rows
    return original, normalize


def window_ends(rows, trim_end):
    """_hi per run: the analysis window end analyze.py uses (declared duration if complete, else
    the last arrival, minus --trim-end)."""
    for rs in analyze.groups(rows, ('source', 'run_id', 'policy')).values():
        first = rs[0]
        end = (float(first['duration']) if first['duration'] and len(rs) == first['trace_count']
               else max(r['arrival'] for r in rs))
        for r in rs:
            r['_hi'] = end - trim_end


def run(args):
    analyze.read = union_read
    try:
        _run(args)
    finally:
        analyze.read = _orig_read


def _run(args):
    with core.active():
        view = core.view_file(args.nodes)
        runs = batch_runs(args.batches)
        core.require_profiles(core.load_nodes(args.nodes), runs, args.nodes)
        rows = []
        original, analyze.normalize = collecting_normalize(rows, TraceRows(args.traces))
        try:
            with core.runs_scope(runs):
                analyze.analyze(argparse.Namespace(**{**vars(args), 'nodes': str(view)}))
        finally:
            analyze.normalize = original
        window_ends(rows, args.trim_end)
        tables = defaultdict(list)
        macro_tables.write_all(rows, args, tables, args.trim_start, None)
        args.out.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            analyze.write(args.out / (name + '.csv'),
                          [{k: v for k, v in r.items() if not k.startswith('_')} for r in table])
    print(f'wrote the standard and macro tables to {args.out}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--batches', type=Path, nargs='+', required=True, help='e.g. results/macro')
    p.add_argument('--traces', type=Path, nargs='+', default=[Path('traces')])
    p.add_argument('--nodes', required=True, help='node file, e.g. results/macro/nodes-macro.json')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--trim-start', type=float, default=60)
    p.add_argument('--trim-end', type=float, default=60)
    p.add_argument('--include-partial', action='store_true', help='also use partial runs (smoke tests only)')
    p.add_argument('--phase2-headline', help='Phase 2 headline.csv, for the M1 sign check of macro_paired')
    p.add_argument('--compare', type=Path, help='baseline requests.csv (e.g. live-amx) for router_error comparison')
    p.add_argument('--link', type=float, nargs=2, metavar=('RTT_S', 'MB_S'),
                   help='router-node link (round trip in s, MB/s): adds net_s and node_queue_s')
    run(p.parse_args(argv))


if __name__ == '__main__':
    main()
