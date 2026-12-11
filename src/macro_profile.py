#!/usr/bin/env python3
"""Profile the macrobenchmark workloads on one node with Phase 1's benchmark code (benchmark.run_pass).

  python src/macro_profile.py --runs 20 21 22 23 24 03 05 06 --repeats 20 --output natural \
      --save-answers --node c7a.2xlarge-macro --url http://127.0.0.1:18080
  python src/macro_profile.py --runs macro --repeats 5 --concurrency 1 2 --output fixed \
      --node c7a.2xlarge-macro --url http://127.0.0.1:18080

Runs 20-24 take their requests from the catalog's profiling pool (input k = pool row k; 0 = warm-up);
reused runs 03/05/06 from Phase 1's loaders. Results go to results/phase1/<node>__<model>/ in
Phase 1's format (use a -macro node label, never a -p2 folder). --save-answers also writes each
measured request's answer to answers_v2.jsonl there (correctness checks: macro_quality.py macro-agree).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import threading

import benchmark
import macro_core as core


def parse_runs(values):
    """--runs values -> run ids: 'phase1', 'macro' and/or explicit ids (order kept, no duplicates)."""
    out = []
    for v in values:
        for run in {'phase1': core.PHASE1_RUNS, 'macro': tuple(core.MACRO_RUNS)}.get(v, (v,)):
            if run not in core.RUNS:
                raise SystemExit(f'unknown run {run!r}: use phase1, macro or ids {", ".join(core.RUNS)}')
            if run not in out:
                out.append(run)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--runs', nargs='+', required=True, metavar='RUN',
                   help='phase1 (00-08), macro (20-24) and/or run ids, e.g. 20 21 22 23 24 03 05 06')
    p.add_argument('--save-answers', action='store_true',
                   help=f'also write each measured answer to {core.ANSWERS_JSONL} in the results folder')
    p.add_argument('--repeats', type=int, default=benchmark.REPEATS,
                   help='measured requests per workload (times --concurrency)')
    p.add_argument('--concurrency', type=int, nargs='+', default=[1], help='one pass per value, e.g. 1 2')
    p.add_argument('--allow-queue', action='store_true', help='allow concurrency above the slot count')
    p.add_argument('--output', nargs='+', choices=benchmark.OUTPUT_MODES, default=['natural'],
                   help='natural and/or fixed (ignore_eos, always the full answer cap)')
    p.add_argument('--run-id', help='label shared by all rows (default: current UTC time)')
    p.add_argument('--where', action='store_true', help='print the results folder, then exit')
    p.add_argument('--node', help='node label, e.g. c7a.2xlarge-macro (default: this EC2 instance type)')
    p.add_argument('--url', default='http://127.0.0.1:8080', help='llama-server address')
    p.add_argument('--ssh', help='sample CPU/RAM on this SSH host instead of locally')
    args = p.parse_args(argv)
    with core.active():
        profile(p, args)


def profile(parser, args):
    selected = {run: core.RUNS[run] for run in parse_runs(args.runs)}
    node = args.node or benchmark.instance_type()
    model, build, slots, ctx = benchmark.server_info(args.url)
    out_dir = benchmark.RESULTS_DIR / f'{node}__{model}'
    if args.where:
        print(out_dir)
        return
    if node.endswith('-p2'):
        parser.error('never profile into a -p2 folder (Phase 2 costs would change): use <node>-macro')
    if slots is not None and max(args.concurrency) > slots and not args.allow_queue:
        parser.error(f'--concurrency {max(args.concurrency)} exceeds the server\'s {slots} slots')
    run_id = args.run_id or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    print(f'run_id={run_id} node={node} model={model} build={build} slots={slots} ctx_per_slot={ctx} '
          f'runs={list(selected)} -> {out_dir}', flush=True)
    benchmark.save_system_info(out_dir, run_id, slots)
    datasets = {}
    for modality, _ in selected.values():
        datasets.setdefault(modality, core.dataset_for(modality, 'profile'))
    out_dir.mkdir(parents=True, exist_ok=True)
    core.Answers.folder = out_dir if args.save_answers else None
    try:
        for output_mode in args.output:
            for concurrency in args.concurrency:
                core.Answers.config = {'run_id': run_id, 'node': node, 'output_mode': output_mode,
                                       'concurrency': concurrency}
                benchmark.run_pass(args, selected, datasets, out_dir, threading.Lock(),
                                   {'run_id': run_id, 'model': model, 'llama_build': build, 'node': node,
                                    'slots': slots, 'ctx_per_slot': ctx}, output_mode, concurrency)
    finally:
        core.Answers.folder = None
    print(f'Appended results to {out_dir}/{benchmark.SUMMARY_CSV} and {benchmark.REQUESTS_CSV} (run_id={run_id})')


if __name__ == '__main__':
    main()
