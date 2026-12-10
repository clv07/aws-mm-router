#!/usr/bin/env python3
"""Macrobenchmark traces with real catalog requests, built on tracegen's arrival processes.

  python src/macro_trace.py make --mix macro --nodes results/macro/nodes-macro.json --load 0.8 --seed 1 \
      --out traces/macro/s1-poisson-load0.8-s1.csv
  python src/macro_trace.py bridge --from traces/phase2/poisson-load0.6-s1.csv --nodes results/macro/nodes-bridge.json
  python src/macro_trace.py capacity --nodes results/macro/nodes-macro.json --mix macro
  python src/macro_trace.py describe traces/macro/*.csv

A trace is tracegen's CSV + JSON (main.py-compatible columns: id, arrival_s, run, modality, size,
input, deadlines, burst) plus the catalog row each request replays (`cid`) and its prompt-token
estimate (`prompt_tokens_est`). Seed s draws catalog requests from its own disjoint block of the
trace pool, and reused runs 03/05/06 from inputs >= 1000 x s, so seeds are independent and no request
was used for profiling. The same seed at any load replays the same requests in the same order.
Deadlines: factor (--slo, per run id or modality; preset `macro`) x the fastest solo time on any
node; TTFT the same with --ttft-slo; TPOT --tpot-slo x the fastest solo time per token, none for
--no-tpot runs (answers too short).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random

import macro_config as C
import macro_core as core
import tracegen

MIXES = C.macro_mixes()                       # macro, macro-text-heavy, macro-image-heavy, macro-long
SLO_PRESETS = {'macro': C.SLO_MACRO}
MACRO_FIELDS = ['cid', 'prompt_tokens_est']   # after tracegen.FIELDS
COQA_RUN = '21'                               # single-turn CoQA rows: where conversation turns go


# ---------------------------------------------------------------- nodes and deadlines

def best_costs(nodes_path, runs):
    """Fastest solo time per run on any node, and the cluster capacity per mix (runs must be profiled)."""
    nodes = core.load_nodes(nodes_path)
    core.require_profiles(nodes, runs, nodes_path)
    with core.runs_scope(runs):
        return tracegen.best_costs(core.view_file(nodes_path))


def parse_slo(text):
    """'20=4,22=3' or 'chat=3,text=4' (run ids win over modalities) or a preset name ('macro')."""
    text = SLO_PRESETS.get(text, text)
    modalities = {m for m, _ in core.RUNS.values()}
    slo = {}
    for part in text.split(','):
        key, _, value = part.partition('=')
        if (key.strip() not in modalities and key.strip() not in core.RUNS) or not value:
            raise SystemExit(f'bad --slo entry {part!r}: use <modality>=<factor> or <run id>=<factor>')
        slo[key.strip()] = float(value)
    return slo


def slo_for(slo, run, what='--slo'):
    """Deadline factor of a run: its run id's entry, else its modality's; an error if neither."""
    factor = slo.get(run, slo.get(core.RUNS[run][0]))
    if factor is None:
        raise SystemExit(f'{what} has no factor for run {run} ({core.RUNS[run][0]}); add {run}=<factor>')
    return factor


def deadline_fields(run, factor, ttft_factor, best, best_ttft, best_tpot, tpot_slo, no_tpot):
    """slo_factor, deadline_s, ttft_deadline_s and tpot_slo_ms of one request (blank when unknown)."""
    return {'slo_factor': f'{factor:g}',
            'deadline_s': f'{factor * best[run]:.1f}' if best else '',
            'ttft_deadline_s': f'{ttft_factor * best_ttft[run]:.2f}' if run in best_ttft else '',
            'tpot_slo_ms': f'{tpot_slo * best_tpot[run]:.1f}' if run in best_tpot and run not in no_tpot else ''}


# ---------------------------------------------------------------- inputs

class MacroInputs:
    """Inputs of a macrobenchmark trace: catalog rows for runs 20-24 from the seed's block of the
    trace pool, and seed-specific input blocks for the reused runs 03/05/06 (never profiled inputs)."""

    def __init__(self, seed, allow_reuse=False):
        from loaders.catalog import CatalogDataset, blocks, seed_block
        self.block = seed_block(seed, allow_reuse)
        self.datasets, self.next, self.limit = {}, {}, {}
        self.CatalogDataset, self.blocks = CatalogDataset, blocks
        self.coco_images = None

    def take(self, run):
        """(input, cid, prompt_tokens_est) of the next request of run."""
        modality, size = core.RUNS[run]
        if run in core.MACRO_RUNS:
            ds = self.datasets.setdefault(modality, self.CatalogDataset(modality, 'trace'))
            start, end = self.blocks(len(ds.pools[str(size)]))[self.block]
            self.next.setdefault(run, start)
            if self.next[run] >= end:
                raise SystemExit(f'run {run}: the trace needs more than the {end - start} requests in its '
                                 'seed block (shorter trace, lower load, or a bigger catalog)')
            row = ds.row(size, self.next[run])
            self.next[run] += 1
            return row['index'], row['cid'], row['prompt_tokens_est']
        if run in C.REUSED_RUNS:
            step = size if modality == 'image' else 1
            k = self.next.get(run, 0)
            self.next[run] = k + 1
            lo, hi = C.REUSED_RANGES[run]
            if lo + (k + 1) * step > hi:
                raise SystemExit(f'run {run}: more than {(hi - lo) // step} requests in one seed block')
            index = C.REUSED_INPUT_BLOCK * (self.block + 1) + lo + k * step
            return index, '', reused_prompt_tokens(self, modality, size, index)
        raise SystemExit(f'run {run} is not part of the macrobenchmark (runs 20-24 and {", ".join(C.REUSED_RUNS)})')


def reused_prompt_tokens(inputs, modality, size, index):
    """Prompt tokens of a reused Phase 1 request: COCO images by the image processor, CNN/DM texts are
    cut to exactly `size` tokens by their loader (checked against Phase 1's server counts in tests)."""
    import macro_tokens as T
    if modality == 'image':
        if inputs.coco_images is None:
            inputs.coco_images = sorted(C.COCO_IMAGES.glob('*.jpg'))
        files = inputs.coco_images
        if index + size > len(files):
            raise SystemExit(f'image input {index} x {size} runs past the {len(files)} COCO images')
        content = [{'type': 'image', 'path': str(files[index + i])} for i in range(size)]
        content.append({'type': 'text', 'text': 'Describe the image or images concisely.'})
        return T.prompt_tokens([{'role': 'user', 'content': content}])
    return T.prompt_tokens([{'role': 'user', 'content': ''}]) + size


# ---------------------------------------------------------------- make

def offered_rate(args, mix, capacity):
    """req/s of the trace: --rate, or --load x capacity (from --capacity or the node file)."""
    if args.load is None:
        rate = args.rate
    elif capacity is None and args.capacity is None:
        raise SystemExit('--load needs --nodes (to compute capacity) or --capacity')
    else:
        rate = args.load * (args.capacity if args.capacity is not None else capacity(mix))
    if not rate or rate <= 0:
        raise SystemExit('give --rate, or --load with --nodes or --capacity')
    return rate


def require_tpot(rows, no_tpot):
    """When --no-tpot is empty, fail fast if any row lacks tpot_slo_ms (e.g., missing TPOT in profile)."""
    if no_tpot:
        return
    missing = sorted({r['run'] for r in rows if not r.get('tpot_slo_ms')})
    if missing:
        raise SystemExit(f'--no-tpot "" requires tpot_slo_ms on every row, but blank for run(s): {", ".join(missing)}')


def make(args):
    mix_spec = MIXES.get(args.mix, args.mix)
    mix = tracegen.parse_mix(mix_spec)
    best, capacity = best_costs(args.nodes, list(mix)) if args.nodes else (None, None)
    best_ttft, best_tpot = tracegen.best_ttft_tpot(core.view_file(args.nodes)) if args.nodes else ({}, {})
    rate = offered_rate(args, mix, capacity)
    streams = {k: random.Random(f'{args.seed}:{v}') for k, v in tracegen.SEED_STREAMS.items()}
    azure = None
    if args.arrivals == 'azure':   # timing only, as tracegen.make does for --arrivals replay
        times, azure = azure_arrivals(args, rate)
        segments = None
    else:
        segments = tracegen.SHAPES[args.arrivals](rate, args.duration, args, streams['bursts'])
        times = tracegen.arrivals_from_shape(segments, streams['arrivals'])
    slo, ttft_slo = parse_slo(args.slo), parse_slo(args.ttft_slo)
    no_tpot = set(filter(None, args.no_tpot.split(',')))
    inputs = MacroInputs(args.seed, args.allow_reuse)
    wl, rows = streams['workloads'], []
    runs, weights = list(mix), list(mix.values())
    for t, burst in times:
        run = wl.choices(runs, weights=weights)[0]
        modality, size = core.RUNS[run]
        row = {'id': len(rows) + 1, 'arrival_s': f'{t:.3f}', 'run': run, 'modality': modality, 'size': size,
               **deadline_fields(run, slo_for(slo, run), slo_for(ttft_slo, run, '--ttft-slo'),
                                 best, best_ttft, best_tpot, args.tpot_slo, no_tpot),
               'burst': int(burst)}
        row['input'], row['cid'], row['prompt_tokens_est'] = inputs.take(run)
        rows.append(row)
    dialogue = None
    if args.fixed_sessions:
        from macro_mixed import overlay
        donors = {"image": "20", "text": COQA_RUN, "audio": COQA_RUN}
        rows, dialogue = overlay(args, rows, {m: slo_for(slo, r) for m, r in donors.items()},
                                {m: slo_for(ttft_slo, r) for m, r in donors.items()})
    elif args.reuse_ratio:
        rows, dialogue = overlay_conversations(args, rows, slo, ttft_slo)
    require_tpot(rows, no_tpot)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_trace(out, rows, extra=tracegen.DIALOGUE_FIELDS if dialogue is not None else ())
    params = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != 'func'}
    meta = {'params': params, 'mix': mix_spec, 'rate_req_s': rate,
            'capacity_req_s': args.capacity if args.capacity is not None else capacity(mix) if capacity else None,
            'segments': [[round(s, 3), round(e, 3), round(r, 5), b] for s, e, r, b in segments]
            if segments and len(segments) <= 2000 else None,
            'stats': stats(rows, args.duration), 'macro': macro_meta(out, args.allow_reuse)}
    if dialogue is not None:
        meta['macro'].update(dialogue)
    if azure is not None:
        meta['azure'] = azure
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    print_stats(out, meta['stats'])


def azure_arrivals(args, rate):
    """N = round(rate x duration) consecutive Azure arrivals from --azure-offset, shifted to 0 and
    scaled by one constant to fill --duration (tracegen.arrivals_from_replay), and what the sidecar
    records about them."""
    import statistics
    path = Path(args.azure_file)
    times = tracegen.arrivals_from_replay(path, 't_s', 's', rate, args.duration, args.azure_offset)
    with path.open(newline='', encoding='utf-8') as f:
        raw = sorted(float(r['t_s']) for r in csv.DictReader(f) if r.get('t_s'))
    n = round(rate * args.duration)
    window = raw[args.azure_offset:args.azure_offset + n + 1]
    span = window[-1] - window[0]
    t = [x for x, _ in times]
    gaps = [b - a for a, b in zip(t, t[1:])] + [args.duration - t[-1]]
    source = path.with_suffix('.json')
    return times, {'stream': '2023 Conversation', 'source_sha256': (json.loads(source.read_text())
                                                                     .get('source_sha256') if source.exists() else None),
                   'seconds_file': str(path), 'seconds_sha256': core.file_sha256(path), 'offset': args.azure_offset,
                   'requests': n, 'window_span_azure_s': span, 'time_scale': args.duration / span,
                   'interarrival_cv': statistics.pstdev(gaps) / statistics.fmean(gaps)}


def overlay_conversations(args, rows, slo, ttft_slo):
    """Complete 3-turn CoQA sessions (run 25) on single-turn CoQA rows (run 21), as
    tracegen.overlay_dialogues does for the team's datasets (which would pick nothing here: macro
    CoQA rows have modality 'coqa'). Deadlines and prompt sizes come from the pilot's cold turns
    measured on every node of --nodes. Returns (rows, sidecar fields)."""
    if not 0 < args.reuse_ratio <= 1:
        raise SystemExit('--reuse-ratio must be in (0, 1]')
    if not args.nodes or not args.reuse_profile or not args.manifest_dir:
        raise SystemExit('--reuse-ratio needs --nodes, --reuse-profile (the merged pilot) and --manifest-dir')
    from loaders.multiturn import load_manifest
    name, (run, modality) = core.DIALOGUE_DATASET
    manifest = Path(args.manifest_dir) / 'manifest.jsonl'
    dialogues = load_manifest(manifest)
    factor, ttft_factor = slo_for(slo, COQA_RUN), slo_for(ttft_slo, COQA_RUN, '--ttft-slo')
    cold = tracegen.measured_dialogue_slos(args.reuse_profile, args.output, core.load_nodes(args.nodes),
                                           {modality: factor}, {modality: ttft_factor}, args.tpot_slo)
    usable = [key for key in dialogues if key[0] == name and all((*key, t) in cold for t in range(3))]
    rows = [dict(r) for r in rows]
    eligible = [i for i, r in enumerate(rows) if r['run'] == COQA_RUN]
    sessions = min(len(usable), int(len(eligible) * args.reuse_ratio) // 3)
    chosen = sorted(random.Random(f'{args.seed}:dialogues').sample(eligible, sessions * 3))
    for k, (source, context) in enumerate(usable[:sessions]):
        for turn, position in enumerate(chosen[k * 3:k * 3 + 3]):
            m = cold[source, context, turn]
            rows[position].update(
                {key: m[key] for key in ('deadline_s', 'ttft_deadline_s', 'tpot_slo_ms')},
                run=run, modality=modality, size=m['prompt_tokens'], prompt_tokens_est=m['prompt_tokens'],
                input=turn, cid='', dataset=source, context_id=context, session_id=f'{source}:{context}',
                turn_id=turn, is_followup=int(turn > 0))
    dialogue_rows = [r for r in rows if r.get('dataset')]
    print(f'conversations: {sessions} sessions of 3 turns on {len(eligible)} CoQA rows '
          f'({len(usable)} stories usable on every node)')
    return rows, {'dialogue_requests': len(dialogue_rows),
                  'followups': sum(r['is_followup'] for r in dialogue_rows),
                  'dialogue_sessions': sessions, 'usable_stories': len(usable), 'reuse_ratio': args.reuse_ratio,
                  'manifest_dir': str(args.manifest_dir), 'manifest_sha256': core.file_sha256(manifest),
                  'reuse_profile': str(args.reuse_profile), 'pilot_sha256': core.file_sha256(args.reuse_profile),
                  'capabilities_sha256': core.file_sha256(Path(args.reuse_profile).with_name('capabilities.json'))}


def write_trace(out, rows, extra=()):
    with out.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=tracegen.FIELDS + MACRO_FIELDS + list(extra), extrasaction='raise')
        writer.writeheader()
        writer.writerows(rows)


def macro_meta(out, allow_reuse):
    """What a macro trace depends on: catalog and trace hashes, seed-block reuse, answer cap."""
    catalog = json.loads(C.CATALOG_META.read_text())
    return {'catalog_sha256': catalog['sha256'], 'trace_sha256': core.file_sha256(out),
            'allow_reuse': bool(allow_reuse), 'output_cap': C.OUTPUT_CAP}


def stats(rows, duration=None):
    """tracegen.stats plus counts per modality (all of them), run and family."""
    out = tracegen.stats(rows, duration)
    if 'per_modality' in out:
        for m in core.MODALITIES:
            if m not in out['per_modality'] and any(r['modality'] == m for r in rows):
                out['per_modality'][m] = sum(r['modality'] == m for r in rows)
        out['per_run'] = {run: n for run in dict.fromkeys(r['run'] for r in rows)
                          if (n := sum(r['run'] == run for r in rows))}
        out['per_family'] = {f: sum(core.FAMILY[r['modality']] == f for r in rows)
                             for f in dict.fromkeys(core.FAMILY.values())}
    if any(r.get('dataset') for r in rows):
        out['dialogue_requests'] = sum(bool(r.get('dataset')) for r in rows)
        out['followups'] = sum(int(r.get('is_followup') or 0) for r in rows)
    return out


def print_stats(path, s):
    tracegen.print_stats(path, s)
    if s.get('per_run'):
        print('  per run ' + ', '.join(f'{r} {n}' for r, n in s['per_run'].items())
              + '; per family ' + ', '.join(f'{f} {n}' for f, n in s['per_family'].items()))
    if s.get('dialogue_requests'):
        print(f"  conversations: {s['dialogue_requests']} turns, {s['followups']} follow-ups")


def describe(args):
    for path in args.traces:
        with open(path, newline='', encoding='utf-8') as f:
            print_stats(path, stats(list(csv.DictReader(f))))


# ---------------------------------------------------------------- bridge (Phase 2 traces, real prompts)

def parse_map(text):
    """'00=22,01=21' -> {'00': '22', '01': '21'} (Phase 2 run -> macro run)."""
    out = {}
    for part in filter(None, text.split(',')):
        src, _, dst = part.partition('=')
        if src not in core.RUNS or dst not in core.RUNS:
            raise SystemExit(f'bad --map entry {part!r}: use <run id>=<run id>')
        out[src] = dst
    return out


def bridge(args):
    """A Phase 2 trace with real requests: same arrival times, burst flags and order; mapped runs
    swapped for catalog requests; deadlines recomputed with Phase 2's factor of the original modality."""
    source = Path(args.source)
    with source.open(newline='', encoding='utf-8') as f:
        src_rows = list(csv.DictReader(f))
    src_meta = json.loads(source.with_suffix('.json').read_text()) if source.with_suffix('.json').exists() else {}
    src_params = src_meta.get('params', {})
    seed = args.seed if args.seed is not None else int(src_params.get('seed', 1))
    mapping = parse_map(args.map)
    runs = [mapping.get(r['run'], r['run']) for r in src_rows]
    best, capacity = best_costs(args.nodes, sorted(set(runs)))
    best_ttft, best_tpot = tracegen.best_ttft_tpot(core.view_file(args.nodes))
    no_tpot = set(filter(None, args.no_tpot.split(',')))
    inputs = MacroInputs(seed, args.allow_reuse)
    rows = []
    for q, run in zip(src_rows, runs):
        modality, size = core.RUNS[run]
        factor = C.BRIDGE_SLO[q['modality']]   # Phase 2's factor of the original request
        row = {'id': q['id'], 'arrival_s': q['arrival_s'], 'run': run, 'modality': modality, 'size': size,
               **deadline_fields(run, factor, factor, best, best_ttft, best_tpot, args.tpot_slo, no_tpot),
               'burst': q.get('burst', 0), 'source_run': q['run']}
        if run in core.MACRO_RUNS:
            row['input'], row['cid'], row['prompt_tokens_est'] = inputs.take(run)
        else:   # unmapped runs (05-08) keep Phase 2's exact request
            row['input'], row['cid'], row['prompt_tokens_est'] = q['input'], '', ''
        rows.append(row)
    require_tpot(rows, no_tpot)
    out = Path(args.out or C.MACRO_TRACES / 'bridge' / f'bridge-{source.stem}.csv')
    out.parent.mkdir(parents=True, exist_ok=True)
    write_trace(out, rows, extra=['source_run'])
    mix = {r: runs.count(r) / len(runs) for r in sorted(set(runs))}
    duration = float(src_params.get('duration') or float(src_rows[-1]['arrival_s']))
    params = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != 'func'}
    params.update(seed=seed, duration=duration, arrivals=src_params.get('arrivals', ''),
                  load=src_params.get('load'), mix='bridge', slo='bridge (Phase 2 factors)')
    meta = {'params': params, 'mix': mix, 'source_trace': str(source), 'source_sha256': core.file_sha256(source),
            'map': mapping, 'rate_req_s': len(rows) / duration, 'capacity_req_s': capacity(mix),
            'load_vs_new_mix': len(rows) / duration / capacity(mix),   # the bridged trace's load on the new requests
            'segments': src_meta.get('segments'), 'stats': stats(rows, duration),
            'macro': macro_meta(out, args.allow_reuse)}
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    print_stats(out, meta['stats'])
    print(f'  bridged from {source} (load {params["load"]} of Phase 2 capacity) = load '
          f'{meta["load_vs_new_mix"]:.2f} of this node file\'s capacity for the bridged mix')


# ---------------------------------------------------------------- capacity

SHORT = {'chat': 'chat', 'text': 'txt', 'image': 'img', 'audio': 'aud', 'vqa': 'vqa', 'coqa': 'coqa',
         'sharegpt': 'sgpt-'}


def print_model(nodes, costs, gains, mix):
    """Predicted alone time per node and run of the mix, and the cluster capacity; returns the capacity."""
    runs = list(mix)
    head = [SHORT[core.RUNS[r][0]] + ('' if core.RUNS[r][0] in ('chat', 'vqa', 'coqa') else str(core.RUNS[r][1]))
            for r in runs]
    print('predicted service time when alone, s:')
    print(f'  {"node":<16}' + ''.join(f'{h:>9}' for h in head) + f'{"gain":>7}{"cap req/s":>11}')
    total = 0.0
    for n in nodes:
        cap = gains[n] / sum(p * costs[n][r] for r, p in mix.items())
        total += cap
        print(f'  {n:<16}' + ''.join(f'{costs[n][r]:>9.1f}' for r in runs) + f'{gains[n]:>7.2f}{cap:>11.3f}')
    print(f'  cluster capacity for this mix ≈ {total:.3f} req/s; gain = slot_gain')
    return total


def capacity(args):
    raw = json.loads(Path(args.nodes).read_text())
    missing = [
        (name, Path(core.benchmark.RESULTS_DIR) / folder)
        for name, cfg in raw.items()
        for folder in (cfg.get('profiles') or ([cfg['profile']] if cfg.get('profile') else []))
        if not (Path(core.benchmark.RESULTS_DIR) / folder).is_dir()
    ]
    if missing:
        raise SystemExit('missing profile folder(s):\n  '
                         + '\n  '.join(f'{n}: {p}' for n, p in missing))
    nodes = core.load_nodes(args.nodes)
    mix = tracegen.parse_mix(MIXES.get(args.mix, args.mix))
    costs, _estimated, gains = core.node_model(nodes, list(mix))
    print_model(nodes, costs, gains, mix)


# ---------------------------------------------------------------- CLI

def add_request_flags(p):
    """TPOT and catalog flags shared by `make` and `bridge`."""
    p.add_argument('--tpot-slo', type=float, default=tracegen.TPOT_SLO_DEFAULT,
                   help=f'TPOT target, x the fastest solo time per output token (default {tracegen.TPOT_SLO_DEFAULT:g})')
    p.add_argument('--no-tpot', default=','.join(C.NO_TPOT_RUNS),
                   help=f'runs with no TPOT target (answers too short), comma-separated (default {",".join(C.NO_TPOT_RUNS)})')
    p.add_argument('--allow-reuse', action='store_true',
                   help='allow a seed beyond the catalog\'s disjoint seed blocks (reuses a block)')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('make', help='write one trace (CSV + JSON)')
    p.add_argument('--arrivals', choices=[*tracegen.SHAPES, 'azure'], default='poisson',
                   help='azure: consecutive arrivals of the Azure 2023 Conversation trace (macro_azure.py)')
    p.add_argument('--rate', type=float, help='mean arrivals per second (base rate for step and ramp)')
    p.add_argument('--load', type=float, help='rate as a fraction of cluster capacity for this mix')
    p.add_argument('--capacity', type=float, help='cluster capacity in req/s (else computed from --nodes)')
    p.add_argument('--nodes', help='node file: capacity for --load, and absolute deadlines')
    p.add_argument('--duration', type=float, default=C.DURATION_S, help=f'seconds of arrivals (default {C.DURATION_S})')
    p.add_argument('--seed', type=int, default=1, help='also selects the catalog seed block')
    p.add_argument('--mix', default='macro', help=f'one of {", ".join(MIXES)}, or run ids, e.g. 20=50,21=50')
    p.add_argument('--slo', default='macro', help=f'deadline factor per run id or modality (default macro = {C.SLO_MACRO})')
    p.add_argument('--ttft-slo', default='macro', help='TTFT deadline factors, same form (default macro)')
    add_request_flags(p)
    g = p.add_argument_group('onoff (bursty)')
    g.add_argument('--burst-factor', type=float, default=C.ONOFF['burst_factor'])
    g.add_argument('--burst-fraction', type=float, default=C.ONOFF['burst_fraction'])
    g.add_argument('--burst-length', type=float, default=C.ONOFF['burst_length'])
    g = p.add_argument_group('step (flash crowd)')
    g.add_argument('--step-at', type=float, default=300.0)
    g.add_argument('--step-length', type=float, default=120.0)
    g.add_argument('--step-factor', type=float, default=3.0)
    g = p.add_argument_group('ramp')
    g.add_argument('--ramp-from', type=float, default=0.3)
    g.add_argument('--ramp-to', type=float, default=1.2)
    g = p.add_argument_group('azure (Azure LLM Inference Trace 2023, Preble-style)')
    g.add_argument('--azure-file', default=str(C.AZURE_SECONDS), help='seconds file of `macro_azure.py convert`')
    g.add_argument('--azure-offset', type=int, default=C.AZURE_OFFSET, help="first arrival used (Preble's 200)")
    g = p.add_argument_group('conversations (CoQA, run 25)')
    mode = g.add_mutually_exclusive_group()
    mode.add_argument('--fixed-sessions', action='store_true', help='five complete sessions per team dataset')
    mode.add_argument('--reuse-ratio', type=float, default=0.0,
                   help='share of the CoQA rows (run 21) that become 3-turn conversation turns (default 0 = off)')
    g.add_argument('--reuse-profile', help='merged pilot.csv (macro_pilot.py merge); needed when --reuse-ratio > 0')
    g.add_argument('--manifest-dir', help='folder of manifest.jsonl (e.g. dataset/reuse-coqa)')
    g.add_argument('--output', choices=('natural', 'fixed'), default='natural',
                   help="the pilot's output mode to read (as main.py run --output)")
    p.add_argument('--out', required=True, help='trace file, e.g. traces/macro/s1-poisson-load0.8-s1.csv')
    p.set_defaults(func=make)
    p = sub.add_parser('bridge', help='Phase 2 trace with real requests (same arrivals, mapped runs)')
    p.add_argument('--from', dest='source', required=True, help='Phase 2 trace CSV (its JSON is read too)')
    p.add_argument('--nodes', required=True, help='node file for deadlines (results/macro/nodes-bridge.json)')
    p.add_argument('--map', default=C.BRIDGE_MAP, help=f'Phase 2 run -> macro run (default {C.BRIDGE_MAP})')
    p.add_argument('--seed', type=int, help="catalog seed block (default: the source trace's seed)")
    add_request_flags(p)
    p.add_argument('--out', help='default traces/macro/bridge/bridge-<source>.csv')
    p.set_defaults(func=bridge)
    p = sub.add_parser('capacity', help='predicted per-node costs and cluster capacity for a mix')
    p.add_argument('--nodes', required=True)
    p.add_argument('--mix', default='macro')
    p.set_defaults(func=capacity)
    p = sub.add_parser('describe', help='size, mix and burstiness of traces')
    p.add_argument('traces', nargs='+')
    p.set_defaults(func=describe)
    args = parser.parse_args(argv)
    with core.active():
        args.func(args)


if __name__ == '__main__':
    main()
