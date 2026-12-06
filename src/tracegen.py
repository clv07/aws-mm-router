#!/usr/bin/env python3
"""Phase 2 traffic generator: traces for main.py with steady, bursty, step, ramp or replayed
arrivals, named workload mixes, and per-request deadlines.

  python src/tracegen.py make --arrivals poisson --load 0.9 --nodes nodes.json --mix default --seed 1
  python src/tracegen.py make --arrivals onoff --rate 0.13 --burst-factor 3 --burst-fraction 0.2 --mix image-heavy
  python src/tracegen.py make --arrivals replay --replay times.csv --replay-column timestamp --rate 0.13
  python src/tracegen.py describe traces/phase2/*.csv
  python src/tracegen.py phase1 --rate 0.089 --seed 1 --out traces/cluster-load60.csv   # routing benchmarks' traces

A trace is a CSV that `main.py run` replays unchanged (it reads id, arrival_s, run, modality,
size and input, and ignores the other columns), plus a JSON file next to it with every parameter
and summary statistics, so each result can be traced back to how its traffic was made.

Comparability. Every arrival process is a time-rescaling of the same unit-rate Poisson stream,
and workloads are drawn from a separate random stream in arrival order. So with one seed:
- request k has the same workload and input in every trace (steady, bursty, any load);
- traces differ only in when requests arrive.
Rates are mean rates over the whole trace for poisson and onoff (bursty traces are rescaled so
their mean matches exactly); for step and ramp they are the base rate the shape is applied to.

Deadlines (with --nodes), each per workload from the nodes' Phase 1 profiles:
  deadline_s       --slo factor x the fastest solo end-to-end time
  ttft_deadline_s  --ttft-slo factor x the fastest solo TTFT (first token, counted from arrival)
  tpot_slo_ms      --tpot-slo x the fastest solo time per output token
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
from pathlib import Path
import random
import statistics

from benchmark import RUNS
from loaders.multiturn import MANIFEST, REUSE_RUNS, load_manifest
from profile_reuse import REUSE_CSV, load_reuse_profile
from router.router import load_nodes, node_model, profile_rows

TRACES_DIR = Path("traces")

MIXES = {   # percent per modality; sizes share their modality's weight equally
    'default':      'chat=50,text=20,image=15,audio=15',   # the routing benchmarks' mix
    'uniform':      'chat=25,text=25,image=25,audio=25',
    'chat-heavy':   'chat=80,text=10,image=5,audio=5',
    'text-heavy':   'chat=20,text=60,image=10,audio=10',
    'image-heavy':  'chat=20,text=10,image=60,audio=10',
    'audio-heavy':  'chat=20,text=10,image=10,audio=60',
}
DEFAULT_MIX = MIXES['default']   # also main.py capacity's default
SLO_DEFAULT = 'chat=3,text=4,image=4,audio=4'   # deadline = factor x fastest solo time of that workload
TTFT_SLO_DEFAULT = SLO_DEFAULT   # TTFT deadline = factor x fastest solo TTFT of that workload
TPOT_SLO_DEFAULT = 3.0           # TPOT target = factor x fastest solo time per output token of that workload
FIELDS = ['id', 'arrival_s', 'run', 'modality', 'size', 'input', 'slo_factor', 'deadline_s',
          'ttft_deadline_s', 'tpot_slo_ms', 'burst']
DIALOGUE_FIELDS = ['dataset', 'context_id', 'session_id', 'turn_id', 'is_followup']   # only with --manifest-dir
SEED_STREAMS = {'arrivals': 0, 'workloads': 1, 'bursts': 2, 'reuse': 3}   # independent random streams per seed


def parse_mix(text):
    """'chat=50,text=20,...' -> probability per run id; a key is a modality (its sizes share the weight) or a run id."""
    weights = {}
    for part in text.split(','):
        key, _, weight = part.partition('=')
        key = key.strip()
        runs = [key] if key in RUNS else [r for r, (m, _) in RUNS.items() if m == key]
        if not runs or not weight:
            raise SystemExit(f'bad --mix entry {part!r}: use <modality>=<weight> '
                             f'(chat, text, image, audio) or <run id>=<weight> (00-08)')
        for r in runs:
            weights[r] = weights.get(r, 0) + float(weight) / len(runs)
    total = sum(weights.values())
    return {r: w / total for r, w in sorted(weights.items())}


# ---------------------------------------------------------------- rate shapes
# A shape is a list of (start_s, end_s, rate) segments covering [0, duration], plus a flag per
# segment saying whether it is a burst. Arrivals are the unit-rate stream mapped through the
# inverse of the cumulative rate.

def poisson_shape(rate, duration, _args, _rng):
    return [(0.0, duration, rate, False)]


def onoff_shape(rate, duration, args, rng):
    """Two-state bursty process: exponential on (burst) and off periods. During a burst the rate is
    burst_factor x the mean; between bursts it is lower, so the mean stays `rate`."""
    p, b = args.burst_fraction, args.burst_factor
    if not 0 < p < 1 or b <= 1 or p * b >= 1:
        raise SystemExit('onoff needs 0 < --burst-fraction < 1, --burst-factor > 1 and '
                         'burst-fraction x burst-factor < 1 (the rate between bursts must stay >= 0)')
    on_mean = args.burst_length
    off_mean = on_mean * (1 - p) / p
    hi, lo = b * rate, rate * (1 - p * b) / (1 - p)
    segments, t, on = [], 0.0, rng.random() < p
    while t < duration:
        length = rng.expovariate(1 / (on_mean if on else off_mean))
        end = min(duration, t + length)
        segments.append((t, end, hi if on else lo, on))
        t, on = end, not on
    # Rescale so this trace's mean rate is exactly `rate` (bursty and steady then carry the same load).
    total = sum((e - s) * r for s, e, r, _ in segments)
    scale = rate * duration / total if total else 1.0
    return [(s, e, r * scale, on) for s, e, r, on in segments]


def step_shape(rate, duration, args, _rng):
    """Flash crowd: `rate`, then step_factor x rate for step_length seconds from step_at."""
    start, end = args.step_at, min(duration, args.step_at + args.step_length)
    parts = [(0.0, start, rate, False), (start, end, rate * args.step_factor, True),
             (end, duration, rate, False)]
    return [p for p in parts if p[1] > p[0]]


def ramp_shape(rate, duration, args, _rng):
    """Load that rises (or falls) linearly from ramp_from x rate to ramp_to x rate, in 1 s steps."""
    steps = max(1, int(math.ceil(duration)))
    width = duration / steps
    return [(i * width, (i + 1) * width,
             rate * (args.ramp_from + (args.ramp_to - args.ramp_from) * (i + 0.5) / steps), False)
            for i in range(steps)]


SHAPES = {'poisson': poisson_shape, 'onoff': onoff_shape, 'step': step_shape, 'ramp': ramp_shape}


def arrivals_from_shape(segments, rng):
    """Arrival times of an inhomogeneous Poisson process with the given piecewise-constant rate."""
    starts, cum, total = [], [], 0.0
    for s, e, r, _ in segments:
        starts.append(total)
        total += (e - s) * r
        cum.append(total)
    times, unit = [], 0.0
    while True:
        unit += rng.expovariate(1.0)
        if unit > total:
            return times
        i = bisect.bisect_left(cum, unit)
        s, e, r, burst = segments[i]
        times.append((s + (unit - starts[i]) / r if r else s, burst))


def arrivals_from_replay(path, column, unit, rate, duration, offset):
    """Arrival times from a real trace: rate x duration consecutive arrivals, starting at the
    `offset`-th, shifted to start at 0 and stretched or squeezed to fill `duration`. Keeps the real
    trace's burstiness and ordering at the mean rate our cluster can take (a real service is
    usually far busier). Different offsets give different windows of the same trace."""
    factor = {'s': 1.0, 'ms': 1e-3, 'us': 1e-6}[unit]
    with open(path, newline='', encoding='utf-8') as f:
        raw = sorted(float(r[column]) * factor for r in csv.DictReader(f) if r.get(column))
    count = round(rate * duration)
    window = raw[offset:offset + count + 1]   # one extra arrival marks where the window ends
    if len(window) < count + 1:
        raise SystemExit(f'{path}: {len(raw)} arrivals in column {column!r}; need {offset + count + 1} '
                         f'for --rate {rate:g} over {duration:g} s from --replay-offset {offset}')
    scale = duration / (window[-1] - window[0])
    return [((t - window[0]) * scale, False) for t in window[:-1]]


# ---------------------------------------------------------------- trace

def best_costs(nodes_path):
    """Fastest solo time of every workload on any node, and the cluster's capacity per mix."""
    nodes = load_nodes(nodes_path)
    costs, _estimated, gains = node_model(nodes)
    best = {run: min(costs[n][run] for n in nodes) for run in RUNS}

    def capacity(mix):
        return sum(gains[n] / sum(p * costs[n][r] for r, p in mix.items()) for n in nodes)
    return best, capacity


def best_ttft_tpot(nodes_path):
    """Fastest solo TTFT (s) and time per output token (ms) of every workload on any node, from the
    Phase 1 profiles' concurrency-1 summaries (natural output preferred, as in router.profile_costs)."""
    ttft, tpot = {}, {}
    for cfg in load_nodes(nodes_path).values():
        rows = {}
        for r in profile_rows(cfg['profile'], 'summary.csv', 'summary_v2.csv'):
            if r.get('concurrency') == '1' and r['failed'] == '0':
                if r.get('output_mode', 'natural') == 'natural' or r['run'] not in rows:
                    rows[r['run']] = r
        for run, r in rows.items():
            if r.get('ttft_s'):
                ttft[run] = min(ttft.get(run, math.inf), float(r['ttft_s']))
            if r.get('decode_tok_s') and float(r['decode_tok_s']) > 0:
                tpot[run] = min(tpot.get(run, math.inf), 1000 / float(r['decode_tok_s']))
    return ttft, tpot


def parse_slo(text):
    slo = {}
    for part in text.split(','):
        key, _, value = part.partition('=')
        if key.strip() not in ('chat', 'text', 'image', 'audio') or not value:
            raise SystemExit(f'bad --slo entry {part!r}: use <modality>=<factor>')
        slo[key.strip()] = float(value)
    return slo


def reuse_overlay(rows: list[dict], args: argparse.Namespace, slo: dict, ttft_slo: dict,
                  rng: random.Random) -> dict:
    """Turn about --reuse-ratio of the non-chat rows into dialogue turns; returns the realized proportions."""
    # deadlines: fastest cold times in the reuse profile per (run, turn), client e2e and TTFT as in Phase 1
    best = {}
    for (_, run, turn), p in load_reuse_profile(REUSE_CSV).items():
        if None in (p['e2e_s'], p['ttft_s'], p['tpot_s']):
            continue
        b = best.setdefault((run, turn), {'e2e': math.inf, 'ttft': math.inf, 'tpot': math.inf})
        b['e2e'] = min(b['e2e'], p['e2e_s'])
        b['ttft'] = min(b['ttft'], p['ttft_s'])
        b['tpot'] = min(b['tpot'], p['tpot_s'])

    # dialogues: unused ones per modality, in a seeded order
    pool = {m: [] for m, _ in REUSE_RUNS.values()}
    for _, d in sorted(load_manifest(args.manifest_dir).items()):
        pool[d['modality']].append(d)
    for m in pool:
        rng.shuffle(pool[m])

    # sessions: a selected row continues the session that has been ready longest, else opens a new one
    sessions, ready = [], {m: [] for m in pool}
    per_modality = {m: {'non_chat_rows': 0, 'reuse_rows': 0, 'followups': 0, 'unfilled': 0} for m in pool}
    for row in rows:
        m = row['modality']
        if m == 'chat':
            continue
        count = per_modality[m]
        count['non_chat_rows'] += 1
        if rng.random() >= args.reuse_ratio:   # one draw per non-chat row, whatever the pool holds
            continue
        t = float(row['arrival_s'])
        waiting = [s for s in ready[m] if s['ready_s'] <= t]
        if waiting:
            s = min(waiting, key=lambda s: s['ready_s'])
        elif pool[m]:
            s = {'dialogue': pool[m].pop(), 'turn': 0, 'session_id': len(sessions) + 1}
            sessions.append(s)
            ready[m].append(s)
        else:
            count['unfilled'] += 1   # no dialogue turn fits here; the row stays an ordinary request
            continue
        d, turn = s['dialogue'], s['turn']
        target = best.get((d['run'], turn))
        if target is None:
            raise SystemExit(f'{REUSE_CSV}: no cold rows for run {d["run"]} turn {turn} '
                             f'(needed by {d["context_id"]})')
        row.update({'run': d['run'], 'size': '', 'input': '',
                    'deadline_s': f'{slo[m] * target["e2e"]:.1f}',
                    'ttft_deadline_s': f'{ttft_slo[m] * target["ttft"]:.2f}',
                    'tpot_slo_ms': f'{args.tpot_slo * target["tpot"] * 1000:.1f}',
                    'dataset': d['dataset'], 'context_id': d['context_id'], 'session_id': s['session_id'],
                    'turn_id': turn, 'is_followup': int(turn > 0)})
        count['reuse_rows'] += 1
        count['followups'] += int(turn > 0)
        s['turn'] += 1
        s['ready_s'] = t + float(row['deadline_s'])   # the next turn waits out this turn's deadline
        if s['turn'] == len(d['turns']):
            ready[m].remove(s)

    # proportions
    totals = {k: sum(c[k] for c in per_modality.values()) for k in next(iter(per_modality.values()))}
    reuse_rows = totals['reuse_rows']
    return {**totals, 'sessions': len(sessions),
            'reuse_workload_ratio': reuse_rows / totals['non_chat_rows'] if totals['non_chat_rows'] else None,
            'realized_followup_ratio': totals['followups'] / reuse_rows if reuse_rows else None,
            'per_modality': per_modality}


def make(args):
    mix_spec = MIXES.get(args.mix, args.mix)
    mix = parse_mix(mix_spec)
    best, capacity = best_costs(args.nodes) if args.nodes else (None, None)
    best_ttft, best_tpot = best_ttft_tpot(args.nodes) if args.nodes else ({}, {})
    if args.load is not None:
        if capacity is None and args.capacity is None:
            raise SystemExit('--load needs --nodes (to compute capacity) or --capacity')
        cap = args.capacity if args.capacity is not None else capacity(mix)
        rate = args.load * cap
    else:
        rate = args.rate
    if not rate or rate <= 0:
        raise SystemExit('give --rate, or --load with --nodes or --capacity')

    streams = {k: random.Random(f'{args.seed}:{v}') for k, v in SEED_STREAMS.items()}
    if args.arrivals == 'replay':
        if not args.replay:
            raise SystemExit('--arrivals replay needs --replay <csv>')
        times = arrivals_from_replay(args.replay, args.replay_column, args.replay_unit, rate,
                                     args.duration, args.replay_offset)
        segments = None
    else:
        segments = SHAPES[args.arrivals](rate, args.duration, args, streams['bursts'])
        times = arrivals_from_shape(segments, streams['arrivals'])

    slo, ttft_slo = parse_slo(args.slo), parse_slo(args.ttft_slo)
    wl, used, rows = streams['workloads'], {}, []
    runs, weights = list(mix), list(mix.values())
    for t, burst in times:
        run = wl.choices(runs, weights=weights)[0]
        modality, size = RUNS[run]
        used[modality] = used.get(modality, 0) + 1   # a new input per request; input 0 = warm-up
        factor = slo[modality]
        rows.append({'id': len(rows) + 1, 'arrival_s': f'{t:.3f}', 'run': run, 'modality': modality,
                     'size': size, 'input': used[modality], 'slo_factor': f'{factor:g}',
                     'deadline_s': f'{factor * best[run]:.1f}' if best else '',
                     'ttft_deadline_s': f'{ttft_slo[modality] * best_ttft[run]:.2f}' if run in best_ttft else '',
                     'tpot_slo_ms': f'{args.tpot_slo * best_tpot[run]:.1f}' if run in best_tpot else '',
                     'burst': int(burst)})
    reuse = (reuse_overlay(rows, args, slo, ttft_slo, streams['reuse'])
             if args.manifest_dir else None)

    name = args.out or TRACES_DIR / 'phase2' / default_name(args, rate)
    out = Path(name)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS + (DIALOGUE_FIELDS if reuse else []))
        writer.writeheader()
        writer.writerows(rows)
    params = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != 'func'}
    meta = {'params': params, 'mix': mix_spec, 'rate_req_s': rate,
            'capacity_req_s': (args.capacity if args.capacity is not None
                               else capacity(mix) if capacity else None),
            'segments': [[round(s, 3), round(e, 3), round(r, 5), b] for s, e, r, b in segments]
            if segments and len(segments) <= 2000 else None,
            'stats': stats(rows, args.duration)}
    if reuse:
        meta['reuse'] = reuse
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    print_stats(out, meta['stats'])


def default_name(args, rate):
    parts = [args.arrivals, args.mix if args.mix in MIXES else 'custom',
             f'load{args.load:g}' if args.load is not None else f'rate{rate:.3g}',
             f'dur{args.duration:g}', f'seed{args.seed}']
    if args.manifest_dir:
        parts.append(f'reuse{args.reuse_ratio:g}')
    return '-'.join(parts) + '.csv'


# ---------------------------------------------------------------- phase1 (routing benchmarks)
# The generator that made traces/cluster-load60.csv and cluster-load90.csv, moved here unchanged
# from loadgen.py (since split into router.py and main.py) so those traces stay reproducible.
# New traces should use `make`.

TRACE_FIELDS = ["id", "arrival_s", "run", "modality", "size", "input"]


def make_trace(args):
    mix = parse_mix(args.mix)
    rng = random.Random(args.seed)
    rows, t, used = [], 0.0, {}
    while True:
        # Poisson arrivals. Two draws per request, so the same seed at another --rate gives the
        # same requests in the same order, with every gap scaled by the rate ratio.
        t += rng.expovariate(args.rate)
        run = rng.choices(list(mix), weights=list(mix.values()))[0]
        if t > args.duration:
            break
        modality, size = RUNS[run]
        used[modality] = used.get(modality, 0) + 1   # a new input per request; input 0 = warm-up
        rows.append({'id': len(rows) + 1, 'arrival_s': f'{t:.3f}', 'run': run,
                     'modality': modality, 'size': size, 'input': used[modality]})
    out = Path(args.out or TRACES_DIR / f'rate{args.rate:g}-dur{args.duration:g}-seed{args.seed}.csv')
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=TRACE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    counts = {m: sum(r['modality'] == m for r in rows) for m in ('chat', 'text', 'image', 'audio')}
    print(f'wrote {out}: {len(rows)} requests over {args.duration:g} s '
          f'({len(rows) / args.duration:.3f} req/s), {counts}')


# ---------------------------------------------------------------- describe

def stats(rows, duration=None):
    """Summary of a trace: size, mix, mean rate, burstiness."""
    t = [float(r['arrival_s']) for r in rows]
    if len(t) < 2:
        return {'requests': len(t)}
    span = duration or t[-1]
    gaps = [b - a for a, b in zip([0.0] + t[:-1], t)]
    mean_gap = statistics.fmean(gaps)
    window = 60.0   # peak load over any 60 s window, relative to the mean
    peak = max(bisect.bisect_right(t, x + window) - i for i, x in enumerate(t))
    counts = {m: sum(r['modality'] == m for r in rows) for m in ('chat', 'text', 'image', 'audio')}
    in_burst = sum(int(r.get('burst') or 0) for r in rows)
    return {'requests': len(t), 'span_s': round(span, 1), 'mean_req_s': round(len(t) / span, 4),
            'interarrival_cv': round(statistics.pstdev(gaps) / mean_gap, 2),   # 1 = Poisson, >1 = bursty
            'peak_60s_vs_mean': round(peak / (window * len(t) / span), 2),
            'requests_in_bursts': in_burst, 'per_modality': counts}


def print_stats(path, s):
    print(f'{path}: {s["requests"]} requests', end='')
    if 'mean_req_s' in s:
        mods = ', '.join(f'{m} {n}' for m, n in s['per_modality'].items())
        print(f' over {s["span_s"]} s, mean {s["mean_req_s"]} req/s, interarrival CV '
              f'{s["interarrival_cv"]}, peak 60 s load {s["peak_60s_vs_mean"]}x mean, '
              f'{s["requests_in_bursts"]} in bursts; {mods}')
    else:
        print()


def describe(args):
    for path in args.traces:
        with open(path, newline='', encoding='utf-8') as f:
            print_stats(path, stats(list(csv.DictReader(f))))


def plot(args):
    """Arrivals per time bin for each trace, one panel per trace, bursts shaded."""
    import matplotlib
    import matplotlib.ticker
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    traces = []
    for path in args.traces:
        with open(path, newline='', encoding='utf-8') as f:
            traces.append((Path(path), list(csv.DictReader(f))))
    span = max(float(r['arrival_s']) for _, rows in traces for r in rows)
    bins = [i * args.bin for i in range(int(span // args.bin) + 2)]
    fig, axes = plt.subplots(len(traces), 1, figsize=(6.5, 1.25 * len(traces)), sharex=True, sharey=True,
                             squeeze=False, gridspec_kw={'hspace': 0.55})
    if args.labels and len(args.labels) != len(traces):
        raise SystemExit('--labels needs one label per trace')
    for i, (ax, (path, rows)) in enumerate(zip(axes[:, 0], traces)):
        times = [float(r['arrival_s']) for r in rows]
        bursts = [float(r['arrival_s']) for r in rows if r.get('burst') == '1']
        meta = path.with_suffix('.json')
        segments = json.loads(meta.read_text()).get('segments') if meta.exists() else None
        for s, e, _r, on in segments or []:
            if on:
                ax.axvspan(s, e, color='#eb6834', alpha=0.12, linewidth=0)
        ax.hist(times, bins=bins, color='#2a78d6', edgecolor='white', linewidth=0.6)
        if bursts and not segments:
            ax.hist(bursts, bins=bins, color='#eb6834', edgecolor='white', linewidth=0.6)
        st = stats(rows)
        label = args.labels[i] if args.labels else path.stem
        ax.set_title(f'{label}  ({st["requests"]} requests, interarrival CV {st.get("interarrival_cv", "-")})',
                     loc='left', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3, integer=True))
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.yaxis.grid(True, color='#e6e5e1', linewidth=0.5)
        ax.set_axisbelow(True)
    axes[-1, 0].set_xlabel('time (s)', fontsize=7)
    fig.text(0.04, 0.5, f'arrivals per {args.bin:g} s', rotation=90, va='center', fontsize=7)
    fig.savefig(args.out, dpi=200, bbox_inches='tight')
    print('wrote', args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('make', help='write one trace (CSV + JSON)')
    p.add_argument('--arrivals', choices=[*SHAPES, 'replay'], default='poisson')
    p.add_argument('--rate', type=float, help='mean arrivals per second (base rate for step and ramp)')
    p.add_argument('--load', type=float, help='rate as a fraction of cluster capacity for this mix')
    p.add_argument('--capacity', type=float, help='cluster capacity in req/s (else computed from --nodes)')
    p.add_argument('--nodes', help='nodes.json: capacity for --load, and absolute deadlines')
    p.add_argument('--duration', type=float, default=900, help='seconds of arrivals (default 900)')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--mix', default='default', help=f'one of {", ".join(MIXES)}, or chat=..,text=.. / run ids')
    p.add_argument('--slo', default=SLO_DEFAULT, help=f'deadline factor per modality (default {SLO_DEFAULT})')
    p.add_argument('--ttft-slo', default=TTFT_SLO_DEFAULT,
                   help=f'TTFT deadline factor per modality, x the fastest solo TTFT (default {TTFT_SLO_DEFAULT})')
    p.add_argument('--tpot-slo', type=float, default=TPOT_SLO_DEFAULT,
                   help=f'TPOT target, x the fastest solo time per output token (default {TPOT_SLO_DEFAULT:g})')
    g = p.add_argument_group('onoff (bursty)')
    g.add_argument('--burst-factor', type=float, default=3.0, help='rate in a burst / mean rate (default 3)')
    g.add_argument('--burst-fraction', type=float, default=0.2, help='share of time in bursts (default 0.2)')
    g.add_argument('--burst-length', type=float, default=60.0, help='mean burst length, s (default 60)')
    g = p.add_argument_group('step (flash crowd)')
    g.add_argument('--step-at', type=float, default=300.0)
    g.add_argument('--step-length', type=float, default=120.0)
    g.add_argument('--step-factor', type=float, default=3.0)
    g = p.add_argument_group('ramp')
    g.add_argument('--ramp-from', type=float, default=0.3, help='start, as a multiple of --rate')
    g.add_argument('--ramp-to', type=float, default=1.2, help='end, as a multiple of --rate')
    g = p.add_argument_group('replay (arrival times from a real trace)')
    g.add_argument('--replay', help='CSV with one arrival time per row')
    g.add_argument('--replay-column', default='timestamp')
    g.add_argument('--replay-unit', choices=['s', 'ms', 'us'], default='s')
    g.add_argument('--replay-offset', type=int, default=0, help='first arrival to use (pick another window)')
    g = p.add_argument_group('dialogue turns (resident KV reuse)')
    g.add_argument('--manifest-dir', help=f'folder with {MANIFEST}: makes about --reuse-ratio of non-chat requests '
                                         f'its dialogue turns, with deadlines from {REUSE_CSV}')
    g.add_argument('--reuse-ratio', type=float, default=0.5,
                   help='share of non-chat requests made dialogue turns (default 0.5)')
    p.add_argument('--out', help='trace file (default traces/phase2/<arrivals>-<mix>-<load>-<dur>-<seed>.csv)')
    p.set_defaults(func=make)
    p = sub.add_parser('phase1', help='steady Poisson trace exactly as the routing benchmarks made them')
    p.add_argument('--rate', type=float, required=True, help='mean arrivals per second')
    p.add_argument('--duration', type=float, default=900, help='seconds of arrivals (default 900)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--mix', default=DEFAULT_MIX, help=f'workload mix (default {DEFAULT_MIX})')
    p.add_argument('--out', help='trace file (default traces/rate<r>-dur<d>-seed<s>.csv)')
    p.set_defaults(func=make_trace)
    p = sub.add_parser('describe', help='summary statistics of existing traces')
    p.add_argument('traces', nargs='+')
    p.set_defaults(func=describe)
    p = sub.add_parser('plot', help='arrivals over time for one or more traces (PNG)')
    p.add_argument('traces', nargs='+')
    p.add_argument('--bin', type=float, default=30.0, help='bin width, s (default 30)')
    p.add_argument('--labels', nargs='+', help='panel titles, one per trace (default: file names)')
    p.add_argument('-o', '--out', default='arrivals.png')
    p.set_defaults(func=plot)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
