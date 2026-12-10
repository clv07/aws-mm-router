"""Macrobenchmark tables for macro_analyze.py (plan D10, §6): per class and family, seed-pooled
results with 60-second block-bootstrap confidence intervals, paired policy comparisons, deadline
re-scoring, prediction error (solo-time vs loaded), steady-state flags and attainment over time.

Statistics (D10):
- The run (seed) is the replication unit. A CI resamples contiguous BOOTSTRAP_BLOCK_S arrival blocks
  within each seed (requests in one run share queues, so resampling single requests is too narrow).
- Policies are compared request by request on identical traces (paired differences).
- Classes under the floor (CLASS_FLOOR, LONG_CLASS_FLOOR for ShareGPT-l) get median/p90 instead of
  p95 and a low-n label. Every scheduled arrival counts; failures and unfinished requests miss.
- One rule for failed requests: they miss their deadline (attainment) and are left out of latency
  quantiles and paired latency differences, which sit next to failure_rate / failure_rate_diff.
- Only complete live runs (every trace row replayed) are used; partial runs (--requests N, crashes)
  are listed in macro_excluded. Two complete runs of one (trace, policy, node file) are an error.
- Runs are pooled only if their catalog, node file and answer cap agree (else an error).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import macro_config as C
import macro_core as core
from macro_core import FAMILY, RUNS

POOL_FIELDS = ('catalog_sha256', 'nodes_file', 'output_cap')
DIALOGUE_RUN = core.DIALOGUE_DATASET[1][0]
# Run id -> (label, size) for tables: the macro/Phase 1 runs plus the CoQA conversation turn.
RUN_INFO = {**RUNS, DIALOGUE_RUN: ('coqa-conv', 'turn'), '10': ('visdial', 'turn'),
            '11': ('audio-dialogues', 'turn')}
SCENARIOS = ('s1', 's2', 'overload', 'bridge', 'pilot')
BASELINE_POLICY = 'stage'   # paired differences are other - stage


def scenario(trace):
    """Scenario of a trace from its name (traces/macro naming of macro_queue.py)."""
    head = trace.split('-')[0]
    return head if head in SCENARIOS else 'other'


def floor_of(group):
    return C.LONG_CLASS_FLOOR if group == '24' else C.CLASS_FLOOR


def in_window(rows, lo, hi):
    return [r for r in rows if lo <= r['arrival'] < hi]


def blocks_of(rows, lo):
    """{block number: rows} by arrival time."""
    out = defaultdict(list)
    for r in rows:
        out[int((r['arrival'] - lo) // C.BOOTSTRAP_BLOCK_S)].append(r)
    return out


def bootstrap(per_seed, stat, reps=None, seed=None):
    """(low, high) 95% CI of stat(rows) resampling arrival blocks within each seed. per_seed: [blocks]."""
    rng = random.Random(C.BOOTSTRAP_SEED if seed is None else seed)
    values = []
    for _ in range(reps or C.BOOTSTRAP_REPS):
        sample = []
        for blocks in per_seed:
            keys = list(blocks)
            for _ in keys:
                sample += blocks[rng.choice(keys)]
        v = stat(sample)
        if v is not None:
            values.append(v)
    if not values:
        return None, None
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def met(r):
    return bool(r.get('met'))


def attainment(rows):
    xs = [met(r) for r in rows if r.get('deadline') is not None]
    return sum(xs) / len(xs) if xs else None


def attainment_tt(rows):
    xs = [r['met_ttft_tpot'] for r in rows if r.get('met_ttft_tpot') is not None]
    return sum(xs) / len(xs) if xs else None


def quantile(q):
    def f(rows):
        xs = [r['latency'] for r in rows if r['status'] == 'ok']
        return float(np.percentile(xs, q * 100)) if xs else None
    return f


def failure_rate(rows):
    return sum(r['status'] != 'ok' for r in rows) / len(rows) if rows else None


METRICS = {'attainment': attainment, 'attainment_ttft_tpot': attainment_tt, 'failure_rate': failure_rate,
           'latency_p50': quantile(.5), 'latency_p90': quantile(.9), 'latency_p95': quantile(.95)}


def check_poolable(runs):
    """Error if the runs of one pooled configuration differ in catalog, node file or answer cap."""
    for field in POOL_FIELDS:
        values = {r[0].get(field, '') for r in runs}
        if len(values) > 1:
            raise ValueError(f'refusing to pool runs with different {field}: {sorted(values)}')


def config_key(first):
    return (first['source'], scenario(first['trace']), first.get('pattern', ''), str(first.get('load', '')),
            first.get('mix', ''), first['policy'], first.get('deadline_rule', ''), first.get('nodes_file', ''),
            first.get('slo_mult', ''), first.get('service', ''))


# slo_mult and service tell simulator settings apart (a 'sample' and a 'token' sim never pool).
CONFIG_FIELDS = ('source', 'scenario', 'pattern', 'load', 'mix', 'policy', 'deadline_rule', 'nodes_file',
                 'slo_mult', 'service')


def group_members(rows, group):
    """Rows of a group: all, a family (text/image/audio) or a run id."""
    if group == 'all':
        return rows
    if group in RUN_INFO:
        return [r for r in rows if r['run'] == group]
    return [r for r in rows if FAMILY.get(r['modality']) == group]


def groups_present(rows):
    runs = sorted({r['run'] for r in rows})
    families = sorted({FAMILY.get(r['modality'], '') for r in rows})
    return ['all', *families, *runs]


def pooled(runs_by_config, lo, hi):
    """Seed-pooled metrics with block-bootstrap CIs per configuration and group."""
    out = []
    for key, runs in sorted(runs_by_config.items()):
        check_poolable(runs)
        windows = [in_window(rows, lo, hi_of(rows, hi)) for rows in runs]
        for group in groups_present([r for w in windows for r in w]):
            per_seed = [blocks_of(group_members(w, group), lo) for w in windows]
            members = [r for w in windows for r in group_members(w, group)]
            n = len(members)
            row = {**dict(zip(CONFIG_FIELDS, key)), 'group': group, 'runs': len(runs), 'n': n,
                   'floor': floor_of(group), 'low_n': n < floor_of(group),
                   'seeds': json.dumps(sorted({w[0].get('trace_seed', '') for w in windows if w}))}
            for name, fn in METRICS.items():
                if name == 'latency_p95' and n < floor_of(group):
                    row[name] = row[name + '_ci_low'] = row[name + '_ci_high'] = None   # median/p90 instead
                    continue
                row[name] = fn(members)
                row[name + '_ci_low'], row[name + '_ci_high'] = bootstrap(per_seed, fn)
                row[name + '_per_seed'] = json.dumps([fn(group_members(w, group)) for w in windows])
            out.append(row)
    return out


def hi_of(rows, hi):
    """Window end of a run: duration - trim (the analysis window of analyze.py, set by macro_analyze.py)."""
    return rows[0]['_hi'] if rows and '_hi' in rows[0] else hi


def paired(runs_by_config, lo, hi):
    """Per-request differences a - b between two policies on the same traces, pooled over seeds.
    Compare each policy with stage over the full headline cohort. Tiers without stage retain
    their windowed pairwise comparisons."""
    by_trace = defaultdict(dict)   # (config without policy) -> {policy: {trace: rows}}
    for key, runs in runs_by_config.items():
        base = key[:5] + key[6:]
        for rows in runs:
            traces = by_trace[base].setdefault(key[5], {})
            if rows[0]['trace'] in traces:   # select_runs() should have refused this already
                raise ValueError(f"two {key[5]} runs of {rows[0]['trace']}: {rows[0]['run_id']}, "
                                 f"{traces[rows[0]['trace']][0]['run_id']}")
            traces[rows[0]['trace']] = rows
    out = []
    for base, policies in sorted(by_trace.items()):
        names = sorted(policies)
        against_stage = BASELINE_POLICY in policies
        if against_stage:
            comparisons = [(p, BASELINE_POLICY) for p in names if p != BASELINE_POLICY]
        else:
            comparisons = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
        for a, b in comparisons:
            traces = sorted(set(policies[a]) & set(policies[b]))
            if not traces:
                continue
            pairs_by_seed = []
            for t in traces:
                left, right = policies[a][t], policies[b][t]
                if t.startswith(C.TEAM_TRACE_PREFIX + '-') and left[0]['source'] == 'aws':
                    if not against_stage:
                        continue
                    hashes = {r.get('trace_sha256') for r in left + right}
                    ids = {r['id'] for r in left}
                    if (len(hashes) != 1 or not all(hashes) or ids != {r['id'] for r in right}
                            or len(ids) != len(left) or len(ids) != len(right)
                            or len(ids) != left[0]['trace_count'] or len(ids) != right[0]['trace_count']):
                        raise ValueError(f'{t}: paired overall SLO requires identical complete trace hashes and IDs')
                if not against_stage:
                    left = in_window(left, lo, hi_of(left, hi))
                    right = in_window(right, lo, hi_of(right, hi))
                ra, rb = {r['id']: r for r in left}, {r['id']: r for r in right}
                pairs_by_seed.append([(ra[k], rb[k]) for k in sorted(ra.keys() & rb.keys(), key=int)])
            if not pairs_by_seed:
                continue
            for group in groups_present([p[0] for s in pairs_by_seed for p in s]):
                seeds = [[p for p in s if group_members([p[0]], group)] for s in pairs_by_seed]
                out.append(paired_row(base, a, b, group, seeds, 0 if against_stage else lo))
    return out


def both_ok(pairs):
    return [(x, y) for x, y in pairs if x['status'] == 'ok' and y['status'] == 'ok']


def overall_diff(pairs):
    if not pairs or any("overall_slo_met" not in row for pair in pairs for row in pair):
        return None
    return sum((x["overall_slo_met"] == "True") - (y["overall_slo_met"] == "True")
               for x, y in pairs) / len(pairs)


def att_tt_diff(pairs):
    """Difference in secondary TTFT+TPOT attainment (met_ttft_tpot; pairs scored for both)."""
    xs = [x['met_ttft_tpot'] - y['met_ttft_tpot'] for x, y in pairs
          if x.get('met_ttft_tpot') is not None and y.get('met_ttft_tpot') is not None]
    return sum(xs) / len(xs) if xs else None


def att_diff(pairs):
    xs = [met(x) - met(y) for x, y in pairs if x.get('deadline') is not None]
    return sum(xs) / len(xs) if xs else None


def fail_diff(pairs):
    return failure_rate([x for x, _ in pairs]) - failure_rate([y for _, y in pairs]) if pairs else None


def p95_diff(pairs):
    ok = both_ok(pairs)
    if not ok:
        return None
    return float(np.percentile([x['latency'] for x, _ in ok], 95) - np.percentile([y['latency'] for _, y in ok], 95))


def med_diff(pairs):
    ok = both_ok(pairs)
    return float(np.median([x['latency'] - y['latency'] for x, y in ok])) if ok else None


# Paired statistics of (policy a, policy b) request pairs; latency ones use pairs where both succeeded.
# Overall is primary for team runs; attainment_diff retains its completion-deadline meaning.
PAIR_METRICS = {'overall_slo_attainment_diff': overall_diff, 'attainment_ttft_tpot_diff': att_tt_diff, 'attainment_diff': att_diff,
                'failure_rate_diff': fail_diff, 'latency_p95_diff': p95_diff,
                'latency_median_paired_diff': med_diff}


def paired_row(base, a, b, group, seeds, lo):
    """Attainment, failure and latency differences a - b with paired block-bootstrap CIs."""
    per_seed = []
    for pairs in seeds:
        blocks = defaultdict(list)
        for p in pairs:
            blocks[int((p[0]['arrival'] - lo) // C.BOOTSTRAP_BLOCK_S)].append(p)
        per_seed.append(blocks)
    allpairs = [p for s in seeds for p in s]
    keys = dict(zip(CONFIG_FIELDS[:5] + CONFIG_FIELDS[6:], base))
    row = {**keys, 'policy_a': a, 'policy_b': b, 'group': group, 'n_pairs': len(allpairs),
           'low_n': len(allpairs) < floor_of(group)}
    for name, fn in PAIR_METRICS.items():
        value = fn(allpairs)
        low, high = bootstrap(per_seed, fn)
        row.update({name: value, name + '_ci_low': low, name + '_ci_high': high,
                    name + '_ci_excludes_0': None if low is None else (low > 0 or high < 0)})
    return row


def rescore(runs_by_config, lo, hi):
    """Attainment at deadline factors 2-6 for commit-on-arrival policies (deadlines don't affect them)."""
    out = []
    for key, runs in sorted(runs_by_config.items()):
        if key[5] in core.HOLDING_POLICIES:
            continue
        windows = [in_window(rows, lo, hi_of(rows, hi)) for rows in runs]
        for group in groups_present([r for w in windows for r in w]):
            members = [r for w in windows for r in group_members(w, group)]
            per_seed = [blocks_of(group_members(w, group), lo) for w in windows]
            for f in C.RESCORE_FACTORS:
                def att(rows, f=f):
                    xs = [r['status'] == 'ok' and r['latency'] <= f * r['_baseline'] for r in rows
                          if r.get('_baseline') is not None]
                    return sum(xs) / len(xs) if xs else None
                low, high = bootstrap(per_seed, att, reps=500)
                out.append({**dict(zip(CONFIG_FIELDS, key)), 'group': group, 'factor': f,
                            'n': len(members), 'attainment': att(members), 'ci_low': low, 'ci_high': high})
    return out


def solo_flags(rows):
    """Mark live requests that had no other request in flight on their node (sent..finish overlap)."""
    by_node = defaultdict(list)
    for r in rows:
        by_node[r['node']].append(r)
    for members in by_node.values():
        members.sort(key=lambda r: r['sent'])
        for i, r in enumerate(members):
            r['_solo'] = not any(o is not r and o['sent'] < r['finish'] and r['sent'] < o['finish']
                                 for o in members[max(0, i - 50):i + 50])


def prediction(all_rows):
    """Prediction error per class, pooled over all live runs: solo-time vs loaded completion."""
    live = [r for r in all_rows if r['source'] == 'aws' and r['policy'] in ('ect', 'ect-token')]
    for _, rows in sorted(group_by(live, ('run_id',)).items()):
        solo_flags(rows)
    out = []
    for (policy, run), members in sorted(group_by(live, ('policy', 'run')).items()):
        ok = [r for r in members if r['status'] == 'ok' and float(r['e2e_s']) > 0]
        solo = [abs(float(r['e2e_s']) - float(r['predicted_s'])) / float(r['e2e_s'])
                for r in ok if r.get('_solo') and r.get('predicted_s') not in (None, '')]
        loaded = [abs(float(r['e2e_s']) - float(r['predicted_e2e_s'])) / float(r['e2e_s'])
                  for r in ok if r.get('predicted_e2e_s') not in (None, '')]
        med = float(np.median(solo)) if solo else None
        label, size = RUN_INFO.get(run, (members[0].get('modality', ''), members[0].get('size', '')))
        out.append({'policy': policy, 'run': run, 'modality': label, 'size': size,
                    'solo_n': len(solo), 'solo_median_abs_rel_error': med,
                    'loaded_n': len(loaded),
                    'loaded_median_abs_rel_error': float(np.median(loaded)) if loaded else None,
                    # M2 rule (plan §6): at or below Phase 1's 29-34% text error
                    'm2_holds_at_29pct': None if med is None else med <= 0.29,
                    'm2_holds_at_34pct': None if med is None else med <= 0.34})
    return out


def group_by(rows, keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r.get(k, '') for k in keys)].append(r)
    return out


def newey_west_se(x, resid):
    """Slope standard error robust to autocorrelated residuals (Newey-West, Bartlett weights, lag
    floor(4 (n/100)^(2/9))): backlog in consecutive blocks is correlated, so plain OLS SEs are too small."""
    n = len(x)
    xc = x - x.mean()
    u = xc * resid
    lag = int(4 * (n / 100) ** (2 / 9))
    s = float(u @ u)
    for k in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - k / (lag + 1)) * float(u[k:] @ u[:-k])
    return math.sqrt(max(s, 0.0) * n / (n - 2)) / float(xc @ xc)


def steady(runs, lo, hi):
    """Non-steady flag per run: OLS slope of 60-s mean backlog significantly > 0 (slope - 2 SE > 0, SE
    Newey-West)."""
    out = []
    for rows in runs:
        end = hi_of(rows, hi)
        n_blocks = int((end - lo) // C.BOOTSTRAP_BLOCK_S)
        first = rows[0]
        base = {'source': first['source'], 'run_id': first['run_id'], 'trace': first['trace'],
                'policy': first['policy'], 'blocks': n_blocks}
        if n_blocks < 3:   # too short to fit a slope: say so rather than drop the run
            out.append({**base, 'backlog_slope_per_s': None, 'slope_se': None, 'non_steady': None})
            continue
        xs, ys = [], []
        for b in range(n_blocks):
            t0 = lo + b * C.BOOTSTRAP_BLOCK_S
            ts = [t0 + k for k in range(C.BOOTSTRAP_BLOCK_S)]
            ys.append(sum(sum(r['arrival'] <= t < r['finish'] for r in rows) for t in ts) / len(ts))
            xs.append(t0 + C.BOOTSTRAP_BLOCK_S / 2)
        x, y = np.array(xs), np.array(ys)
        slope, intercept = np.polyfit(x, y, 1)
        se = newey_west_se(x, y - (slope * x + intercept))
        out.append({**base, 'backlog_slope_per_s': float(slope), 'slope_se': se,
                    'non_steady': bool(slope - 2 * se > 0)})
    return out


def over_time(runs, lo):
    """Attainment of the arrivals in each 60-s block (for attainment-vs-arrival-time plots)."""
    out = []
    for rows in runs:
        first = rows[0]
        for b, members in sorted(blocks_of(rows, lo).items()):
            if b < 0:
                continue
            out.append({'source': first['source'], 'run_id': first['run_id'], 'trace': first['trace'],
                        'policy': first['policy'], 'block_start_s': lo + b * C.BOOTSTRAP_BLOCK_S,
                        'arrivals': len(members), 'attainment': attainment(members)})
    return out


def lateness(runs):
    """Load-generator check (plan §5.9): dispatch time minus intended arrival, per live run of a
    commit-on-arrival policy (router-queue policies wait on purpose, so they are left out)."""
    out = []
    for rows in runs:
        first = rows[0]
        if first['source'] != 'aws' or first['policy'] in core.HOLDING_POLICIES:
            continue
        late = np.array([r['sent'] - r['arrival'] for r in rows])
        out.append({'run_id': first['run_id'], 'trace': first['trace'], 'policy': first['policy'],
                    'requests': len(late), 'lateness_p50_s': float(np.median(late)),
                    'lateness_p99_s': float(np.percentile(late, 99)), 'lateness_max_s': float(late.max())})
    return out


def plot_over_time(rows, path):
    """One line per run: attainment of each minute's arrivals."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for (trace, policy, run_id), members in sorted(group_by(rows, ('trace', 'policy', 'run_id')).items()):
        pts = [(m['block_start_s'], m['attainment']) for m in members if m['attainment'] is not None]
        if pts:
            ax.plot(*zip(*pts), marker='.', linewidth=1, label=f'{trace} {policy}')
    ax.set_xlabel('arrival time (s)')
    ax.set_ylabel('deadline attainment')
    ax.set_ylim(-0.02, 1.02)
    if len(ax.lines) <= 12:
        ax.legend(fontsize=6, frameon=False)
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)


def m1_signs(paired_rows, phase2_headline):
    """M1: does each pairwise difference have Phase 2's sign (and a CI excluding 0)?"""
    import csv
    with open(phase2_headline, newline='') as f:
        ref = list(csv.DictReader(f))
    by = {(r['policy'], str(r.get('load', '')), r.get('pattern', '')): r for r in ref if r.get('source') == 'aws'}
    for row in paired_rows:
        if row['group'] != 'all':
            continue
        a = by.get((row['policy_a'], row['load'], row['pattern']))
        b = by.get((row['policy_b'], row['load'], row['pattern']))
        if not a or not b:
            continue
        for metric, diff in (('attainment', 'attainment_diff'), ('latency_p95', 'latency_p95_diff')):
            if a.get(metric) and b.get(metric) and row.get(diff) is not None:
                ref_sign = math.copysign(1, float(a[metric]) - float(b[metric]))
                row[f'phase2_{metric}_sign'] = ref_sign
                row[f'm1_{metric}_holds'] = (math.copysign(1, row[diff]) == ref_sign
                                             and bool(row[diff + '_ci_excludes_0']))


SIM_BASE = ('scenario', 'pattern', 'load', 'mix', 'deadline_rule', 'nodes_file')


def sim_check(pooled_rows, tol=None):
    """After Tier 1 (plan §5): on the same traces, does the simulator rank the policies as the live runs
    do (by attainment), with each policy's p95 within `tol` of live? Only sims that use the trace's own
    deadlines (`sim --deadlines trace`) are compared; one row per (configuration, sim service, policy).
    sim_check_passed is None when a p95 is missing (fewer requests than the floor)."""
    tol = C.SIM_CHECK_P95_TOL if tol is None else tol
    live, sim = defaultdict(dict), defaultdict(dict)
    for r in pooled_rows:
        if r['group'] != 'all':
            continue
        key = tuple(r[f] for f in SIM_BASE)
        if r['source'] == 'aws':
            live[key][r['policy']] = r
        elif r['source'] == 'sim' and r['slo_mult'] == 'trace':
            sim[key + (r['service'],)][r['policy']] = r
    out = []
    for skey, sims in sorted(sim.items()):
        lives = live.get(skey[:-1], {})
        common = sorted(set(lives) & set(sims))
        if len(common) < 2:
            continue
        order = lambda rows: sorted(common, key=lambda p: (-rows[p]['attainment'], p))
        ranks_agree = order(lives) == order(sims)
        rows = []
        for p in common:
            lp, sp = lives[p].get('latency_p95'), sims[p].get('latency_p95')
            ratio = sp / lp if lp and sp is not None else None
            rows.append({**dict(zip(SIM_BASE, skey[:-1])), 'service': skey[-1], 'policy': p,
                         'live_attainment': lives[p]['attainment'], 'sim_attainment': sims[p]['attainment'],
                         'live_p95': lp, 'sim_p95': sp, 'p95_ratio': ratio,
                         'p95_within': None if ratio is None else abs(ratio - 1) <= tol,
                         'live_order': ' > '.join(order(lives)), 'sim_order': ' > '.join(order(sims)),
                         'ranks_agree': ranks_agree})
        # A p95 withheld under the class floor leaves the check undetermined (None), not failed.
        within = [r['p95_within'] for r in rows]
        passed = False if not ranks_agree or False in within else (None if None in within else True)
        out += [dict(r, sim_check_passed=passed) for r in rows]
    return out


def select_runs(runs, include_partial=False):
    """Complete runs only (every trace row replayed; partial ones are returned as exclusions), and an
    error if one (source, trace, policy, node file, sim settings) was run twice."""
    keep, excluded, seen = [], [], {}
    for rows in runs:
        first = rows[0]
        if len(rows) != first['trace_count'] and not include_partial:
            excluded.append({'source': first['source'], 'run_id': first['run_id'], 'trace': first['trace'],
                             'policy': first['policy'], 'rows': len(rows), 'trace_rows': first['trace_count'],
                             'reason': 'partial run (--requests N or interrupted)'})
            continue
        key = (first['source'], first['trace'], first['policy'], first.get('nodes_file', ''),
               first.get('slo_mult', ''), first.get('service', ''))
        if key in seen:
            raise ValueError(f'two complete runs of {key}: run_ids {seen[key]} and {first["run_id"]}; '
                             'move one to another batch folder before analysis')
        seen[key] = first['run_id']
        keep.append(rows)
    for e in excluded:
        print(f"macro: excluded {e['source']} {e['run_id']} {e['policy']} {e['trace']}: "
              f"{e['rows']} of {e['trace_rows']} rows", file=sys.stderr)
    return keep, excluded


def team_slo(rows):
    """Per class (table 2): mean of the team's SLO columns (only string 'True' counts as met) + macro
    attainment_ttft_tpot, per trace (load) and policy."""
    live = [r for r in rows if r.get('source', 'aws') == 'aws']
    out = []
    for (trace, policy), members in sorted(group_by(live, ('trace', 'policy')).items()):
        for group in groups_present(members):
            sub = group_members(members, group)
            n = len(sub)
            row = {'trace': trace, 'policy': policy, 'group': group, 'label': RUN_INFO.get(group, (group,))[0],
                   'n': n}
            for col in ('overall_slo_met', 'ttft_slo_met', 'tpot_slo_met', 'completion_slo_met'):
                row[col] = sum(r.get(col) == 'True' for r in sub) / n if n else None
            row['attainment_ttft_tpot'] = attainment_tt(sub)
            row['note'] = 'TPOT check fails answers without tpot_ms' if group in C.NO_TPOT_RUNS else ''
            out.append(row)
    return out


def pct(values, q):
    return float(np.percentile(values, q)) if values else None


def headline(rows):
    """Full-trace overall attainment, secondary TTFT+TPOT, and successful arrival-relative latencies."""
    live = [r for r in rows if r.get('source', 'aws') == 'aws']
    out = []
    for (trace, policy), members in sorted(group_by(live, ('trace', 'policy')).items()):
        ok = [r for r in members if r['status'] == 'ok']
        e2e = [r['latency'] for r in ok if r.get('latency') is not None]
        ttft = [r['ttft'] for r in ok if r.get('ttft') is not None]
        out.append({'trace': trace, 'policy': policy, 'n': len(members), 'failed': len(members) - len(ok),
                    'overall_slo_attainment': sum(r.get('overall_slo_met') == 'True' for r in members) / len(members),
                    'attainment_ttft_tpot': attainment_tt(members),
                    'e2e_p50_s': pct(e2e, 50), 'e2e_p95_s': pct(e2e, 95),
                    'ttft_p50_s': pct(ttft, 50), 'ttft_p95_s': pct(ttft, 95)})
    return out


def conversations(rows, summaries=()):
    """Table 3, per trace and policy: first-turn vs follow-up TTFT of the conversation turns, the
    observed reuse of successful turns (observed_hit_ratio, server_cached_tokens: requests_dialogue.csv),
    the runner's follow-up cache_hit_ratio (summary_dialogue.csv, group `followup`: only follow-ups
    can reuse an earlier turn), and the share of follow-ups that arrived before their previous turn
    finished (open-loop trace; by finish time, whatever the previous turn's status).
    For stage-split, cached tokens also come from restoring a split request's KV, not only from reuse."""
    live = [r for r in rows if r.get('source', 'aws') == 'aws' and r.get('dataset')]
    hit = {s['run_id']: s.get('cache_hit_ratio') for s in summaries if s.get('group') == 'followup'}
    out = []
    for (trace, policy), members in sorted(group_by(live, ('trace', 'policy')).items()):
        first = [r for r in members if str(r.get('is_followup')) == '0']
        follow = [r for r in members if str(r.get('is_followup')) == '1']
        turns = {(r['run_id'], r['session_id'], int(r['turn_id'])): r for r in members}
        overlap = [r for r in follow
                   if (prev := turns.get((r['run_id'], r['session_id'], int(r['turn_id']) - 1)))
                   and prev['finish'] > r['arrival']]
        row = {'trace': trace, 'policy': policy, 'sessions': len({(r['run_id'], r['session_id']) for r in members}),
               'first_turns': len(first), 'followups': len(follow),
               'followup_overlap_share': len(overlap) / len(follow) if follow else None,
               'cache_hit_ratio': ';'.join(sorted({str(hit[r]) for r in {m['run_id'] for m in members}
                                                   if hit.get(r) not in (None, '')})) or None}
        for name, sub in (('first', first), ('followup', follow)):
            ok = [r for r in sub if r['status'] == 'ok']
            ttft = [r['ttft'] for r in ok if r.get('ttft') is not None]
            row[f'{name}_ttft_p50_s'], row[f'{name}_ttft_p95_s'] = pct(ttft, 50), pct(ttft, 95)
            hits = [float(r['observed_hit_ratio']) for r in ok if r.get('observed_hit_ratio') not in (None, '')]
            row[f'{name}_observed_hit_ratio_mean'] = sum(hits) / len(hits) if hits else None
            cached = [float(r['server_cached_tokens']) for r in ok if r.get('server_cached_tokens') not in (None, '')]
            row[f'{name}_server_cached_tokens_p50'] = pct(cached, 50)
        out.append(row)
    return out


def nonnegative(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def encoder_time(row):
    ms = nonnegative(row.get('encoding_ms'))
    prompt = nonnegative(row.get('server_prompt_ms'))
    return ms if ms is not None and prompt is not None and ms <= prompt else None


def modality_conversations(rows, batches):
    """Observed per-dataset mechanism counts. Split destination cache can reflect transferred KV."""
    splits = {(str(batch), s['run_id'], s['id']): s for batch in batches
              if (Path(batch) / 'splits.csv').exists()
              for s in core.R.read_csv(Path(batch) / 'splits.csv') if s.get('src')}
    live = [r for r in rows if r.get('dataset') and r.get('source') == 'aws']
    out = []
    for (trace, policy, dataset), members in sorted(group_by(live, ('trace', 'policy', 'dataset')).items()):
        row, = conversations(members)
        row.update(dataset=dataset, modality=members[0]['modality'], load=members[0].get('load'))
        for key, flag in (('first', '0'), ('followup', '1')):
            ok = [r for r in members if str(r['is_followup']) == flag and r['status'] == 'ok']
            observations = [v for r in ok if (v := nonnegative(r.get('observed_cached_positions'))) is not None]
            hits = sum(v > 0 for v in observations)
            row.update({key + '_successful': len(ok), key + '_cache_observations': len(observations),
                        key + '_cache_hits': hits})
            if key == 'followup':
                row['cache_hit_ratio'] = hits / len(observations) if observations else None
            if row['modality'] not in ('image', 'audio'):
                continue
            times = [v for r in ok if (v := encoder_time(r)) is not None]
            row.update({key + '_encoding_ms_p50': pct(times, 50), key + '_encoding_zero': times.count(0),
                        key + '_encoding_positive': sum(v > 0 for v in times),
                        key + '_encoding_unknown': len(ok) - len(times)})
            if key == 'followup':
                avoided = attempted = transferred = observed_reuse = 0
                for r in ok:
                    split = splits.get((r['batch'], r['run_id'], r['id']))
                    if split:
                        attempted += 1
                        if split.get('restored') != 'True':
                            continue
                        transferred += 1
                    node = split['src'] if split else r['node']
                    cold = nonnegative(r.get('_cold_encoding', {}).get(node))
                    if cold and encoder_time(r) == 0:
                        avoided += 1
                        if not split and (nonnegative(r.get('observed_cached_positions')) or 0) > 0:
                            observed_reuse += 1
                row['followup_zero_with_positive_cold'] = avoided
                row['followup_zero_with_positive_cold_and_cache_hit_unsplit'] = observed_reuse
                row['followup_split_attempts'] = attempted
                row['followup_transfers'] = transferred
        out.append(row)
    return out


def router_error(rows, dataset='macro'):
    """Relative error (predicted - actual) / actual against e2e_s per (policy, run)."""
    live = [r for r in rows if r.get('source', 'aws') == 'aws']
    out = []
    for (policy, run), members in sorted(group_by(live, ('policy', 'run')).items()):
        errs, used_cols = [], set()
        for r in members:
            if r.get('status') != 'ok':
                continue
            if r.get('predicted_e2e_s') not in (None, ''):
                col, pred = 'predicted_e2e_s', r.get('predicted_e2e_s')
            elif r.get('predicted_s') not in (None, ''):
                col, pred = 'predicted_s', r.get('predicted_s')
            else:
                continue
            actual = r.get('e2e_s')
            if actual in (None, ''):
                continue
            p, a = float(pred), float(actual)
            if a > 0 and math.isfinite(p) and math.isfinite(a):
                errs.append((p - a) / a)
                used_cols.add(col)
        if not errs:
            continue
        modality, size = RUN_INFO.get(run, (members[0].get('modality', ''), members[0].get('size', '')))
        pred_col = next(iter(used_cols)) if len(used_cols) == 1 else '+'.join(sorted(used_cols))
        out.append({'dataset': dataset, 'policy': policy, 'run': run, 'modality': modality, 'size': size,
                    'pred_col': pred_col, 'n': len(errs),
                    'median_abs_rel_error': float(np.median([abs(e) for e in errs])),
                    'median_signed_rel_error': float(np.median(errs))})
    return out


def load_compare_rows(path):
    """Read a baseline requests.csv (e.g. live-amx) selecting REF_RUNS['stage'] + REF_RUNS['stage-split'] (178 rows each)."""
    with Path(path).open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    expected_ids = C.REF_RUNS['stage'] + C.REF_RUNS['stage-split']
    by_id = defaultdict(list)
    for r in rows:
        if r.get('run_id') in expected_ids:
            by_id[r['run_id']].append(r)
    selected = []
    for rid in expected_ids:
        rs = by_id.get(rid, [])
        if not rs:
            raise SystemExit(f'{path}: missing reference run_id {rid}')
        if len(rs) != 178:
            raise SystemExit(f'{path}: reference run_id {rid} has {len(rs)} rows, expected 178')
        selected.extend(rs)
    return selected


def splits_table(batch, requests_rows=None):
    """Table 6: stage-split KV transfers from <batch>/splits.csv joined to the requests on (run_id, id),
    per trace (one folder holds both loads) and per class. The denominator is every stage-split
    request of the trace, so runs without a single transfer count (share 0); a trace with stage-split
    runs but no splits.csv still gets its rows. requests_rows: the batch's kept request rows (else all
    of its request files); splits of runs not among them (e.g. excluded partial runs) are dropped."""
    batch = Path(batch)
    splits_path = batch / 'splits.csv'
    split_rows = []
    if splits_path.exists():
        with splits_path.open(newline='', encoding='utf-8') as f:
            split_rows = list(csv.DictReader(f))
    if requests_rows is None:
        from macro_run import read_requests
        requests_rows = read_requests(batch)
    reqs = [r for r in requests_rows if r.get('policy') == 'stage-split']
    if not reqs:
        return []
    kept_rids = {r['run_id'] for r in reqs}
    split_rows = [s for s in split_rows if s['run_id'] in kept_rids]
    trace_of = {r['run_id']: r.get('trace', '') for r in reqs}
    req_by_key = {(r['run_id'], str(r['id'])): r for r in reqs}
    joined = [(s, trace_of.get(s['run_id'], ''),
               req_by_key.get((s['run_id'], str(s['id'])), {}).get('run') or s.get('run', ''))
              for s in split_rows]
    out = []
    for trace in sorted({t for _, t, _ in joined} | set(trace_of.values())):
        t_reqs = [r for r in reqs if r.get('trace', '') == trace]
        t_joined = [(s, run) for s, t, run in joined if t == trace]
        runs_present = sorted(({run for _, run in t_joined} | {r.get('run', '') for r in t_reqs}) - {''})
        for group in ['all', *runs_present]:
            sub_splits = [s for s, run in t_joined if group == 'all' or run == group]
            sub_reqs = [r for r in t_reqs if group == 'all' or r.get('run') == group]
            total = len(sub_reqs)
            n_split = len(sub_splits)
            if not total and not n_split:
                continue
            restored = sum(s.get('restored') == 'True' for s in sub_splits)
            dst1 = sum(float(s['dst_prompt_n']) == 1 for s in sub_splits if s.get('dst_prompt_n') not in (None, ''))
            row = {'batch': str(batch), 'trace': trace, 'group': group, 'total_requests': total,
                   'splits': n_split, 'split_share': n_split / total if total else None,
                   'restored_share': restored / n_split if n_split else None,
                   'dst_prompt_n_1_share': dst1 / n_split if n_split else None}
            for col in ('save_s', 'copy_s', 'restore_s', 'kv_bytes'):
                vals = [float(s[col]) for s in sub_splits if s.get(col) not in (None, '')]
                row[f'{col}_p50'] = float(np.percentile(vals, 50)) if vals else None
                row[f'{col}_p95'] = float(np.percentile(vals, 95)) if vals else None
            pairs = Counter(f"{s['src']}>{s['dst']}" for s in sub_splits if s.get('src') and s.get('dst'))
            row['src_dst_counts'] = json.dumps(dict(sorted(pairs.items())))
            out.append(row)
    return out


def placement_by_class(rows):
    """Share of each run id sent to each node, per policy."""
    live = [r for r in rows if r.get('source', 'aws') == 'aws' and r.get('node')]
    nodes = sorted({r['node'] for r in live})
    out = []
    for (policy, run), members in sorted(group_by(live, ('policy', 'run')).items()):
        total = len(members)
        counts = Counter(r['node'] for r in members)
        modality, size = RUN_INFO.get(run, (members[0].get('modality', ''), members[0].get('size', '')))
        for n in nodes:
            c = counts.get(n, 0)
            out.append({'policy': policy, 'run': run, 'modality': modality, 'size': size,
                        'node': n, 'count': c, 'total': total, 'share': c / total if total else None})
    return out


def write_all(all_rows, args, tables, lo, hi):
    """Add every macro table to `tables` (macro_analyze.py writes them)."""
    runs_by_config = defaultdict(list)
    runs, tables['macro_excluded'] = select_runs(group_by(all_rows, ('source', 'run_id', 'policy')).values(),
                                                 getattr(args, 'include_partial', False))
    for rows in runs:
        rows.sort(key=lambda r: r['arrival'])
        runs_by_config[config_key(rows[0])].append(rows)
    tables['macro_pooled'] = pooled(runs_by_config, lo, hi)
    tables['macro_sim_check'] = sim_check(tables['macro_pooled'])
    tables['macro_paired'] = paired(runs_by_config, lo, hi)
    if getattr(args, 'phase2_headline', None):
        m1_signs(tables['macro_paired'], args.phase2_headline)
    kept = [r for rows in runs for r in rows]
    tables['macro_rescore'] = rescore(runs_by_config, lo, hi)
    tables['macro_prediction'] = prediction(kept)
    tables['macro_steady'] = steady(runs, lo, hi)
    tables['macro_over_time'] = over_time(runs, lo)
    tables['macro_lateness'] = lateness(runs)
    tables['macro_headline'] = headline(kept)
    tables['macro_team_slo'] = team_slo(kept)
    if any(r.get('dataset') for r in kept):
        from macro_run import read_summaries
        tables['macro_conversations_by_dataset'] = modality_conversations(kept, getattr(args, 'batches', []))
        tables['macro_conversations'] = conversations(
            kept, [s for b in getattr(args, 'batches', []) for s in read_summaries(b)])
    err_rows = router_error(kept, dataset='macro')
    if getattr(args, 'compare', None):
        err_rows += router_error(load_compare_rows(args.compare), dataset='compare')
    tables['macro_router_error'] = err_rows
    splits_rows = [r for b in getattr(args, 'batches', [])
                   for r in splits_table(b, [x for x in kept if x.get('source') == 'aws' and x.get('batch') == str(b)])]
    tables['macro_splits'] = splits_rows   # always written: no transfers is a result too
    tables['macro_placement'] = placement_by_class(kept)
    if tables['macro_over_time']:
        args.out.mkdir(parents=True, exist_ok=True)
        plot_over_time(tables['macro_over_time'], args.out / 'macro_attainment_over_time.png')
