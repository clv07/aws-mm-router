"""Live AMX-on routing tables: stage / stage-split vs ect/least/rr/adaptive.

Usage (the earlier baseline runs are on the phase2-experiments branch):
  git show origin/phase2-experiments:results/routing/requests.csv > /tmp/p2-requests.csv
  python analysis/phase2/split_tables.py results/routing-split/live-amx/requests.csv /tmp/p2-requests.csv \\
      results/routing-split/live-amx/splits.csv > results/routing-split/live-amx/tables.md

A point run more than once shows the mean, then each run in the order it ran.
"""
import csv
import statistics as st
import sys
from collections import defaultdict

NEW, OLD, SPLITS = sys.argv[1:4]
FLAGS = {'nohold': '--no-hold', 'norev': '--reverse-weight 0', 'nolearn': '--no-learn',
         'nointerf': '--no-interference'}
TRACES = ['poisson-load0.6-s1', 'poisson-load1.0-s1', 'poisson-load1.0-s2', 'onoff-load0.7-s1']
NAMES = {'poisson-load0.6-s1': 'Poisson 60%, seed 1', 'poisson-load1.0-s1': 'Poisson 100%, seed 1',
         'poisson-load1.0-s2': 'Poisson 100%, seed 2', 'onoff-load0.7-s1': 'Bursty 70%, seed 1'}
POLICIES = ['rr', 'least', 'ect', 'adaptive', 'stage', 'stage-split']
MODS = ['chat', 'text', 'image', 'audio']


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float('nan')
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def truthy(v):
    return str(v).strip().lower() in ('true', '1', '1.0')


def label_of(r):
    flag = FLAGS.get(r['cluster'].split('-')[-1])
    return f"{r['policy']} {flag}" if flag else r['policy']


def keep_new(r):
    return r['cluster'] != 'aws-p2-amx-check'


def keep_old(r):
    return r['cluster'] == 'aws-p2-amx' or (r['cluster'] == 'aws-p2' and r['policy'] == 'adaptive')


runs = defaultdict(list)   # run_id -> rows
for path, keep in ((NEW, keep_new), (OLD, keep_old)):
    for r in csv.DictReader(open(path)):
        if keep(r):
            runs[r['run_id']].append(r)
points = defaultdict(list)  # (label, trace) -> [rows of each run], in run order
for rid in sorted(runs):
    rows = runs[rid]
    points[(label_of(rows[0]), rows[0]['trace'])].append(rows)


def att(rows, key, mod=None):
    rows = [r for r in rows if mod is None or r['modality'] == mod]
    return 100 * sum(truthy(r[key]) for r in rows) / len(rows) if rows else float('nan')


def cell(label, trace, key='overall_slo_met', mod=None, bold=False):
    rs = points.get((label, trace))
    if not rs:
        return '–'
    vals = [att(rows, key, mod) for rows in rs]
    mean = f"{st.mean(vals):.1f}"
    mean = f"**{mean}**" if bold else mean
    return mean if len(vals) == 1 else f"{mean} ({', '.join(f'{v:.1f}' for v in vals)})"


def best(trace, key='overall_slo_met'):
    means = {p: st.mean(att(rows, key) for rows in points[(p, trace)])
             for p in POLICIES if (p, trace) in points}
    return max(means, key=means.get)


def failed(label, trace):
    return sum(sum(r['status'] != 'ok' for r in rows) for rows in points.get((label, trace), []))


print('Live, AMX-on cluster (c7a.2xlarge, c7i.2xlarge with AMX, m8g.xlarge). A point run more than once')
print('shows the mean, then each run in the order it ran. Failed requests count as missing every SLO.\n')

for title, key in (('Met all SLOs', 'overall_slo_met'), ('TTFT SLO met', 'ttft_slo_met'),
                   ('TPOT SLO met', 'tpot_slo_met'), ('Deadline met', 'completion_slo_met')):
    print(f'## {title} (% of requests)\n')
    print('| Trace | ' + ' | '.join(f'`{p}`' for p in POLICIES) + ' |')
    print('|---|' + '---|' * len(POLICIES))
    for t in TRACES:
        b = best(t, key)
        print(f'| {NAMES[t]} | ' + ' | '.join(cell(p, t, key, bold=p == b) for p in POLICIES) + ' |')
    print()

fails = [(p, t, failed(p, t)) for t in TRACES for p in POLICIES if failed(p, t)]
if fails:
    print('Failed requests: ' + '; '.join(f'`{p}` {NAMES[t]}: {n}' for p, t, n in fails) + '\n')

print('## Latency, median / p95 (first run of each point)\n')
print('| Trace | Policy | E2E (s) | TTFT (s) | TPOT (ms) |')
print('|---|---|---|---|---|')
for t in TRACES:
    for p in POLICIES:
        if (p, t) not in points:
            continue
        ok = [r for r in points[(p, t)][0] if r['status'] == 'ok']
        f = lambda k: [float(r[k]) for r in ok if r[k]]
        print(f"| {NAMES[t]} | `{p}` | {pct(f('e2e_s'), .5):.1f} / {pct(f('e2e_s'), .95):.1f} | "
              f"{pct(f('ttft_s'), .5):.1f} / {pct(f('ttft_s'), .95):.1f} | "
              f"{pct(f('tpot_ms'), .5):.0f} / {pct(f('tpot_ms'), .95):.0f} |")

print('\n## Met all SLOs (%), by modality\n')
print('| Trace | Policy | ' + ' | '.join(MODS) + ' |')
print('|---|---|' + '---|' * len(MODS))
for t in TRACES:
    for p in ('ect', 'adaptive', 'stage', 'stage-split'):
        if (p, t) in points:
            print(f"| {NAMES[t]} | `{p}` | " + ' | '.join(cell(p, t, mod=m) for m in MODS) + ' |')

print('\n## Ablation: `stage-split` with one component off, met all SLOs (%)\n')
abl = ['stage-split', 'stage-split --no-hold', 'stage-split --reverse-weight 0',
       'stage-split --no-learn', 'stage-split --no-interference', 'stage', 'ect']
what = {'stage-split': 'nothing (full policy)', 'stage-split --no-hold': 'holding at the router',
        'stage-split --reverse-weight 0': 'delay added to neighbours, in the score',
        'stage-split --no-learn': 'online correction of prompt/decode time',
        'stage-split --no-interference': 'interference model (each request predicted alone)',
        'stage': 'EP+D split', 'ect': 'stage model, router queue and split'}
ab_traces = ['poisson-load1.0-s1', 'onoff-load0.7-s1']
print('| Run | Removes | ' + ' | '.join(NAMES[t] for t in ab_traces) + ' |')
print('|---|---|' + '---|' * len(ab_traces))
for label in abl:
    print(f'| `{label}` | {what[label]} | ' + ' | '.join(cell(label, t) for t in ab_traces) + ' |')

print('\n## Run-to-run variation (same policy and trace, run twice)\n')
print('| Policy | Trace | Runs | Difference |')
print('|---|---|---|---|')
for (label, t), rs in sorted(points.items()):
    if len(rs) > 1:
        vals = [att(rows, 'overall_slo_met') for rows in rs]
        print(f"| `{label}` | {NAMES[t]} | {', '.join(f'{v:.1f}' for v in vals)} | {max(vals) - min(vals):.1f} |")

# --- splits ---
split_rows = [r for r in csv.DictReader(open(SPLITS)) if r['cluster'] != 'aws-p2-amx-check']
print('\n## Splits, `stage-split` runs\n')
print('| Trace | Run | Requests | Split | Decoded on planned dst | Back on src | Other node | Failed | '
      'Reused KV (prompt_n=1) | Copy p50 / p95 (s) | KV MB p50 |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
by_run = defaultdict(list)
for r in split_rows:
    by_run[r['run_id']].append(r)
for rid in sorted(by_run):
    rows = by_run[rid]
    ok = [r for r in rows if r['status'] == 'ok']
    planned = sum(r['dst'] == r['planned_dst'] for r in ok)
    back = sum(r['dst'] == r['src'] for r in ok)
    reused = sum(r['dst_prompt_n'] in ('1', '1.0') for r in ok)
    copy = [float(r['copy_s']) for r in ok if r['copy_s']]
    kv = [float(r['kv_bytes']) / 1e6 for r in ok if r['kv_bytes']]
    n_req = len(runs[rid])
    print(f"| {NAMES[rows[0]['trace']]} | `{label_of(runs[rid][0])}` {rid[:13]} | {n_req} | "
          f"{len(rows)} ({100 * len(rows) / n_req:.0f}%) | {planned} | {back} | {len(ok) - planned - back} | "
          f"{len(rows) - len(ok)} | {reused}/{len(ok)} | {pct(copy, .5):.2f} / {pct(copy, .95):.2f} | "
          f"{pct(kv, .5):.0f} |")

pairs = defaultdict(int)
for r in split_rows:
    if r['status'] == 'ok':
        pairs[f"{r['src'].split('.')[0]}>{r['dst'].split('.')[0]}"] += 1
print('\nPairs (src>actual dst), all runs: ' + ', '.join(f'{k} {v}' for k, v in sorted(pairs.items(), key=lambda x: -x[1])))

ok = [r for r in split_rows if r['status'] == 'ok' and r['copy_s'] and r['kv_bytes']]
share = [float(r['copy_s']) / float(r['dst_ttft_s']) for r in ok if r['dst_ttft_s'] and float(r['dst_ttft_s']) > 0]
print(f"\nCopy time as share of the request's TTFT: median {100 * pct(share, .5):.0f}%, p95 {100 * pct(share, .95):.0f}%")
errs = [r['error'][:80] for r in split_rows if r['status'] != 'ok']
if errs:
    print('Failed splits: ' + '; '.join(sorted(set(errs))))

xs = [float(r['kv_bytes']) for r in ok]
ys = [float(r['copy_s']) for r in ok]
mx, my = st.mean(xs), st.mean(ys)
b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
a = my - b * mx
print(f"\nCopy fit, n={len(ok)}: copy_s = {a:.3f} + bytes / {1 / b / 1e6:.0f} MB/s   "
      f"(router default: 0.53 + bytes / 247 MB/s, from idle-node copies)")
