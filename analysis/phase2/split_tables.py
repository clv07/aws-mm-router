"""Live AMX-on routing tables: stage / stage-split vs ect/least/rr/adaptive.

Usage (baseline runs are on the phase2-experiments branch):
  git show origin/phase2-experiments:results/routing/requests.csv > /tmp/p2-requests.csv
  python analysis/phase2/split_tables.py results/routing-split/live-amx/requests.csv /tmp/p2-requests.csv \
      results/routing-split/live-amx/splits.csv > results/routing-split/live-amx/tables.md
"""
import csv
import statistics as st
import sys
from collections import defaultdict

NEW, OLD, SPLITS = sys.argv[1:4]


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float('nan')
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def truthy(v):
    return str(v).strip().lower() in ('true', '1', '1.0')


runs = defaultdict(list)   # (label, trace) -> rows
for path, keep in ((NEW, lambda r: r['cluster'] != 'aws-p2-amx-check'),
                   (OLD, lambda r: r['cluster'] == 'aws-p2-amx'
                    or (r['cluster'] == 'aws-p2' and r['policy'] == 'adaptive'))):
    for r in csv.DictReader(open(path)):
        if not keep(r):
            continue
        label = r['policy']
        if r['cluster'].startswith('aws-p2-amx-'):
            label += ' ' + {'nohold': '--no-hold', 'norev': '--reverse-weight 0',
                            'nolearn': '--no-learn'}[r['cluster'].split('-')[-1]]
        runs[(label, r['trace'], r['run_id'])].append(r)

# keep the latest run per (label, trace)
latest = {}
for (label, trace, rid), rows in runs.items():
    if (label, trace) not in latest or rid > latest[(label, trace)][0]:
        latest[(label, trace)] = (rid, rows)


def stats(rows):
    ok = [r for r in rows if r['status'] == 'ok']
    f = lambda k: [float(r[k]) for r in ok if r[k] not in ('', None)]
    att = lambda k: 100 * sum(truthy(r[k]) for r in rows) / len(rows)
    return dict(n=len(rows), ok=len(ok), all=att('overall_slo_met'), ttft=att('ttft_slo_met'),
                tpot=att('tpot_slo_met'), dl=att('completion_slo_met'),
                e2e50=pct(f('e2e_s'), .5), e2e95=pct(f('e2e_s'), .95),
                ttft50=pct(f('ttft_s'), .5), ttft95=pct(f('ttft_s'), .95),
                tpot50=pct(f('tpot_ms'), .5), tpot95=pct(f('tpot_ms'), .95))


TRACES = ['poisson-load0.6-s1', 'poisson-load1.0-s1', 'poisson-load1.0-s2', 'onoff-load0.7-s1']
POLICIES = ['rr', 'least', 'ect', 'adaptive', 'stage', 'stage-split']
NAMES = {'poisson-load0.6-s1': 'Poisson 60%, seed 1', 'poisson-load1.0-s1': 'Poisson 100%, seed 1',
         'poisson-load1.0-s2': 'Poisson 100%, seed 2', 'onoff-load0.7-s1': 'Bursty 70%, seed 1'}

print('## Table 1. SLO attainment (% of requests), all requests\n')
print('| Trace | Policy | Met all | TTFT | TPOT | Deadline | ok |')
print('|---|---|---|---|---|---|---|')
for t in TRACES:
    for p in POLICIES:
        if (p, t) not in latest:
            continue
        s = stats(latest[(p, t)][1])
        print(f"| {NAMES[t]} | `{p}` | **{s['all']:.1f}** | {s['ttft']:.1f} | {s['tpot']:.1f} | {s['dl']:.1f} | {s['ok']}/{s['n']} |")

print('\n## Table 2. Latency, median / p95\n')
print('| Trace | Policy | E2E (s) | TTFT (s) | TPOT (ms) |')
print('|---|---|---|---|---|')
for t in TRACES:
    for p in POLICIES:
        if (p, t) not in latest:
            continue
        s = stats(latest[(p, t)][1])
        print(f"| {NAMES[t]} | `{p}` | {s['e2e50']:.1f} / {s['e2e95']:.1f} | {s['ttft50']:.1f} / {s['ttft95']:.1f} | {s['tpot50']:.0f} / {s['tpot95']:.0f} |")

print('\n## Table 3. Met all SLOs (%), by modality\n')
MODS = ['chat', 'text', 'image', 'audio']
print('| Trace | Policy | ' + ' | '.join(MODS) + ' |')
print('|---|---|' + '---|' * len(MODS))
for t in TRACES:
    for p in ('ect', 'adaptive', 'stage', 'stage-split'):
        if (p, t) not in latest:
            continue
        rows = latest[(p, t)][1]
        cells = []
        for m in MODS:
            sub = [r for r in rows if r['modality'] == m]
            cells.append(f"{100 * sum(truthy(r['overall_slo_met']) for r in sub) / len(sub):.0f} (n={len(sub)})" if sub else '-')
        print(f"| {NAMES[t]} | `{p}` | " + ' | '.join(cells) + ' |')

print('\n## Table 4. Ablation, live, Poisson 100% seed 1\n')
print('| Run | Met all | TTFT | TPOT | Deadline | E2E p50 / p95 (s) |')
print('|---|---|---|---|---|---|')
for label in ('stage-split', 'stage-split --no-hold', 'stage-split --reverse-weight 0',
              'stage-split --no-learn', 'stage', 'ect'):
    if (label, 'poisson-load1.0-s1') not in latest:
        continue
    s = stats(latest[(label, 'poisson-load1.0-s1')][1])
    print(f"| `{label}` | **{s['all']:.1f}** | {s['ttft']:.1f} | {s['tpot']:.1f} | {s['dl']:.1f} | {s['e2e50']:.1f} / {s['e2e95']:.1f} |")

# --- splits ---
split_rows = [r for r in csv.DictReader(open(SPLITS)) if r['cluster'] != 'aws-p2-amx-check']
print('\n## Table 5. Splits, stage-split runs\n')
print('| Trace / run | Requests | Split | Decoded on planned dst | Back on src | Other node | Failed | Reused KV (prompt_n=1) | Copy p50 / p95 (s) | KV MB p50 |')
print('|---|---|---|---|---|---|---|---|---|---|')
by_run = defaultdict(list)
for r in split_rows:
    by_run[(r['cluster'], r['trace'], r['run_id'])].append(r)
for (cl, t, rid), rows in sorted(by_run.items(), key=lambda x: x[0][2]):
    label = t if cl == 'aws-p2-amx' else f"{t} ({cl.split('-')[-1]})"
    n_req = len(next(v for k, v in runs.items() if k[2] == rid))
    ok = [r for r in rows if r['status'] == 'ok']
    planned = sum(r['dst'] == r['planned_dst'] for r in ok)
    back = sum(r['dst'] == r['src'] for r in ok)
    other = len(ok) - planned - back
    reused = sum(r['dst_prompt_n'] in ('1', '1.0') for r in ok)
    copy = [float(r['copy_s']) for r in ok if r['copy_s']]
    kv = [float(r['kv_bytes']) / 1e6 for r in ok if r['kv_bytes']]
    print(f"| {label} | {n_req} | {len(rows)} ({100 * len(rows) / n_req:.0f}%) | {planned} | {back} | {other} | "
          f"{len(rows) - len(ok)} | {reused}/{len(ok)} | {pct(copy, .5):.2f} / {pct(copy, .95):.2f} | {pct(kv, .5):.0f} |")

pairs = defaultdict(int)
for r in split_rows:
    if r['status'] == 'ok':
        pairs[f"{r['src'].split('.')[0]}>{r['dst'].split('.')[0]}"] += 1
print('\nPairs (src>actual dst), all stage-split runs: ' + ', '.join(f'{k} {v}' for k, v in sorted(pairs.items(), key=lambda x: -x[1])))

ok = [r for r in split_rows if r['status'] == 'ok' and r['copy_s'] and r['kv_bytes']]
share = [float(r['copy_s']) / float(r['dst_ttft_s']) for r in ok if r['dst_ttft_s'] and float(r['dst_ttft_s']) > 0]
print(f"Copy time as share of the request's TTFT: median {100 * pct(share, .5):.0f}%, p95 {100 * pct(share, .95):.0f}%")
errs = [r['error'][:80] for r in split_rows if r['status'] != 'ok']
if errs:
    print('Failed splits: ' + '; '.join(sorted(set(errs))))

# least-squares fit copy_s = a + b * bytes
xs = [float(r['kv_bytes']) for r in ok]
ys = [float(r['copy_s']) for r in ok]
mx, my = st.mean(xs), st.mean(ys)
b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
a = my - b * mx
print(f"\nCopy fit, n={len(ok)}: copy_s = {a:.3f} + bytes / {1 / b / 1e6:.0f} MB/s   (router default: 0.53 + bytes / 247 MB/s, from idle-node copies)")
