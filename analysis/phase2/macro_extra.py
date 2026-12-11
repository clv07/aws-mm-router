#!/usr/bin/env python3
"""Extra local analyses and acceptance checks (adaptations.md D.2, D.3): kv, chunked, check.

Standard library only; reads CSVs with csv.DictReader.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
import csv
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import macro_config as C  # noqa: E402

SLO_COLS = ("overall_slo_met", "ttft_slo_met", "tpot_slo_met", "completion_slo_met")
EXPECTED_SLOWDOWN = {"c7a.2xlarge": 1.031, "c7i.2xlarge": 1.225, "m8g.xlarge": 1.891}
CATALOG_PREFIX = "9562005389c6"


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def pct_met(rows, col):
    return 100.0 * sum(r.get(col) == "True" for r in rows) / len(rows) if rows else None


def slo_metrics(rows):
    return {
        "n": len(rows),
        "overall_pct": pct_met(rows, "overall_slo_met"),
        "ttft_pct": pct_met(rows, "ttft_slo_met"),
        "tpot_pct": pct_met(rows, "tpot_slo_met"),
        "completion_pct": pct_met(rows, "completion_slo_met"),
    }


def percentile(values, q):
    xs = sorted(values)
    if not xs:
        return None
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def num(val):
    if val in (None, ""):
        return None
    return float(val)


def group_runs(rows, n_trace, include_partial=False):
    """Group rows by (policy, run_id), checking completeness against n_trace."""
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["policy"], r["run_id"])].append(r)
    runs = []
    for (policy, run_id), rs in sorted(grouped.items()):
        complete = len(rs) == n_trace
        if not complete and not include_partial:
            raise SystemExit(
                f"{policy} run_id={run_id} is incomplete: {len(rs)} rows != trace {n_trace} "
                f"(pass --include-partial to include)"
            )
        label_id = run_id if complete else f"{run_id} (partial)"
        runs.append((policy, run_id, label_id, rs))
    return runs


def _is_true_flag(val):
    if val in (None, ""):
        return False
    s = str(val).strip().lower()
    if s == "true":
        return True
    if s == "false":
        return False
    try:
        return float(s) >= 0.95
    except ValueError:
        return False


# ---------------------------------------------------------------- kv

def kv_cmd(args):
    base = Path(args.dir)
    trace = read_csv(args.trace)
    n_trace = len(trace)
    followup_ids = {q["id"] for q in trace if str(q.get("is_followup", "")) == "1"}
    req_rows = read_csv(base / "requests.csv")
    runs = group_runs(req_rows, n_trace, args.include_partial)
    if args.run_id:
        wanted = set(args.run_id)
        runs = [r for r in runs if r[1] in wanted]
    by_policy = defaultdict(list)
    for item in runs:
        by_policy[item[0]].append(item)
    dups = [p for p, items in by_policy.items() if len(items) > 1]
    if dups:
        raise SystemExit(f"multiple runs for policy {', '.join(sorted(dups))}; pass --run-id to pick one")

    reuse_rows = read_csv(base / "requests_reuse.csv") if (base / "requests_reuse.csv").exists() else []
    summary_rows = read_csv(base / "reuse_summary.csv") if (base / "reuse_summary.csv").exists() else []
    summary_by = {(r["policy"], r["run_id"]): r for r in summary_rows}
    reuse_by = defaultdict(list)
    for r in reuse_rows:
        reuse_by[(r["policy"], r["run_id"])].append(r)

    slo_out, reuse_out = [], []
    slo_lookup = {}
    hit_lookup = {}
    for policy, run_id, label_id, rs in runs:
        groups = {
            "all": rs,
            "followup": [r for r in rs if r["id"] in followup_ids],
            "other": [r for r in rs if r["id"] not in followup_ids],
        }
        for gname in ("all", "followup", "other"):
            m = slo_metrics(groups[gname])
            row = {"policy": policy, "run_id": label_id, "group": gname, **m}
            slo_out.append(row)
            slo_lookup[(policy, gname)] = row

        sr = summary_by.get((policy, run_id), {})
        rrs = reuse_by.get((policy, run_id), [])
        req_by_id = {r["id"]: r for r in rs}
        f_reuse = [r for r in rrs if str(r.get("is_followup", "")) == "1" or r["id"] in followup_ids]
        cached_vals = [float(r["cached_prompt_tokens"]) for r in f_reuse if r.get("cached_prompt_tokens") not in (None, "")]
        f_ttfts = [
            float(req_by_id[r["id"]]["ttft_s"])
            for r in f_reuse
            if r["id"] in req_by_id and req_by_id[r["id"]].get("ttft_s") not in (None, "")
            and req_by_id[r["id"]].get("status") == "ok"
        ]
        hit_rate = num(sr.get("cache_hit_rate"))
        hit_lookup[policy] = hit_rate
        reuse_out.append({
            "policy": policy,
            "run_id": label_id,
            "followups": sr.get("followups", len(groups["followup"])),
            "warm_dispatch_rate": sr.get("warm_dispatch_rate", ""),
            "cache_hit_rate": sr.get("cache_hit_rate", ""),
            "hit_precision": sr.get("hit_precision", ""),
            "token_hit_ratio": sr.get("token_hit_ratio", ""),
            "median_ttft_hit_s": sr.get("median_ttft_hit_s", ""),
            "median_ttft_miss_s": sr.get("median_ttft_miss_s", ""),
            "median_cached_tokens": median(cached_vals) if cached_vals else "",
            "p95_followup_ttft_s": percentile(f_ttfts, 0.95) if f_ttfts else "",
        })

    vs_out = []
    if "stage" in by_policy:
        stage_hit = hit_lookup.get("stage")
        for policy, run_id, label_id, _rs in runs:
            if policy == "stage":
                continue
            pol_hit = hit_lookup.get(policy)
            d_hit = (pol_hit - stage_hit) if (pol_hit is not None and stage_hit is not None) else ""
            for gname in ("all", "followup"):
                a, b = slo_lookup[(policy, gname)], slo_lookup[("stage", gname)]
                vs_out.append({
                    "policy": policy,
                    "run_id": label_id,
                    "group": gname,
                    "d_overall_pct": a["overall_pct"] - b["overall_pct"],
                    "d_ttft_pct": a["ttft_pct"] - b["ttft_pct"],
                    "d_tpot_pct": a["tpot_pct"] - b["tpot_pct"],
                    "d_completion_pct": a["completion_pct"] - b["completion_pct"],
                    "d_cache_hit_rate": d_hit,
                })

    out = Path(args.out)
    write_csv(out / "kv_slo.csv",
              ["policy", "run_id", "group", "n", "overall_pct", "ttft_pct", "tpot_pct", "completion_pct"],
              slo_out)
    write_csv(out / "kv_reuse.csv",
              ["policy", "run_id", "followups", "warm_dispatch_rate", "cache_hit_rate", "hit_precision",
               "token_hit_ratio", "median_ttft_hit_s", "median_ttft_miss_s", "median_cached_tokens",
               "p95_followup_ttft_s"],
              reuse_out)
    write_csv(out / "kv_vs_stage.csv",
              ["policy", "run_id", "group", "d_overall_pct", "d_ttft_pct", "d_tpot_pct", "d_completion_pct",
               "d_cache_hit_rate"],
              vs_out)


# ---------------------------------------------------------------- chunked

def _extract_ref_runs(path, policy, expected_ids, n_trace):
    rows = read_csv(path)
    by_id = defaultdict(list)
    for r in rows:
        if r.get("run_id") in expected_ids and r.get("policy") == policy:
            by_id[r["run_id"]].append(r)
    out = []
    for rid in expected_ids:
        rs = by_id.get(rid)
        if not rs:
            raise SystemExit(f"{path}: missing reference {policy} run_id {rid}")
        if len(rs) != n_trace:
            raise SystemExit(f"{path}: reference {policy} run_id {rid} has {len(rs)} rows, expected {n_trace}")
        out.append((rid, rs))
    return out


def chunked_cmd(args):
    trace = read_csv(args.trace)
    n_trace = len(trace)
    modalities = sorted({q["modality"] for q in trace})
    groups = ["all", *modalities]

    chunked_rows = read_csv(Path(args.chunked) / "requests.csv")
    chunked_runs = group_runs(chunked_rows, n_trace, args.include_partial)

    ref_ect = _extract_ref_runs(args.ref_ect, "ect", C.REF_RUNS["ect"], n_trace)
    ref_stage = _extract_ref_runs(args.ref_stage, "stage", C.REF_RUNS["stage"], n_trace)

    slo_out = []
    # (policy, condition, group) -> list of overall_pct per run
    overall_by = defaultdict(list)
    chunked_by_policy = defaultdict(list)
    for policy, _rid, label_id, rs in chunked_runs:
        chunked_by_policy[policy].append((label_id, rs))
        for g in groups:
            sub = rs if g == "all" else [r for r in rs if r["modality"] == g]
            m = slo_metrics(sub)
            slo_out.append({"policy": policy, "condition": "chunked", "run_id": label_id, "group": g, **m})
            overall_by[(policy, "chunked", g)].append(m["overall_pct"])

    ref_runs_by_policy = {"ect": ref_ect, "stage": ref_stage}
    for policy, rlist in ref_runs_by_policy.items():
        for rid, rs in rlist:
            for g in groups:
                sub = rs if g == "all" else [r for r in rs if r["modality"] == g]
                m = slo_metrics(sub)
                slo_out.append({"policy": policy, "condition": "unchunked", "run_id": rid, "group": g, **m})
                overall_by[(policy, "unchunked", g)].append(m["overall_pct"])

    gap_out = []
    for g in groups:
        ect_u = overall_by[("ect", "unchunked", g)][0]
        st_u1, st_u2 = overall_by[("stage", "unchunked", g)]
        g_u1 = st_u1 - ect_u
        g_u2 = st_u2 - ect_u
        g_um = (g_u1 + g_u2) / 2.0
        ect_c_list = overall_by.get(("ect", "chunked", g), [])
        st_c_list = overall_by.get(("stage", "chunked", g), [])
        if ect_c_list and st_c_list:
            g_c = (sum(st_c_list) / len(st_c_list)) - (sum(ect_c_list) / len(ect_c_list))
            g_chg = g_c - g_um
        else:
            g_c = g_chg = ""
        gap_out.append({
            "group": g,
            "gap_unchunked_run1": g_u1,
            "gap_unchunked_run2": g_u2,
            "gap_unchunked_mean": g_um,
            "gap_chunked": g_c,
            "gap_change": g_chg,
        })

    paired_out = []
    for policy in ("ect", "stage"):
        for _cid, crs in chunked_by_policy.get(policy, []):
            c_by_id = {r["id"]: r for r in crs}
            for ref_rid, urs in ref_runs_by_policy[policy]:
                u_by_id = {r["id"]: r for r in urs}
                common_ok = [
                    (c_by_id[k], u_by_id[k])
                    for k in sorted(set(c_by_id) & set(u_by_id), key=int)
                    if c_by_id[k].get("status") == "ok" and u_by_id[k].get("status") == "ok"
                ]
                for g in groups:
                    pairs = common_ok if g == "all" else [(c, u) for c, u in common_ok if c["modality"] == g]
                    d_ttft = [
                        float(c["ttft_s"]) - float(u["ttft_s"])
                        for c, u in pairs
                        if c.get("ttft_s") not in (None, "") and u.get("ttft_s") not in (None, "")
                    ]
                    d_tpot = [
                        float(c["tpot_ms"]) - float(u["tpot_ms"])
                        for c, u in pairs
                        if c.get("tpot_ms") not in (None, "") and u.get("tpot_ms") not in (None, "")
                    ]
                    paired_out.append({
                        "policy": policy,
                        "ref_run_id": ref_rid,
                        "group": g,
                        "n_pairs": len(pairs),
                        "median_d_ttft_s": median(d_ttft) if d_ttft else "",
                        "median_d_tpot_ms": median(d_tpot) if d_tpot else "",
                    })

    out = Path(args.out)
    write_csv(out / "chunked_slo.csv",
              ["policy", "condition", "run_id", "group", "n", "overall_pct", "ttft_pct", "tpot_pct",
               "completion_pct"],
              slo_out)
    write_csv(out / "chunked_gap.csv",
              ["group", "gap_unchunked_run1", "gap_unchunked_run2", "gap_unchunked_mean", "gap_chunked",
               "gap_change"],
              gap_out)
    write_csv(out / "chunked_paired.csv",
              ["policy", "ref_run_id", "group", "n_pairs", "median_d_ttft_s", "median_d_tpot_ms"],
              paired_out)


# ---------------------------------------------------------------- check

def check_cmd(args):
    out_dir = Path(args.out_dir)
    trace = read_csv(args.trace)
    n_trace = len(trace)
    from macro_run import read_requests
    # One folder can hold several traces (the team tier: loads 1.0 and 1.4): check this trace's runs.
    rows = [r for r in read_requests(out_dir) if r.get("trace") == Path(args.trace).stem]
    results = []

    def record(ok, label, detail=""):
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'} {label}" + (f": {detail}" if detail else ""))

    # 1. Row counts per run_id
    by_run = defaultdict(list)
    for r in rows:
        by_run[(r.get("policy", ""), r.get("run_id", ""))].append(r)
    bad_counts = [f"{p}:{rid}={len(rs)}/{n_trace}" for (p, rid), rs in sorted(by_run.items()) if len(rs) != n_trace]
    record(bool(rows) and not bad_counts, "row_counts",
           "no rows" if not rows else ", ".join(bad_counts) or f"{len(by_run)} runs x {n_trace}")

    # 2. ok share >= 98%
    bad_ok = []
    for (p, rid), rs in sorted(by_run.items()):
        share = sum(r.get("status") == "ok" for r in rs) / len(rs)
        if share < 0.98:
            bad_ok.append(f"{p}:{rid}={share:.1%}")
    record(bool(rows) and not bad_ok, "ok_share", ", ".join(bad_ok) or ">= 98%")

    # 3. catalog_sha256 prefix
    shas = {r.get("catalog_sha256", "") for r in rows if r.get("catalog_sha256")}
    if shas:
        bad_shas = sorted(s for s in shas if not s.startswith(CATALOG_PREFIX))
        record(not bad_shas, "catalog_sha256", ", ".join(bad_shas) or CATALOG_PREFIX)

    # 4. Run-20 VQA output median <= 5
    vqa_outs = [float(r["output_tokens"]) for r in rows
                if r.get("run") == "20" and r.get("modality") == "vqa" and r.get("status") == "ok"
                and r.get("output_tokens") not in (None, "")]
    if vqa_outs:
        med_out = median(vqa_outs)
        record(med_out <= 5, "run_20_output_median", f"median={med_out}")

    # 5. splits.csv
    splits_path = out_dir / "splits.csv"
    if splits_path.exists():
        this_trace = {r.get("run_id") for r in rows}
        srows = [s for s in read_csv(splits_path) if s.get("run_id") in this_trace]
        bad_splits = [
            s.get("id", "?")
            for s in srows
            if s.get("restored") != "True" or num(s.get("dst_prompt_n")) != 1
        ]
        # No transfer in this trace's runs is a valid stage-split result (the other load may have some).
        record(not bad_splits, "splits",
               "no transfers in this trace's runs" if not srows
               else f"bad ids: {bad_splits}" if bad_splits else f"{len(srows)} ok")

    # 6. --logs: only *_<run_id>.log for run_ids in requests.csv; stage* runs must have STAGE_START
    if args.logs:
        logs_dir = Path(args.logs)
        run_ids = sorted({r.get("run_id") for r in rows if r.get("run_id")})
        logs_by_run = {rid: sorted(logs_dir.glob(f"*_{rid}.log")) for rid in run_ids}
        bad_warn = []
        found_slowdown = []
        bad_slowdown = []
        has_stage_start = defaultdict(bool)
        for rid in run_ids:
            for lf in logs_by_run[rid]:
                text = lf.read_text(encoding="utf-8", errors="replace")
                for line in text.splitlines():
                    if "STAGE_TABLE_ESTIMATED" in line or "DECODE_SLOWDOWN_DEFAULT" in line:
                        bad_warn.append(f"{lf.name}: {line.strip()}")
                    if "STAGE_START" in line:
                        has_stage_start[rid] = True
                    m = re.search(r"STAGE_START\b.*decode_slowdown=(\{[^}]*\})", line)
                    if m:
                        found_slowdown.append(lf.name)
                        parsed = ast.literal_eval(m.group(1))
                        for node, exp in EXPECTED_SLOWDOWN.items():
                            val = parsed.get(node)
                            if val is None or round(float(val), 3) != exp:
                                bad_slowdown.append(f"{lf.name}:{node}={val} (expected {exp})")
        stage_runs = [(p, rid) for (p, rid) in sorted(by_run) if p.startswith("stage")]
        missing_stage = []
        for p, rid in stage_runs:
            if not logs_by_run.get(rid):
                missing_stage.append(f"{p}:{rid} missing *_{rid}.log")
            elif not has_stage_start[rid]:
                missing_stage.append(f"{p}:{rid} missing STAGE_START")
        if stage_runs:
            record(not missing_stage, "stage_logs", "; ".join(missing_stage) or f"{len(stage_runs)} ok")
        record(not bad_warn, "log_warnings", "; ".join(bad_warn) or "none")
        if found_slowdown:
            record(not bad_slowdown, "decode_slowdown", "; ".join(bad_slowdown) or "matched AMX matrix")

    # 7. KV reuse_summary.csv
    reuse_sum_path = out_dir / "reuse_summary.csv"
    if reuse_sum_path.exists():
        rsrows = read_csv(reuse_sum_path)
        bad_rep = [f"{r.get('policy')}:{r.get('counts_reported')}" for r in rsrows
                   if not _is_true_flag(r.get("counts_reported"))]
        record(bool(rsrows) and not bad_rep, "counts_reported", ", ".join(bad_rep) or "all true")
        rates = {r.get("policy"): num(r.get("cache_hit_rate")) for r in rsrows}
        if "stage" in rates and rates["stage"] is not None:
            bad_hits = [
                f"{p}={rates[p]} <= stage={rates['stage']}"
                for p in ("stage-prefix", "stage-both")
                if p in rates and (rates[p] is None or rates[p] <= rates["stage"])
            ]
            record(not bad_hits, "kv_hit_rate_vs_stage", "; ".join(bad_hits) or "strictly higher")

    if not all(results):
        raise SystemExit(1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("kv", help="live KV-cache ablation tables (A.3)")
    s.add_argument("--dir", required=True)
    s.add_argument("--trace", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--run-id", nargs="+")
    s.add_argument("--include-partial", action="store_true")
    s.set_defaults(func=kv_cmd)

    s = sub.add_parser("chunked", help="chunked prefill vs unchunked tables (C.3)")
    s.add_argument("--chunked", required=True)
    s.add_argument("--ref-ect", required=True)
    s.add_argument("--ref-stage", required=True)
    s.add_argument("--trace", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--include-partial", action="store_true")
    s.set_defaults(func=chunked_cmd)

    s = sub.add_parser("check", help="D.2 acceptance checks on output files and logs")
    s.add_argument("out_dir")
    s.add_argument("--trace", required=True)
    s.add_argument("--logs")
    s.set_defaults(func=check_cmd)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
