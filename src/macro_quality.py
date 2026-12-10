#!/usr/bin/env python3
"""Macrobenchmark correctness checks (plan §5): a sanity gate on the requests, not a result.

  python src/macro_quality.py macro-score --url http://127.0.0.1:8080 -n 200      # on the c7a, during profiling
  python src/macro_quality.py macro-agree c7a.2xlarge-macro__Qwen2.5-Omni-3B-Q8_0 c7i.xlarge-macro__... m8g...

macro-score: VQA official accuracy and CoQA F1 (validation stories, one gold answer per turn, so
lower than the official multi-reference F1) on n trace-pool requests each (seeded sample), plus the
server's prompt-token count against the catalog estimate (|diff| <= max(3%, 10)). Near-zero VQA
accuracy means questions are paired with the wrong images.
macro-agree: from the profiling answers (macro_profile.py --save-answers) of the same inputs on every
node: exact-match rate, common-prefix length, answer lengths, cap hits (finish_reason 'length') and
the VQA/CoQA scores per node. Mismatches are investigated, not failures: AMD, Intel and ARM builds
are not bit-identical even at temperature 0.
Writes only to results/quality/macro/.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import statistics

import macro_config as C
import benchmark
from benchmark import append_rows, payload
import macro_core as core
from macro_core import ANSWERS_JSONL, request_with_text

OUT = Path("results/quality/macro")
SCORED = {"20": "vqav2", "21": "coqa"}


def catalog_by_cid():
    from loaders.catalog import _rows
    return {r["cid"]: r for r in _rows()}


def scorer(source):
    from catalog_sources import SOURCES
    return SOURCES[source].score


def macro_score(args):
    """Send n trace-pool VQA and CoQA requests, score the answers, check prompt tokens."""
    from loaders.catalog import CatalogDataset
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(f"{C.CATALOG_SEED}:quality")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    summary = []
    for run, source in SCORED.items():
        workload = "vqa" if run == "20" else "coqa"
        ds = CatalogDataset(workload, "trace")
        size = next(iter(ds.pools))
        pool = ds.pools[size][1:]   # index 0 is the warm-up request
        if run == "21":   # score CoQA on validation stories only (the model may have trained on train)
            pool = [r for r in pool if r["reference"].get("split") == "validation"]
        rows = rng.sample(pool, min(args.n, len(pool)))
        scores, token_bad, answers = [], 0, []
        for r in rows:
            rec = request_with_text(args.url, payload(ds, workload, size, r["index"]))
            s = scorer(source)(rec.get("answer", ""), r["reference"]) if rec["status"] == "ok" else 0.0
            est, server = r["prompt_tokens_est"], rec["prompt_tokens"]
            bad = server is None or abs(server - est) > max(0.03 * server, 10)
            token_bad += bad
            scores.append(s)
            answers.append({"run": run, "cid": r["cid"], "status": rec["status"], "answer": rec.get("answer"),
                            "score": s, "prompt_tokens_est": est, "prompt_tokens": server,
                            "output_tokens": rec["output_tokens"], "finish_reason": rec["finish_reason"]})
        with (OUT / f"answers-{stamp}.jsonl").open("a") as f:
            f.writelines(json.dumps(a) + "\n" for a in answers)
        summary.append({"timestamp_utc": stamp, "run": run, "metric": "vqa_accuracy" if run == "20" else "coqa_f1",
                        "n": len(rows), "mean": statistics.fmean(scores),
                        "token_mismatches": token_bad,
                        "median_output_tokens": statistics.median(a["output_tokens"] or 0 for a in answers)})
        print(f"{run} {summary[-1]['metric']}: {summary[-1]['mean']:.3f} over {len(rows)} requests; "
              f"{token_bad} prompt-token mismatches; median answer {summary[-1]['median_output_tokens']} tokens")
    append_rows(OUT / "scores.csv", list(summary[0]), summary)
    if any(s["token_mismatches"] for s in summary):
        raise SystemExit("prompt-token estimates disagree with the server: see catalog.py verify")


def read_answers(folder):
    path = benchmark.RESULTS_DIR / folder / ANSWERS_JSONL
    if not path.exists():
        raise SystemExit(f"{path} missing: profile with macro_profile.py --save-answers")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def prefix_len(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def macro_agree(args):
    """Cross-node agreement, answer lengths, cap hits and scores from the profiling answers."""
    OUT.mkdir(parents=True, exist_ok=True)
    catalog = catalog_by_cid()
    answers = {}
    for folder in args.profiles:
        for a in read_answers(folder):
            if a["output_mode"] == "natural" and str(a["concurrency"]) == "1" and a["status"] == "ok":
                answers.setdefault((a["run"], a["input"]), {})[folder] = a
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    per_run = defaultdict(lambda: {"inputs": 0, "exact": 0, "prefix": []})
    lengths = defaultdict(list)
    for (run, _), by_node in answers.items():
        for folder, a in by_node.items():
            lengths[(run, folder)].append(a)
        if len(by_node) < len(args.profiles):
            continue
        texts = [by_node[f]["answer"] or "" for f in args.profiles]
        stat = per_run[run]
        stat["inputs"] += 1
        stat["exact"] += len(set(texts)) == 1
        stat["prefix"].append(min(prefix_len(texts[0], t) for t in texts[1:]) if len(texts) > 1 else len(texts[0]))
    agree = [{"timestamp_utc": stamp, "run": run, "inputs": s["inputs"],
              "exact_match_rate": s["exact"] / s["inputs"] if s["inputs"] else None,
              "median_common_prefix_chars": statistics.median(s["prefix"]) if s["prefix"] else None}
             for run, s in sorted(per_run.items())]
    rows = []
    for (run, folder), items in sorted(lengths.items()):
        scores = [scorer(SCORED[run])(a["answer"] or "", catalog[a["cid"]]["reference"])
                  for a in items if run in SCORED and a.get("cid") in catalog]
        out = [a["output_tokens"] or 0 for a in items]
        rows.append({"timestamp_utc": stamp, "run": run, "profile": folder, "n": len(items),
                     "median_output_tokens": statistics.median(out), "max_output_tokens": max(out),
                     "cap_hit_rate": sum(a["finish_reason"] == "length" for a in items) / len(items),
                     "score": statistics.fmean(scores) if scores else None})
    append_rows(OUT / "agreement.csv", list(agree[0]) if agree else ["timestamp_utc"], agree)
    append_rows(OUT / "answer_lengths.csv", list(rows[0]), rows)
    for a in agree:
        print(f"run {a['run']}: {a['inputs']} inputs on all nodes, exact match {a['exact_match_rate']:.0%}, "
              f"median common prefix {a['median_common_prefix_chars']} chars")
    for r in rows:
        print(f"run {r['run']} {r['profile']}: n {r['n']}, median answer {r['median_output_tokens']} tokens, "
              f"cap hits {r['cap_hit_rate']:.0%}" + (f", score {r['score']:.3f}" if r["score"] is not None else ""))
    print(f"wrote {OUT}/agreement.csv and answer_lengths.csv")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("macro-score", help="VQA accuracy, CoQA F1 and prompt tokens on one node")
    s.add_argument("--url", default="http://127.0.0.1:8080")
    s.add_argument("-n", type=int, default=200, help="requests per dataset (default 200)")
    s.set_defaults(func=macro_score)
    s = sub.add_parser("macro-agree", help="cross-node agreement from profiling answers")
    s.add_argument("profiles", nargs="+", help=f"profile folders under {benchmark.RESULTS_DIR}")
    s.set_defaults(func=macro_agree)
    args = p.parse_args(argv)
    with core.active():   # PHASE1_RESULTS_DIR override (tests), runs 20-24 registered
        args.func(args)


if __name__ == "__main__":
    main()
