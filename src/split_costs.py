#!/usr/bin/env python3
"""Cost model from the split profiling results: summarizes the CSVs and reads them for a router.

  python src/split_costs.py split results/split/aws-p2      # alone.csv + split.csv -> costs.json
  python src/split_costs.py reuse results/split/aws-rep     # reuse.csv -> reuse_costs.json

Profiling scripts: src/split.py and src/split_repeat.py. Columns: docs/phase2-split.md.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from benchmark import OUTPUT_TOKENS, median
from split import ALONE_CSV, SPLIT_CSV, run_name
from split_repeat import REUSE_CSV, STATES

COSTS_JSON, REUSE_COSTS_JSON = "costs.json", "reuse_costs.json"
FILE_STATES = ("file_here", "file_other")   # states where the KV has to be fetched first


# helpers

def read_csv(path: Path) -> list[dict]:
    """All rows of a CSV file as dicts."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(rows: list[dict], field: str) -> list[float]:
    """The non-empty values of one column as floats."""
    return [float(r[field]) for r in rows if r.get(field) not in (None, "")]


def group_by(rows: list[dict], *fields: str) -> dict:
    """Rows grouped by the values of the given columns, in sorted key order."""
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[f] for f in fields)].append(r)
    return dict(sorted(groups.items()))


def fit_line(points: list[tuple[float, float]]) -> tuple[float, float] | None:
    """Least-squares (intercept, slope) through the points; None with fewer than two x values."""
    if len({x for x, _ in points}) < 2:
        return None
    mx = sum(x for x, _ in points) / len(points)
    my = sum(y for _, y in points) / len(points)
    slope = sum((x - mx) * (y - my) for x, y in points) / sum((x - mx) ** 2 for x, _ in points)
    return my - slope * mx, slope


def ms_to_s(ms: float | None) -> float | None:
    """Milliseconds to seconds, keeping None."""
    return ms / 1000 if ms is not None else None


# split: one request, prompt on one node and answer on another

def fit_link(rows: list[dict]) -> tuple[float, float | None]:
    """copy_s = latency + MB / speed over the copies of one pair: (latency s, MB/s)."""
    points = [(float(r["kv_bytes"]) / 1e6, float(r["copy_s"])) for r in rows]
    line = fit_line(points)
    if line is None:
        return 0.0, median([x for x, _ in points]) / median([y for _, y in points])
    if line[1] <= 0:   # copies too fast to see a size effect (e.g. same machine): latency only
        return median([y for _, y in points]), None
    return max(0.0, line[0]), 1 / line[1]


def summarize_split(folder: Path, mb_s_list: list[float]) -> None:
    """Write costs.json from alone.csv and split.csv, and print the comparison table."""
    alone = [r for r in read_csv(folder / ALONE_CSV) if r["status"] == "ok"]
    split = [r for r in read_csv(folder / SPLIT_CSV) if r["status"] == "ok"]
    if not alone:
        raise SystemExit(f"{folder / ALONE_CSV} has no ok rows")
    costs = {"label": folder.name, "model": alone[0]["model"], "output_tokens": OUTPUT_TOKENS,
             "nodes": {}, "pairs": {}}
    # 1. each node alone
    for (n, run), rows in group_by(alone, "node", "run").items():
        costs["nodes"].setdefault(n, {})[run] = {
            "e2e_s": median(fnum(rows, "e2e_s")), "prompt_s": median(fnum(rows, "prompt_s")),
            "decode_s": median(fnum(rows, "decode_s")),
            "prompt_tokens": median(fnum(rows, "prompt_tokens")),
            # encoder share of prompt_s; None unless the servers run the stage-profiling patch
            "encode_s": ms_to_s(median(fnum(rows, "encoding_ms"))),
            "request_bytes": median(fnum(rows, "request_bytes")), "requests": len(rows)}
    # 2. each split pair
    costs["kv_bytes_per_prompt_token"] = median(
        [float(r["kv_bytes"]) / float(r["prompt_tokens"]) for r in split if r["prompt_tokens"]])
    for (a, b), rows in group_by(split, "src", "dst").items():
        latency, speed = fit_link(rows)
        entry = {"save_restore_s": median([float(r["save_s"]) + float(r["restore_s"]) for r in rows]),
                 "copy_latency_s": latency, "copy_mb_s": speed, "runs": {}}
        for (run,), rs in group_by(rows, "run").items():
            entry["runs"][run] = {
                "split_s": median(fnum(rs, "split_s")), "prefill_s": median(fnum(rs, "src_prefill_s")),
                "src_encode_s": ms_to_s(median(fnum(rs, "src_encoding_ms"))),
                "continue_s": median(fnum(rs, "dst_continue_s")),
                "kv_mb": median(fnum(rs, "kv_bytes")) / 1e6, "copy_s": median(fnum(rs, "copy_s")),
                "dst_prompt_n": median(fnum(rs, "dst_prompt_n")), "requests": len(rs)}
        costs["pairs"][f"{a}->{b}"] = entry
    (folder / COSTS_JSON).write_text(json.dumps(costs, indent=1))
    print_split_table(SplitCosts(folder / COSTS_JSON), mb_s_list)
    print(f"\nwrote {folder / COSTS_JSON}")


class SplitCosts:
    """Reads costs.json: times of one request on idle nodes, alone or split."""
    def __init__(self, path: str | Path):
        self.c = json.loads(Path(path).read_text())

    def alone(self, node: str, run: str) -> float:
        """Seconds for the whole request on one node."""
        return self.c["nodes"][node][run]["e2e_s"]

    def split(self, src: str, dst: str, run: str, mb_s: float | None = None) -> float:
        """Seconds for the measured split, or with its copy replaced by one at mb_s MB/s."""
        pair = self.c["pairs"][f"{src}->{dst}"]
        r = pair["runs"][run]
        if mb_s is None:
            return r["split_s"]
        return r["split_s"] - r["copy_s"] + pair["copy_latency_s"] + r["kv_mb"] / mb_s

    def options(self, run: str, mb_s: float | None = None) -> list[tuple[str, float]]:
        """Every option for a workload, fastest first."""
        opts = [(n, self.alone(n, run)) for n in self.c["nodes"] if run in self.c["nodes"][n]]
        for pair, p in self.c["pairs"].items():
            if run in p["runs"]:
                a, b = pair.split("->")
                opts.append((pair, self.split(a, b, run, mb_s)))
        return sorted(opts, key=lambda o: o[1])


def print_split_table(c: SplitCosts, mb_s_list: list[float]) -> None:
    """Print seconds per request for each node alone and each split, and the best option."""
    nodes, pairs = list(c.c["nodes"]), list(c.c["pairs"])
    runs = sorted({r for n in nodes for r in c.c["nodes"][n]})
    print("\nSeconds per request, one at a time: each node alone, then each split src->dst")
    print(f"  {'':<12}" + "".join(f"{h[:22]:>24}" for h in nodes + pairs) + f"{'best':>26}")
    for r in runs:
        cells = [c.c["nodes"][n].get(r, {}).get("e2e_s") for n in nodes]
        cells += [c.c["pairs"][p]["runs"].get(r, {}).get("split_s") for p in pairs]
        shown = "".join(f"{v:>24.1f}" if v is not None else f"{'-':>24}" for v in cells)
        print(f"  {run_name(r):<12}{shown}{c.options(r)[0][0][:22]:>26}")
    for p in pairs:
        e = c.c["pairs"][p]
        speed = f"{e['copy_mb_s']:.0f} MB/s" if e["copy_mb_s"] else "too fast to fit"
        print(f"  {p}: save + restore {e['save_restore_s']:.2f} s, "
              f"copy {e['copy_latency_s']:.2f} s + MB / {speed}")
    if c.c["kv_bytes_per_prompt_token"]:
        print(f"  KV cache: {c.c['kv_bytes_per_prompt_token'] / 1e3:.1f} KB per prompt token")
    for mb_s in mb_s_list:
        print(f"\nIf the copy ran at {mb_s:g} MB/s ({mb_s * 8:g} Mbit/s), best option per workload:")
        for r in runs:
            opts = c.options(r, mb_s)
            runner_up = f"   (next: {opts[1][0]} {opts[1][1]:.1f} s)" if len(opts) > 1 else ""
            print(f"  {run_name(r):<12} {opts[0][0]:<34} {opts[0][1]:6.1f} s{runner_up}")


# reuse: follow-up requests, by where the context's KV cache is

def summarize_reuse(folder: Path) -> None:
    """Write reuse_costs.json from reuse.csv and print seconds per follow-up by KV state."""
    rows = [r for r in read_csv(folder / REUSE_CSV) if r["status"] == "ok"]
    if not rows:
        raise SystemExit(f"{folder / REUSE_CSV} has no ok rows")
    costs = {"label": folder.name, "model": rows[0]["model"], "output_tokens": OUTPUT_TOKENS,
             "nodes": {}}
    # 1. medians per node, workload and KV state
    for (node, run, state), rs in group_by(rows, "node", "run", "state").items():
        entry = costs["nodes"].setdefault(node, {"runs": {}, "acquire": {}})
        cell = entry["runs"].setdefault(run, {"kv_mb": median(fnum(rs, "kv_bytes")) / 1e6, "states": {}})
        cell["states"][state] = {
            "request_s": median(fnum(rs, "request_s")), "acquire_s": median(fnum(rs, "acquire_s")),
            "prompt_s": median(fnum(rs, "prompt_s")), "decode_s": median(fnum(rs, "decode_s")),
            "prompt_n": median(fnum(rs, "prompt_n")),
            "prompt_tokens": median(fnum(rs, "prompt_tokens")),
            "neighbour_max_gap_s": median(fnum(rs, "neighbour_max_gap_s")),
            "neighbour_base_gap_s": median(fnum(rs, "neighbour_base_gap_s")), "requests": len(rs)}
    # 2. per node and state, time to fetch the KV as a line against its size
    for (node, state), rs in group_by(rows, "node", "state").items():
        if state not in FILE_STATES:
            continue
        points = [(float(r["kv_bytes"]) / 1e6, float(r["acquire_s"])) for r in rs]
        latency, s_per_mb = fit_line(points) or (0.0, 0.0)
        if s_per_mb <= 0:   # too fast to see a size effect: latency only
            latency, s_per_mb = median([y for _, y in points]), 0.0
        costs["nodes"][node]["acquire"][state] = {"latency_s": max(0.0, latency),
                                                  "s_per_mb": s_per_mb}
    (folder / REUSE_COSTS_JSON).write_text(json.dumps(costs, indent=1))
    print_reuse_table(costs)
    print(f"\nwrote {folder / REUSE_COSTS_JSON}")


def print_reuse_table(costs: dict) -> None:
    """Print seconds per follow-up for each workload and KV state on each node."""
    for node, entry in costs["nodes"].items():
        print(f"\n{node}: seconds per follow-up, by where the context's KV cache is")
        print(f"  {'':<14}{'KV MB':>8}" + "".join(f"{state:>12}" for state in STATES))
        for run, cell in entry["runs"].items():
            times = [cell["states"].get(state, {}).get("request_s") for state in STATES]
            shown = "".join(f"{t:>12.1f}" if t is not None else f"{'-':>12}" for t in times)
            print(f"  {run_name(run):<14}{cell['kv_mb']:>8.1f}{shown}")
        for state, fit in entry["acquire"].items():
            print(f"  fetch KV, {state}: {fit['latency_s']:.2f} s "
                  f"+ {fit['s_per_mb'] * 1000:.2f} ms per MB")


class ReuseCosts:
    """Reads reuse_costs.json: the cost of a follow-up on a node for each KV state."""
    def __init__(self, path: str | Path):
        self.c = json.loads(Path(path).read_text())

    def follow_up(self, node: str, run: str, state: str) -> float:
        """Measured seconds for a follow-up of a workload with the KV in the given state."""
        return self.c["nodes"][node]["runs"][run]["states"][state]["request_s"]

    def acquire(self, node: str, state: str, kv_mb: float) -> float:
        """Seconds to get a KV of kv_mb MB into the node's slot from a file here or elsewhere."""
        fit = self.c["nodes"][node]["acquire"].get(state)
        return fit["latency_s"] + fit["s_per_mb"] * kv_mb if fit else 0.0


def main() -> None:
    """Parse the command line and write the chosen cost file."""
    parser = argparse.ArgumentParser(description="Cost model from the split profiling results.")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("split", help="alone.csv + split.csv -> costs.json and the comparison table")
    s.add_argument("folder", type=Path)
    s.add_argument("--mb-s", type=float, nargs="*", default=[125, 12.5, 2.5],
                   help="also show the best option if copies ran at these MB/s")
    r = sub.add_parser("reuse", help="reuse.csv -> reuse_costs.json and the table")
    r.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.command == "split":
        summarize_split(args.folder, args.mb_s)
    else:
        summarize_reuse(args.folder)


if __name__ == "__main__":
    main()
