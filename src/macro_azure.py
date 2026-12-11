#!/usr/bin/env python3
"""Arrival times from the Azure LLM Inference Trace 2023 (Conversation stream), taken as Preble does.

  python src/macro_azure.py fetch     # download to dataset/azure/, refused unless the sha256 matches
  python src/macro_azure.py convert   # -> dataset/azure/azure2023-conv-seconds.csv (column t_s) + .json

Preble (WukLab/preble @ 1a35eae, benchmarks/benchmark_workload_gen.py: load_realistic_send_out_times)
makes the times relative to the first row, drops rows at relative time 0, and makes them relative
again to the first row kept; `convert` does exactly that. `macro_trace.py make --arrivals azure` then
takes N + 1 consecutive arrivals from --azure-offset (Preble's 200) and scales them by one constant
(tracegen.arrivals_from_replay). The trace gives timing only: request bodies come from the catalog.
Source: https://github.com/Azure/AzurePublicDataset (AzureLLMInferenceDataset2023.md), CC-BY-4.0.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import urllib.request

import macro_config as C


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def fetch(args):
    """Download the Conversation file; refuse it (nothing written) unless its sha256 is the pinned one."""
    spec = C.AZURE_2023
    dest = Path(args.dir) / spec["file"]
    if dest.exists() and sha256(dest.read_bytes()) == spec["sha256"]:
        print(f"{dest} already present (sha256 ok)")
        return
    with urllib.request.urlopen(spec["url"], timeout=60) as response:
        data = response.read()
    check(data, spec["sha256"], spec["url"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(f"wrote {dest} ({len(data):,} B, sha256 ok)")


def check(data, want, where):
    got = sha256(data)
    if got != want:
        raise SystemExit(f"{where}: sha256 {got[:12]} != pinned {want[:12]}; refusing the file")


def parse_time(text):
    """'2023-11-16 18:15:46.6805900' (7 fractional digits, no timezone) -> datetime."""
    head, dot, frac = text.strip().partition(".")
    return datetime.fromisoformat(head + (dot + frac[:6] if dot else ""))


def relative_seconds(stamps):
    """Preble's step 2: relative to the first row, rows at 0 dropped, relative to the first row kept."""
    times = [parse_time(s) for s in stamps]
    if any(b < a for a, b in zip(times, times[1:])):
        raise SystemExit("Azure timestamps are not in non-decreasing order")
    rel = [(t - times[0]).total_seconds() for t in times]
    kept = [t for t in rel if t != 0]
    if not kept:
        raise SystemExit("no Azure arrivals after the first timestamp")
    return [t - kept[0] for t in kept]


def convert(args):
    src = Path(args.source)
    data = src.read_bytes()
    check(data, C.AZURE_2023["sha256"], src)
    rows = list(csv.DictReader(data.decode("utf-8").splitlines()))
    seconds = relative_seconds([r["TIMESTAMP"] for r in rows])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_s"])
        w.writerows([f"{t:.6f}"] for t in seconds)
    meta = {"source_url": C.AZURE_2023["url"], "source_sha256": C.AZURE_2023["sha256"],
            "source_rows": len(rows), "dropped_rows": len(rows) - len(seconds), "rows": len(seconds),
            "method": "Preble load_realistic_send_out_times step 2 (relative, zero rows dropped, re-based)"}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out}: {len(seconds):,} arrivals ({meta['dropped_rows']} dropped), span {seconds[-1]:.1f} s")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("fetch", help="download the 2023 Conversation trace (sha256-checked)")
    s.add_argument("--dir", default=str(C.AZURE_DIR))
    s.set_defaults(func=fetch)
    s = sub.add_parser("convert", help="write the seconds file used by macro_trace --arrivals azure")
    s.add_argument("--source", default=str(C.AZURE_DIR / C.AZURE_2023["file"]))
    s.add_argument("--out", default=str(C.AZURE_SECONDS))
    s.set_defaults(func=convert)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
