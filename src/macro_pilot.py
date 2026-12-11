#!/usr/bin/env python3
"""The team's conversation pilot (profile_reuse.py) on the mixed team manifest, one node per process.

  python src/macro_pilot.py run     # 3 nodes in parallel -> results/macro-team-mixed/pilot/<node>/
  python src/macro_pilot.py merge   # -> results/macro-team-mixed/pilot/pilot.csv + capabilities.json

profile_reuse probes nodes one after another (over an hour for 20 stories); here each node gets its
own process, node file (one node of core.view_file(--nodes)) and output folder. Each process runs
profile_reuse.main inside macro_core.active(), so the `coqa` dataset (run 25) is registered.
profile_reuse refuses a folder that already holds a pilot: a rerun needs a new --out-dir; never
delete a finished pilot. Start the servers with CACHE_RAM=0 (the pilot's --cache-ram-zero).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import macro_config as C

SRC = Path(__file__).resolve().parent


def node_names(nodes_path):
    return list(json.loads(Path(nodes_path).read_text()))


def one_node(args):
    """(child process) profile_reuse.main for one node of --nodes, inside macro mode."""
    import macro_core as core
    import profile_reuse
    with core.active():
        view = json.loads(core.view_file(args.nodes).read_text())
        if args.node not in view:
            raise SystemExit(f"{args.nodes}: no node {args.node!r}")
        path = core.view_root() / f"pilot-node-{args.node}.json"
        path.write_text(json.dumps({args.node: view[args.node]}, indent=1))
        old = sys.argv
        sys.argv = ["profile_reuse.py", "--nodes", str(path), "--manifest", str(args.manifest),
                    "--out-dir", str(Path(args.out_dir) / args.node), "--cache-ram-zero", "--output", args.output]
        try:
            profile_reuse.main()
        finally:
            sys.argv = old


def run(args):
    """One child per node, all at once; fails if any child fails (its folder says why)."""
    procs = {}
    for name in node_names(args.nodes):
        cmd = [sys.executable, str(SRC / "macro_pilot.py"), "node", "--node", name, "--nodes", str(args.nodes),
               "--manifest", str(args.manifest), "--out-dir", str(args.out_dir), "--output", args.output]
        print("start:", " ".join(cmd), flush=True)
        procs[name] = subprocess.Popen(cmd)
    failed = [name for name, p in procs.items() if p.wait() != 0]
    if failed:
        raise SystemExit(f"pilot failed on {', '.join(failed)}: see {args.out_dir}/<node>/capabilities.json")
    print(f"pilot done on {len(procs)} nodes: now `macro_pilot.py merge --out-dir {args.out_dir}`")


def merge(args):
    """Concatenate the per-node pilot.csv files and merge their capabilities.json into --out-dir."""
    out = Path(args.out_dir)
    names = node_names(args.nodes)
    if any((out / f).exists() for f in ("pilot.csv", "capabilities.json")):
        raise SystemExit(f"{out} already holds a merged pilot")
    header, rows, caps = None, [], {}
    for name in names:
        folder = out / name
        if not (folder / "pilot.csv").exists() or not (folder / "capabilities.json").exists():
            raise SystemExit(f"{folder}: no pilot.csv / capabilities.json (run `macro_pilot.py run` first)")
        with (folder / "pilot.csv").open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if header is not None and reader.fieldnames != header:
                raise SystemExit(f"{folder}/pilot.csv: header differs from the other nodes")
            header = reader.fieldnames
            rows += list(reader)
        part = json.loads((folder / "capabilities.json").read_text())
        if set(part) != {name}:
            raise SystemExit(f"{folder}/capabilities.json: expected only node {name!r}, got {sorted(part)}")
        caps.update(part)
    errors = {n: c["error"] for n, c in caps.items() if "error" in c}
    if errors:
        raise SystemExit(f"pilot errors: {errors}")
    if not any(c.get("slot_control") for c in caps.values()) and not args.allow_no_slot_control:
        raise SystemExit("no node verified slot control: the prefix policies would get no warm credit")
    with (out / "pilot.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, header)
        w.writeheader()
        w.writerows(rows)
    (out / "capabilities.json").write_text(json.dumps(caps, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out / 'pilot.csv'} ({len(rows)} rows) and capabilities.json; slot_control: "
          + ", ".join(f"{n}={c.get('slot_control')}" for n, c in caps.items()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, func, text in (("run", run, "pilot every node in parallel"), ("merge", merge, "merge the node pilots"),
                             ("node", one_node, "(internal) pilot one node")):
        s = sub.add_parser(name, help=text)
        s.add_argument("--nodes", default=str(C.NODES_AMX))
        s.add_argument("--out-dir", default=str(C.PILOT_OUT))
        if name != "merge":
            s.add_argument("--manifest", default=str(C.TEAM_MANIFEST_DIR / "manifest.jsonl"))
            s.add_argument("--output", choices=("natural", "fixed"), default="natural")
        if name == "node":
            s.add_argument("--node", required=True)
        if name == "merge":
            s.add_argument("--allow-no-slot-control", action="store_true",
                           help="mock tests only: merge although no node verified slot control")
        s.set_defaults(func=func)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
