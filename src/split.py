#!/usr/bin/env python3
"""Split profiling: prompt on one node, answer on another, with the KV cache moved in between.

  python src/split.py run --nodes nodes.aws.json --label aws-p2 --transport direct
  python src/split_costs.py split results/split/aws-p2          # -> costs.json for the routers

Method and columns: docs/phase2-split.md. Follow-ups that reuse a KV cache: src/split_repeat.py.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

import requests

from benchmark import OUTPUT_TOKENS, RUNS, TIMEOUT_SECONDS, append_rows, payload, server_info

OUT_DIR = Path("results/split")
ALONE_FIELDS = ["run_id", "timestamp_utc", "label", "node", "model", "run", "modality", "size", "input",
                "repeat", "status", "error", "request_bytes", "response_bytes", "e2e_s", "prompt_tokens",
                "prompt_n", "prompt_s", "encoding_ms", "decode_s", "decode_tok_s", "output_tokens"]
SPLIT_FIELDS = ["run_id", "timestamp_utc", "label", "src", "dst", "model", "run", "modality", "size",
                "input", "repeat", "status", "error", "prompt_tokens", "src_prompt_n", "src_prefill_s",
                "src_prompt_s", "src_encoding_ms", "save_s", "kv_bytes", "copy_s", "restore_s",
                "dst_continue_s", "dst_prompt_n", "dst_encoding_ms", "dst_decode_s", "dst_decode_tok_s",
                "split_s", "same_prefix_chars", "answer_chars"]
ALONE_CSV, SPLIT_CSV = "alone.csv", "split.csv"
TRANSPORTS = {
    # copy the slot file from src's slot_dir to dst's; delete src's copy; delete dst's copy
    "relay":  ("scp -q -3 {src_ssh}:{src_dir}/{file} {dst_ssh}:{dst_dir}/{file}",
               "ssh {src_ssh} rm -f {src_dir}/{file}", "ssh {dst_ssh} rm -f {dst_dir}/{file}"),
    "direct": ("ssh {src_ssh} scp -q {src_dir}/{file} {dst_peer}:{dst_dir}/{file}",
               "ssh {src_ssh} rm -f {src_dir}/{file}", "ssh {dst_ssh} rm -f {dst_dir}/{file}"),
    "local":  ("cp {src_dir}/{file} {dst_dir}/{file}", "rm -f {src_dir}/{file}", "rm -f {dst_dir}/{file}"),
}
SLOT = 0
WARMUP_TOKENS = 8
REUSE_SHARE = 0.5   # prompt_n below this share of the prompt means the KV cache was reused
SPLIT_STEPS = ("src_prefill_s", "save_s", "copy_s", "restore_s", "dst_continue_s")
ERRORS = (requests.RequestException, subprocess.CalledProcessError, KeyError)


# requests

def now_utc() -> str:
    """Current UTC time for a result row."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def complete(url: str, body: dict) -> tuple[float, dict, int]:
    """One non-streamed chat completion: (wall seconds, response JSON, response bytes)."""
    start = time.perf_counter()
    r = requests.post(url + "/v1/chat/completions", json=body, timeout=(15, TIMEOUT_SECONDS))
    r.raise_for_status()
    return time.perf_counter() - start, r.json(), len(r.content)


def slot_action(url: str, slot: int, action: str, filename: str | None = None) -> tuple[float, dict]:
    """Save, restore or erase one llama-server slot: (wall seconds, response JSON)."""
    start = time.perf_counter()
    r = requests.post(f"{url}/slots/{slot}?action={action}",
                      json={"filename": filename} if filename else {},
                      timeout=(15, TIMEOUT_SECONDS))
    r.raise_for_status()
    return time.perf_counter() - start, r.json()


def shell(command: str) -> float:
    """Run a shell command and return its wall seconds."""
    start = time.perf_counter()
    subprocess.run(command, shell=True, check=True)
    return time.perf_counter() - start


def answer(response: dict) -> str:
    """Answer text of a non-streamed response."""
    return response["choices"][0]["message"].get("content") or ""


def server_fields(response: dict) -> dict:
    """Prompt and decode figures llama-server reports for one non-streamed response."""
    t = response.get("timings", {})
    return {"prompt_tokens": response.get("usage", {}).get("prompt_tokens"),
            "prompt_n": t.get("prompt_n"), "prompt_s": t.get("prompt_ms", 0) / 1000,
            "encoding_ms": t.get("encoding_ms"), "decode_s": t.get("predicted_ms", 0) / 1000,
            "decode_tok_s": t.get("predicted_per_second"), "output_tokens": t.get("predicted_n")}


def split_request(src_url: str, dst_url: str, body: dict, filename: str, copy: str,
                  cleanup: str = "", slot: int = SLOT) -> tuple[dict, dict]:
    """Prefill body on src, move the slot's KV to dst with the copy command, answer on dst."""
    for url in (src_url, dst_url):
        slot_action(url, slot, "erase")
    out = {}
    out["src_prefill_s"], first, _ = complete(
        src_url, {**body, "max_tokens": 1, "cache_prompt": True, "id_slot": slot})
    src = server_fields(first)
    out.update({"prompt_tokens": src["prompt_tokens"], "src_prompt_n": src["prompt_n"],
                "src_prompt_s": src["prompt_s"], "src_encoding_ms": src["encoding_ms"]})
    out["save_s"], saved = slot_action(src_url, slot, "save", filename)
    out["kv_bytes"] = saved["n_written"]
    try:
        out["copy_s"] = shell(copy)
        out["restore_s"], _ = slot_action(dst_url, slot, "restore", filename)
    finally:
        if cleanup:
            subprocess.run(cleanup, shell=True)
    out["dst_continue_s"], rest, _ = complete(
        dst_url, {**body, "cache_prompt": True, "id_slot": slot})
    dst = server_fields(rest)
    out.update({"dst_prompt_n": dst["prompt_n"], "dst_encoding_ms": dst["encoding_ms"],
                "dst_decode_s": dst["decode_s"], "dst_decode_tok_s": dst["decode_tok_s"]})
    out["split_s"] = sum(out[step] for step in SPLIT_STEPS)
    return out, rest


# setup

def load_nodes(path: str) -> dict:
    """Read the nodes file and fill in each node's slot_dir."""
    nodes = json.loads(Path(path).read_text())
    for name, cfg in nodes.items():
        if "url" not in cfg:
            raise SystemExit(f'{path}: node {name!r} has no "url"')
        cfg["url"] = cfg["url"].rstrip("/")
        cfg.setdefault("slot_dir", "slots")
    return nodes


def transport(nodes: dict, a: str, b: str, name: str, filename: str) -> tuple[str, ...]:
    """Copy, delete-on-a and delete-on-b commands for one slot file from node a to node b."""
    fmt = {"src_ssh": nodes[a].get("ssh"), "dst_ssh": nodes[b].get("ssh"),
           "dst_peer": nodes[b].get("peer"), "src_dir": nodes[a]["slot_dir"],
           "dst_dir": nodes[b]["slot_dir"], "file": filename}
    return tuple(command.format(**fmt) for command in TRANSPORTS[name])


def request_body(datasets: dict, run: str, index: int, max_tokens: int = OUTPUT_TOKENS) -> dict:
    """Non-streamed, fixed-output request for one input of a workload, nothing cached."""
    modality, setting = RUNS[run]
    body = payload(datasets[modality], modality, setting, index, "fixed")
    body.pop("stream_options", None)
    body.update({"stream": False, "max_tokens": max_tokens, "cache_prompt": False})
    return body


def run_name(run: str) -> str:
    """Short label of a workload, e.g. '03 text3072'."""
    modality, setting = RUNS[run]
    return f"{run} {modality}{'' if modality == 'chat' else setting}"


def prepare(nodes_path: str, names: list[str] | None, runs: list[str]) -> tuple[dict, str, str, dict]:
    """Load the nodes and datasets, check the nodes serve one model, and warm them up."""
    from main import load_datasets
    # 1. nodes
    nodes = load_nodes(nodes_path)
    missing = [n for n in names or [] if n not in nodes]
    if missing:
        raise SystemExit(f"{nodes_path} has no node {missing}")
    if names:
        nodes = {n: nodes[n] for n in names}
    # 2. one model on every node (a KV cache is per model)
    models = {n: server_info(cfg["url"])[0] for n, cfg in nodes.items()}
    if len(set(models.values())) != 1:
        raise SystemExit(f"the nodes serve different models: {models}")
    # 3. datasets and an unrecorded warm-up, one request per modality
    modalities = {RUNS[r][0] for r in runs}
    datasets = load_datasets(modalities)
    for n, cfg in nodes.items():
        for m in modalities:
            first = next(r for r in runs if RUNS[r][0] == m)
            complete(cfg["url"], request_body(datasets, first, 0, WARMUP_TOKENS))
        print(f"  warmed up {n}", flush=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return nodes, next(iter(models.values())), run_id, datasets


def reuse_warnings(prompt_n, prompt_tokens, encoding_ms, expect_reuse: bool) -> str:
    """Warning text when a request reused the KV cache but should not have, or the reverse."""
    if prompt_n is None or not prompt_tokens:
        return ""
    reused = prompt_n < REUSE_SHARE * prompt_tokens
    if not expect_reuse:
        return "  WARNING: a prompt cache was hit (use CACHE_RAM=0)" if reused else ""
    note = "" if reused else "  WARNING: the prompt was recomputed"
    return note + ("  WARNING: the image/audio was encoded again" if encoding_ms else "")


# measuring

def measure_alone(nodes: dict, runs: list[str], repeats: int, datasets: dict, labels: dict,
                  out_dir: Path) -> dict:
    """Every workload start to finish on every node; returns the answers for the split check."""
    answers = {}
    for n, cfg in nodes.items():
        for run in runs:
            modality, setting = RUNS[run]
            for k in range(1, repeats + 1):
                row = {**labels, "node": n, "run": run, "modality": modality, "size": setting,
                       "input": k, "repeat": k, "status": "ok", "error": ""}
                try:
                    body = request_body(datasets, run, k)
                    row["request_bytes"] = len(json.dumps(body))
                    row["e2e_s"], resp, row["response_bytes"] = complete(cfg["url"], body)
                    row.update(server_fields(resp))
                    answers[(n, run, k)] = answer(resp)
                except ERRORS as exc:
                    row.update({"status": "error", "error": str(exc)[:200]})
                row["timestamp_utc"] = now_utc()
                append_rows(out_dir / ALONE_CSV, ALONE_FIELDS, [row])
                result = row["error"] or (f"{row['e2e_s']:.1f}s (prompt {row['prompt_s']:.1f} "
                                          f"+ decode {row['decode_s']:.1f})")
                print(f"  {n} {run_name(run)} #{k}: {result}", flush=True)
    return answers


def measure_split(nodes: dict, pairs: list[tuple[str, str]], runs: list[str], repeats: int,
                  datasets: dict, labels: dict, out_dir: Path, transport_name: str,
                  answers: dict) -> None:
    """Every workload split over every pair a -> b, each step timed."""
    for a, b in pairs:
        for run in runs:
            modality, setting = RUNS[run]
            for k in range(1, repeats + 1):
                filename = f"split-{labels['run_id']}-{run}-{k}.bin"
                copy, src_rm, dst_rm = transport(nodes, a, b, transport_name, filename)
                row = {**labels, "src": a, "dst": b, "run": run, "modality": modality,
                       "size": setting, "input": k, "repeat": k, "status": "ok", "error": ""}
                try:
                    timings, resp = split_request(nodes[a]["url"], nodes[b]["url"],
                                                  request_body(datasets, run, k), filename, copy,
                                                  f"{src_rm}; {dst_rm}")
                    row.update(timings)
                    alone = answers.get((a, run, k), "")
                    row["same_prefix_chars"] = len(os.path.commonprefix([alone, answer(resp)]))
                    row["answer_chars"] = len(alone)
                except ERRORS as exc:
                    row.update({"status": "error", "error": str(exc)[:200]})
                row["timestamp_utc"] = now_utc()
                append_rows(out_dir / SPLIT_CSV, SPLIT_FIELDS, [row])
                name = f"  {a}->{b} {run_name(run)} #{k}: "
                if row["error"]:
                    print(name + f"ERROR {row['error']}", flush=True)
                    continue
                note = reuse_warnings(row["dst_prompt_n"], row["prompt_tokens"],
                                      row["dst_encoding_ms"], True)
                note += reuse_warnings(row["src_prompt_n"], row["prompt_tokens"], None, False)
                print(name + f"{row['split_s']:.1f}s = prompt {row['src_prefill_s']:.1f} + save "
                      f"{row['save_s']:.2f} + copy {row['copy_s']:.2f} + restore "
                      f"{row['restore_s']:.2f} + answer {row['dst_continue_s']:.1f}  "
                      f"KV {row['kv_bytes'] / 1e6:.1f} MB{note}", flush=True)


def run(args: argparse.Namespace) -> None:
    """Measure every workload alone on every node, then split over every pair."""
    nodes, model, run_id, datasets = prepare(args.nodes, args.only, args.runs)
    pairs = ([tuple(p.split(":")) for p in args.pairs] if args.pairs
             else [(a, b) for a in nodes for b in nodes if a != b])
    for a, b in pairs:
        if a not in nodes or b not in nodes:
            raise SystemExit(f"pair {a}:{b}: both must be in {args.nodes}")
    out_dir = OUT_DIR / args.label
    labels = {"run_id": run_id, "label": args.label, "model": model}
    print(f"run_id={run_id} model={model} nodes={list(nodes)} pairs={pairs} "
          f"transport={args.transport} -> {out_dir}", flush=True)
    print("[alone]", flush=True)
    answers = measure_alone(nodes, args.runs, args.repeats, datasets, labels, out_dir)
    print("[split]", flush=True)
    measure_split(nodes, pairs, args.runs, args.repeats, datasets, labels, out_dir,
                  args.transport, answers)
    print(f"appended results to {out_dir}; next: python src/split_costs.py split {out_dir}")


def main() -> None:
    """Parse the command line and run the benchmark."""
    parser = argparse.ArgumentParser(description="Split profiling: prompt on one node, answer on another.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="every workload alone on every node, then split over every pair")
    p.add_argument("--nodes", required=True, help="nodes file (url, ssh, optional slot_dir and peer)")
    p.add_argument("--label", required=True, help="results folder name, e.g. aws-p2")
    p.add_argument("--only", nargs="+", help="use only these nodes from the file")
    p.add_argument("--pairs", nargs="+", help="src:dst pairs (default: every ordered pair)")
    p.add_argument("--runs", nargs="+", choices=RUNS.keys(), default=list(RUNS),
                   help="workloads (default: all)")
    p.add_argument("--repeats", type=int, default=3, help="requests per workload (default 3)")
    p.add_argument("--transport", choices=TRANSPORTS, default="relay",
                   help="how slot files are copied: relay = scp through this machine (default), "
                        "direct = node to node, local = cp")
    p.set_defaults(func=run)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
