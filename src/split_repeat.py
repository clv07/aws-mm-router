#!/usr/bin/env python3
"""Follow-up profiling: what a follow-up request costs, by where its context's KV cache is.

  python src/split_repeat.py --nodes nodes.aws.json --label aws-rep --answer m8g.xlarge \\
      --other c7i.2xlarge --transport direct
  python src/split_costs.py reuse results/split/aws-rep         # -> reuse_costs.json for the routers

Method and columns: docs/phase2-split.md. Run it once per answering node.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path
import subprocess
import threading
import time

import requests

from benchmark import RUNS, append_rows, payload, request_once
from split import (ERRORS, OUT_DIR, SLOT, TRANSPORTS, complete, now_utc, prepare, request_body,
                   reuse_warnings, run_name, server_fields, shell, slot_action, transport)

REUSE_CSV = "reuse.csv"
REUSE_FIELDS = ["run_id", "timestamp_utc", "label", "node", "other", "model", "run", "modality",
                "size", "question", "state", "neighbour", "status", "error", "request_s",
                "acquire_s", "copy_s", "restore_s", "save_s", "push_s", "kv_bytes", "server_ttft_s",
                "prompt_tokens", "prompt_n", "prompt_s", "encoding_ms", "decode_s", "output_tokens",
                "neighbour_base_gap_s", "neighbour_max_gap_s"]
# where the context's KV cache is when the follow-up arrives, and follow-ups measured in each state
STATES = {"slot": 2, "file_here": 2, "file_other": 2, "none": 1}
CONTEXT = 1                # dataset input used as the shared context
# the context comes first and the question last, so follow-ups share the prompt prefix
QUESTIONS = {
    "text": ["Summarize the article in three sentences.", "Who are the main people in the article?",
             "Where do the events take place?", "When did the events happen?", "What is the main conclusion?",
             "Give the article a headline.", "List three key facts from the article.",
             "What is the tone of the article?"],
    "image": ["Describe the image or images concisely.", "What are the main colors?",
              "How many people are there?", "Describe the setting.", "What objects are in the foreground?",
              "What time of day does it seem to be?", "What is the mood of the scene?",
              "Write a one-line caption."],
    "audio": ["Transcribe this speech exactly.", "Summarize what the speaker says in one sentence.",
              "Is the speaker male or female?", "What is the topic of this speech?",
              "List the names of people or places mentioned.", "Describe the tone of the speaker.",
              "Translate the first sentence into French.", "What is the last sentence spoken?"],
}
FILLER_RUN, FILLER_START, FILLER_TOKENS = "00", 3000, 8   # chats that overwrite the slot
NEIGHBOUR_START = 2000
NEIGHBOUR_BASE_S = 15      # the neighbour runs alone this long first, for its normal token gap
NEIGHBOUR_WAIT_S = 30      # wait for the neighbour's next token, so an open gap still counts


class Neighbour:
    """Streams requests on a node's other slot in a background thread and keeps their token times."""
    def __init__(self, url: str, bodies):
        self.url, self.bodies = url, bodies
        self.tokens = []   # (neighbour request number, time.perf_counter())
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self.stream, daemon=True)
        self.thread.start()

    def stream(self) -> None:
        """Send one request after another until stopped."""
        with requests.Session() as session:
            for k, body in enumerate(self.bodies):
                if self.stopping.is_set():
                    return
                record = request_once(session, self.url, body, lambda t, k=k: self.add(k, t))
                if record["status"] != "ok":
                    print(f"  neighbour request failed: {record['error']}", flush=True)
                    self.stopping.wait(1)

    def add(self, k: int, t: float) -> None:
        """Record one token time."""
        with self.lock:
            self.tokens.append((k, t))

    def max_gap(self, start: float, end: float) -> float | None:
        """Largest gap between two tokens of one neighbour request that overlaps [start, end]."""
        deadline = time.perf_counter() + NEIGHBOUR_WAIT_S
        while self.thread.is_alive() and time.perf_counter() < deadline:
            with self.lock:
                if self.tokens and self.tokens[-1][1] > end:
                    break
            time.sleep(0.05)
        with self.lock:
            tokens = list(self.tokens)
        gaps = [b - a for (ka, a), (kb, b) in zip(tokens, tokens[1:])
                if ka == kb and b >= start and a <= end]
        return max(gaps, default=None)

    def stop(self) -> None:
        """Stop after the current request."""
        self.stopping.set()
        self.thread.join()


# measuring

def question_body(datasets: dict, run: str, question: int) -> dict:
    """Request for one question about the context: its article or media first, the question last."""
    modality = RUNS[run][0]
    body = request_body(datasets, run, CONTEXT)
    parts = body["messages"][-1]["content"]
    if modality == "text":
        parts.append({"type": "text", "text": f"\n\nQuestion: {QUESTIONS['text'][question]}"})
    else:
        parts[-1] = {"type": "text", "text": QUESTIONS[modality][question]}
    return {**body, "cache_prompt": True, "id_slot": SLOT}


def follow_up(url: str, body: dict, state: str, filename: str, copy_back: str) -> tuple[dict, float]:
    """One request timed from before the KV is fetched to the end of the answer: (fields, start)."""
    out = {}
    start = time.perf_counter()
    if state == "file_other":
        out["copy_s"] = shell(copy_back)
    if state in ("file_here", "file_other"):
        out["restore_s"], _ = slot_action(url, SLOT, "restore", filename)
    _, resp, _ = complete(url, body)
    out["request_s"] = time.perf_counter() - start
    out["acquire_s"] = out.get("copy_s", 0.0) + out.get("restore_s", 0.0)
    out.update(server_fields(resp))
    out["server_ttft_s"] = out["acquire_s"] + out["prompt_s"]
    return out, start


def write_row(out_dir: Path, row: dict, neighbour: Neighbour | None, start: float) -> None:
    """Add the neighbour's gap, append the row to reuse.csv and print it."""
    if neighbour and not row["error"]:
        row["neighbour_max_gap_s"] = neighbour.max_gap(start, start + row["request_s"])
    row["timestamp_utc"] = now_utc()
    append_rows(out_dir / REUSE_CSV, REUSE_FIELDS, [row])
    name = f"  {row['node']} {run_name(row['run'])} q{row['question']} {row['state']:<10} "
    if row["error"]:
        print(name + f"ERROR {row['error']}", flush=True)
        return
    note = reuse_warnings(row["prompt_n"], row["prompt_tokens"], row["encoding_ms"],
                          row["state"] != "none")
    print(name + f"{row['request_s']:6.1f}s (fetch KV {row['acquire_s']:.2f}, prompt "
          f"{row['prompt_s']:.1f}, decode {row['decode_s']:.1f}, prompt_n "
          f"{row['prompt_n']}/{row['prompt_tokens']}){note}", flush=True)


def measure_context(nodes: dict, answer: str, other: str, run: str, datasets: dict, labels: dict,
                    out_dir: Path, transport_name: str, neighbour: Neighbour | None) -> None:
    """One context: build its KV, keep a file on both nodes, ask follow-ups in every KV state."""
    url = nodes[answer]["url"]
    modality, setting = RUNS[run]
    filename = f"reuse-{labels['run_id']}-{run}.bin"
    push, here_rm, other_rm = transport(nodes, answer, other, transport_name, filename)
    copy_back = transport(nodes, other, answer, transport_name, filename)[0]
    cell = {**labels, "run": run, "modality": modality, "size": setting, "status": "ok", "error": ""}
    fillers = itertools.count(FILLER_START)
    try:
        # 1. first request: nothing cached, then save the KV here and push a copy to the other node
        row = {**cell, "question": 0, "state": "none"}
        start = time.perf_counter()
        try:
            slot_action(url, SLOT, "erase")
            out, start = follow_up(url, question_body(datasets, run, 0), "none", filename, copy_back)
            row.update(out)
            row["save_s"], saved = slot_action(url, SLOT, "save", filename)
            row["push_s"] = shell(push)
            cell["kv_bytes"] = row["kv_bytes"] = saved["n_written"]
        except ERRORS as exc:
            row.update({"status": "error", "error": str(exc)[:200]})
        write_row(out_dir, row, neighbour, start)
        if row["error"]:   # the follow-ups need the files
            return
        # 2. follow-ups, a new question each, in every KV state
        question = 0
        for state, count in STATES.items():
            for _ in range(count):
                question += 1
                row = {**cell, "question": question, "state": state}
                start = time.perf_counter()
                try:
                    if state != "slot":   # overwrite the slot, not timed
                        filler = request_body(datasets, FILLER_RUN, next(fillers), FILLER_TOKENS)
                        complete(url, {**filler, "id_slot": SLOT})
                    if state == "file_other":   # so the restore can only use the copied file
                        shell(here_rm)
                    out, start = follow_up(url, question_body(datasets, run, question), state,
                                           filename, copy_back)
                    row.update(out)
                except ERRORS as exc:
                    row.update({"status": "error", "error": str(exc)[:200]})
                write_row(out_dir, row, neighbour, start)
    finally:
        subprocess.run(f"{here_rm}; {other_rm}", shell=True)


def main() -> None:
    """Measure follow-ups in every KV state for every workload on the answering node."""
    parser = argparse.ArgumentParser(description="Follow-up cost by where the context's KV cache is.")
    parser.add_argument("--nodes", required=True, help="nodes file, as for split.py")
    parser.add_argument("--label", required=True, help="results folder name, e.g. aws-rep")
    parser.add_argument("--answer", required=True, help="node that answers every request")
    parser.add_argument("--other", required=True, help="node that holds the remote copy of the KV file")
    parser.add_argument("--runs", nargs="+", choices=[r for r in RUNS if RUNS[r][0] != "chat"],
                        default=["01", "02", "03", "06", "08"], help="workloads (default: 01 02 03 06 08)")
    parser.add_argument("--neighbour", choices=RUNS.keys(),
                        help="stream this workload on the answering node's other slot during the run")
    parser.add_argument("--transport", choices=TRANSPORTS, default="relay", help="as for split.py")
    args = parser.parse_args()
    if sum(STATES.values()) >= min(len(q) for q in QUESTIONS.values()):
        raise SystemExit("STATES asks for more follow-ups than there are questions")
    runs = args.runs + [FILLER_RUN] + ([args.neighbour] if args.neighbour else [])
    nodes, model, run_id, datasets = prepare(args.nodes, [args.answer, args.other], runs)
    out_dir = OUT_DIR / args.label
    labels = {"run_id": run_id, "label": args.label, "node": args.answer, "other": args.other,
              "model": model, "neighbour": args.neighbour or ""}
    print(f"run_id={run_id} model={model} answer={args.answer} other={args.other} "
          f"neighbour={args.neighbour} transport={args.transport} -> {out_dir}", flush=True)
    neighbour = None
    if args.neighbour:
        m, setting = RUNS[args.neighbour]
        bodies = ({**payload(datasets[m], m, setting, NEIGHBOUR_START + i, "fixed"),
                   "id_slot": 1 - SLOT} for i in itertools.count())
        began = time.perf_counter()
        neighbour = Neighbour(nodes[args.answer]["url"], bodies)
        time.sleep(NEIGHBOUR_BASE_S)
        labels["neighbour_base_gap_s"] = neighbour.max_gap(began, time.perf_counter())
        print(f"  neighbour alone: largest token gap {labels['neighbour_base_gap_s'] or 0:.2f} s",
              flush=True)
    try:
        for run in args.runs:
            measure_context(nodes, args.answer, args.other, run, datasets, labels, out_dir,
                            args.transport, neighbour)
    finally:
        if neighbour:
            neighbour.stop()
    print(f"appended to {out_dir / REUSE_CSV}; next: python src/split_costs.py reuse {out_dir}")


if __name__ == "__main__":
    main()
