"""Cold/warm KV-reuse profile of the multi-turn dialogues on every node, and its lookup for the router and tracegen.

  python src/profile_reuse.py results/routing-stage/nodes.aws.json --contexts 2   # -> results/kv-reuse/reuse.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import requests

from benchmark import OUTPUT_TOKENS, append_rows, erase, request_once
from loaders.multiturn import MANIFEST_DIR, REUSE_RUNS, dialogue_payload, json_sha256, load_manifest

REUSE_CSV = Path("results/kv-reuse/reuse.csv")
CAPABILITIES_JSON = REUSE_CSV.parent / "capabilities.json"
SLOT, OTHER_SLOT = 0, 1
REUSE_FIELDS = ["run_id", "node", "llama_build", "slots", "n_ctx", "dataset", "run", "modality", "context_id",
                "turn_id", "condition", "slot", "status", "usage_prompt_tokens", "processed_prompt_tokens",
                "cached_prompt_tokens", "encoding_ms", "server_prompt_ms", "server_predicted_ms",
                "output_tokens", "ttft_s", "e2e_s", "payload_sha256"]


def load_reuse_profile(path: str | Path) -> dict[tuple[str, str, int], dict]:
    """Per (node, run, turn) from the reuse CSV: cold/warm times, prompt and saved positions, tpot, output."""
    # rows
    groups = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["status"] == "ok" and r["condition"] in ("cold", "warm"):
                contexts = groups.setdefault((r["node"], r["run"], int(r["turn_id"])), {})
                contexts.setdefault(r["context_id"], {"cold": [], "warm": []})[r["condition"]].append(r)

    def med(rows, field, scale=1.0):
        values = [float(r[field]) * scale for r in rows if r.get(field)]
        return median(values) if values else None

    # per context
    profile = {}
    for key, contexts in groups.items():
        totals, saved, saved_frac = {}, [], []
        for context_id, c in contexts.items():
            usage = {r.get("usage_prompt_tokens") for r in c["cold"] + c["warm"]}
            if len(usage) != 1 or not all(usage):
                continue
            totals[context_id] = total = float(usage.pop())
            if c["cold"] and c["warm"] and all(r.get("processed_prompt_tokens") for r in c["cold"] + c["warm"]):
                s = med(c["cold"], "processed_prompt_tokens") - med(c["warm"], "processed_prompt_tokens")
                saved.append(s)
                saved_frac.append(s / total)

        # medians
        cold = [r for c in contexts.values() for r in c["cold"]]
        warm = [r for c in contexts.values() for r in c["warm"]]
        cold_prompt_s = med(cold, "server_prompt_ms", 1e-3)
        if cold_prompt_s is None:
            continue
        tpot = [float(r["server_predicted_ms"]) / 1000 / float(r["output_tokens"]) for r in cold
                if r.get("server_predicted_ms") and r.get("output_tokens") and float(r["output_tokens"]) > 0]
        profile[key] = {
            "cold_prompt_s": cold_prompt_s,
            "warm_prompt_s": med(warm, "server_prompt_ms", 1e-3),
            "ttft_s": med(cold, "ttft_s"),
            "e2e_s": med(cold, "e2e_s"),
            "total": med(cold, "usage_prompt_tokens"),
            "totals": totals,
            "saved": median(saved) if saved else None,
            "saved_frac": median(saved_frac) if saved_frac else None,
            "tpot_s": median(tpot) if tpot else None,
            "out": med(cold, "output_tokens"),
        }
    return profile


# measuring

def profile_node(url: str, labels: dict, selected: list[dict], dialogues: dict) -> None:
    """Warm, cold, repeat, wrong_slot, changed_media and cache_off turns of the selected dialogues on one node."""

    def send(d, turn, condition, slot, cache=True, context=None):
        if context is not None:   # another dialogue's context with this dialogue's turns
            d = {**d, "context": context["context"], "media_url": context.get("media_url")}
        body = {**dialogue_payload(d, turn), "cache_prompt": cache, "id_slot": slot}
        record = request_once(session, url, body)
        append_rows(REUSE_CSV, REUSE_FIELDS, [{
            **labels, **record, "dataset": d["dataset"], "run": d["run"], "modality": d["modality"],
            "context_id": d["context_id"], "turn_id": turn, "condition": condition, "slot": slot,
            "payload_sha256": json_sha256(body)}])
        print(f"  {d['context_id']} turn {turn} {condition:<13} slot {slot}: {record['status']} "
              + (record["error"] or f"prompt {record['usage_prompt_tokens']} processed "
                                    f"{record['processed_prompt_tokens']} prompt_ms {record['server_prompt_ms']}"),
              flush=True)
        n_ctx, used = labels.get("n_ctx"), record["usage_prompt_tokens"]
        if used and n_ctx and used + OUTPUT_TOKENS > n_ctx:
            print(f"  warning: {used} prompt + {OUTPUT_TOKENS} output > n_ctx {n_ctx}", flush=True)

    with requests.Session() as session:
        for d in selected:
            last = len(d["turns"]) - 1
            if last < 1:
                print(f"  {d['context_id']}: skipped, needs at least two turns", flush=True)
                continue
            # warm: each follow-up right after the previous turn on the same slot
            erase(session, url, SLOT)
            send(d, 0, "cold", SLOT)
            for k in range(1, last + 1):
                send(d, k, "warm", SLOT)
            # cold: the same bodies on an erased slot, then the last one again
            for k in range(1, last + 1):
                erase(session, url, SLOT)
                send(d, k, "cold", SLOT)
            send(d, last, "repeat", SLOT)
            # wrong slot: prefix on slot 0, follow-up on an erased slot 1
            if (labels["slots"] or 1) > 1:
                erase(session, url, SLOT)
                erase(session, url, OTHER_SLOT)
                send(d, 0, "cold", SLOT)
                send(d, 1, "wrong_slot", OTHER_SLOT)
            # changed media: prefix on slot 0, follow-up with another dialogue's context
            other = next((o for key, o in dialogues.items()
                          if key[0] == d["dataset"] and o["context"]["sha256"] != d["context"]["sha256"]), None)
            if other is None:
                print(f"  {d['context_id']}: changed_media skipped, no other {d['dataset']} context", flush=True)
            else:
                erase(session, url, SLOT)
                send(d, 0, "cold", SLOT)
                send(d, 1, "changed_media", SLOT, context=other)
            # cache off: prefix on slot 0, follow-up with cache_prompt false
            erase(session, url, SLOT)
            send(d, 0, "cold", SLOT)
            send(d, 1, "cache_off", SLOT, cache=False)
        erase(session, url, SLOT)


def profile(nodes_path: str, contexts: int) -> None:
    """Reuse profile of every node: append to reuse.csv and each node's GET /props to capabilities.json."""
    nodes = json.loads(Path(nodes_path).read_text(encoding="utf-8"))
    dialogues = load_manifest(MANIFEST_DIR)
    selected = []
    for _, dataset in REUSE_RUNS.values():
        selected += [d for key, d in dialogues.items() if key[0] == dataset][:contexts]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    capabilities = {}
    for name, cfg in nodes.items():
        props = requests.get(cfg["url"].rstrip("/") + "/props", timeout=10).json()
        capabilities[name] = props
        labels = {"run_id": run_id, "node": name, "llama_build": props.get("build_info", ""),
                  "slots": props.get("total_slots"),
                  "n_ctx": (props.get("default_generation_settings") or {}).get("n_ctx")}
        print(f"[{name}] run_id={run_id} build={labels['llama_build']} slots={labels['slots']} "
              f"n_ctx={labels['n_ctx']} dialogues={len(selected)}", flush=True)
        profile_node(cfg["url"], labels, selected, dialogues)
    # capabilities.json keeps every earlier run, keyed by run_id
    CAPABILITIES_JSON.parent.mkdir(parents=True, exist_ok=True)
    saved = json.loads(CAPABILITIES_JSON.read_text()) if CAPABILITIES_JSON.exists() else {}
    saved[run_id] = capabilities
    CAPABILITIES_JSON.write_text(json.dumps(saved, indent=2) + "\n")
    print(f"Appended rows to {REUSE_CSV} and /props to {CAPABILITIES_JSON} (run_id={run_id})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("nodes", help="nodes JSON to profile")
    parser.add_argument("--contexts", type=int, default=1, help="dialogues per dataset (manifest order)")
    args = parser.parse_args()
    profile(args.nodes, args.contexts)
