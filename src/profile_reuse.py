"""Measure same-slot follow-up reuse with explicit cold and wrong-slot controls."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

import requests

from benchmark import append_rows, request_once, server_info
from loaders.multiturn import DATASETS, dialogue_payload, load_manifest, payload_hash
from router.prefix import Evidence, completion_body, observed_cached
from router.router import load_nodes


def verified_pair(cold, warm, wrong, disabled, *, prefix_positions):
    rows = (cold, warm, wrong, disabled)
    full = cold.get("usage_prompt_tokens")
    return (
        all(r.get("status") == "ok" and r.get("usage_prompt_tokens") == full for r in rows)
        and cold.get("actual_slot_id") == warm.get("actual_slot_id") == disabled.get("actual_slot_id") == 0
        and wrong.get("actual_slot_id") == 1
        and all(observed_cached(r) == 0 for r in (cold, wrong, disabled))
        and 0 < prefix_positions <= (observed_cached(warm) or 0)
        and finite_positive(warm.get("server_prompt_ms"))
    )


def finite_positive(value):
    return isinstance(value, (float, int)) and math.isfinite(value) and value > 0


def reset_slots(session, url, slots):
    response = session.get(url + "/slots", timeout=10)
    response.raise_for_status()
    actual = response.json()
    if {slot["id"] for slot in actual} != set(range(slots)) or any(
        slot.get("is_processing") is not False for slot in actual
    ):
        raise ValueError("The pilot requires an idle server with all slots visible")
    for slot in range(slots):
        response = session.post(f"{url}/slots/{slot}?action=erase", timeout=10)
        response.raise_for_status()
        if response.json().get("id_slot") != slot:
            raise ValueError("The server did not confirm slot erasure")


def rendered_tokens(session, url, body, context_only=False):
    messages = body["messages"][:1] if context_only else body["messages"]
    response = session.post(url + "/apply-template", json={
        "messages": messages,
        "chat_template_kwargs": body["chat_template_kwargs"],
        "add_generation_prompt": not context_only,
    }, timeout=10)
    response.raise_for_status()
    response = session.post(url + "/tokenize", json={
        "content": response.json()["prompt"], "add_special": True, "parse_special": True,
    }, timeout=10)
    response.raise_for_status()
    tokens = response.json()["tokens"]
    if not isinstance(tokens, list) or not all(type(token) is int for token in tokens):
        raise ValueError("The tokenizer did not return token IDs")
    return tokens


def text_prefix(session, url, bodies):
    """Cap the rendered common prefix at the context-only template."""
    context = rendered_tokens(session, url, bodies[0], context_only=True)
    prompts = [rendered_tokens(session, url, body) for body in bodies]
    positions = 0
    for tokens in zip(context, *prompts):
        if len(set(tokens)) != 1:
            break
        positions += 1
    return positions, payload_hash(context[:positions]), [len(tokens) for tokens in prompts]


def probe_node(session, url, signature, dialogues, output_mode, emit):
    _, _, slots, ctx = signature
    if not slots or slots < 2 or not ctx:
        raise ValueError("The pilot requires two or more slots and a reported context size")
    support = set()
    slot_control = False
    for dialogue in dialogues:
        dataset = dialogue["dataset"]
        run, modality = DATASETS[dataset]
        bodies = [dialogue_payload(dialogue, turn, output_mode) for turn in range(3)]
        positions, token_hash, lengths = 0, "", [None] * len(bodies)
        if modality == "text":
            try:
                positions, token_hash, lengths = text_prefix(session, url, bodies)
            except (requests.RequestException, KeyError, ValueError) as exc:
                print(f"{url}: rendered prefix unavailable: {exc}", flush=True)
        cold = []
        for turn, body in enumerate(bodies):
            if lengths[turn] is not None:
                dialogue_payload(dialogue, turn, output_mode,
                                 prompt_positions=lengths[turn], context_size=ctx)
            reset_slots(session, url, slots)
            cold.append(request_once(session, url, completion_body(body, 0, False)))

        verified = False
        comparisons = []
        # Profile warm costs for one context per supported modality on this node.
        if modality == "text" and modality not in support and positions > 0 and all(
            row.get("usage_prompt_tokens") == length and observed_cached(row) == 0
            for row, length in zip(cold, lengths)
        ):
            for turn in (1, 2):
                for kind, slot, cache in (("warm", 0, True), ("wrong", 1, True), ("disabled", 0, False)):
                    reset_slots(session, url, slots)
                    prime = request_once(session, url, completion_body(bodies[turn - 1], 0, True))
                    if (prime.get("status") != "ok" or prime.get("actual_slot_id") != 0
                            or observed_cached(prime) != 0 or type(prime.get("retained_tokens")) is not int
                            or prime["retained_tokens"] < positions):
                        break
                    result = request_once(session, url, completion_body(bodies[turn], slot, cache))
                    comparisons.append((turn, kind, result))
            groups = {t: {k: row for turn, k, row in comparisons if t == turn} for t in (1, 2)}
            verified = all(
                set(group) == {"warm", "wrong", "disabled"}
                and verified_pair(cold[t], group["warm"], group["wrong"], group["disabled"],
                                  prefix_positions=positions)
                for t, group in groups.items()
            )
            if verified:
                slot_control = True
                support.add(modality)

        for turn, kind, row in [(t, "cold", r) for t, r in enumerate(cold)] + comparisons:
            emit({
                "dataset": dataset, "modality": modality, "run": run,
                "context_id": dialogue["context_id"], "turn_id": turn, "kind": kind,
                "payload_sha256": payload_hash(bodies[turn]), "output_mode": output_mode,
                "prefix_positions": positions if verified else None,
                "prefix_sha256": token_hash if verified else None, **row,
            })
        reset_slots(session, url, slots)
    return {"signature": list(signature), "slot_control": slot_control, "modalities": sorted(support)}


RESULT_FIELDS = (
    "status", "error", "actual_slot_id", "usage_prompt_tokens", "processed_prompt_tokens",
    "server_cached_tokens", "retained_tokens", "truncated", "encoding_ms", "server_prompt_ms",
    "server_predicted_ms", "output_tokens", "e2e_s", "ttft_s",
)
FIELDS = [
    "node", "dataset", "modality", "run", "context_id", "turn_id", "kind", "payload_sha256",
    "output_mode", "prefix_positions", "prefix_sha256", *RESULT_FIELDS,
]


def prepare_replay(path, signatures, trace, bodies, output_mode, table, reuse):
    """Attach paired costs only to exact measured inputs on matching servers."""
    path = Path(path)
    caps = json.loads(path.with_name("capabilities.json").read_text(encoding="utf-8"))
    if reuse and any(
        caps.get(node, {}).get("slot_control") is not True
        or "text" not in caps[node]["modalities"]
        for node in signatures
    ):
        raise ValueError("Explicit slot control and text reuse must be verified on every node")
    with path.open(newline="", encoding="utf-8") as f:
        samples = {}
        for row in csv.DictReader(f):
            if row["output_mode"] != output_mode or row["node"] not in signatures:
                continue
            key = row["node"], row["payload_sha256"]
            kinds = samples.setdefault(key, {})
            if row["kind"] in kinds:
                raise ValueError(f"Duplicate pilot sample {key} {row['kind']}")
            for name in ("actual_slot_id", "usage_prompt_tokens", "processed_prompt_tokens",
                         "server_cached_tokens", "retained_tokens", "output_tokens", "prefix_positions"):
                row[name] = int(row[name]) if row[name] else None
            for name in ("server_prompt_ms", "server_predicted_ms"):
                row[name] = float(row[name]) if row[name] else None
            row["truncated"] = {"True": True, "False": False}.get(row["truncated"])
            kinds[row["kind"]] = row

    inputs = {}
    for node, signature in signatures.items():
        if caps.get(node, {}).get("signature") != list(signature):
            raise ValueError(f"{node}: model, build, slot or context configuration changed since the pilot")
        costs = {}
        for q in trace:
            if not q.get("dataset"):
                continue
            body = bodies[str(q["id"])]
            kinds = samples.get((node, payload_hash(body)), {})
            cold = kinds.get("cold", {})
            full = cold.get("usage_prompt_tokens")
            prompt_ms = cold.get("server_prompt_ms")
            decode_ms = cold.get("server_predicted_ms")
            out = cold.get("output_tokens")
            if (cold.get("status") != "ok" or observed_cached(cold) != 0
                    or not all(finite_positive(v) for v in (prompt_ms, decode_ms, out))
                    or full + body["max_tokens"] > signature[3]):
                raise ValueError(f"{node}: request {q['id']} has no compatible in-budget cold measurement")
            costs.setdefault(q["run"], []).append({
                "prompt_s": prompt_ms / 1000, "tpot_s": decode_ms / out / 1000,
                "out": out, "prompt_tokens": full,
            })
            positions = cold.get("prefix_positions")
            if not reuse or q["modality"] != "text" or not positions or not cold["prefix_sha256"]:
                continue
            request_inputs = inputs.setdefault(q["id"], {
                "prefix_by_node": {}, "warm_prompt_by_node": {},
            })
            request_inputs["prefix_by_node"][node] = Evidence(
                q["session_id"], cold["prefix_sha256"], (), positions, full,
            )
            if all(kind in kinds for kind in ("warm", "wrong", "disabled")) and verified_pair(
                cold, kinds["warm"], kinds["wrong"], kinds["disabled"], prefix_positions=positions,
            ):
                request_inputs["warm_prompt_by_node"][node] = kinds["warm"]["server_prompt_ms"] / 1000
        for run, measured in costs.items():
            table[node][run] = {key: median(row[key] for row in measured) for key in measured[0]}
    return inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", required=True)
    parser.add_argument("--manifest", default="data/reuse/manifest.jsonl")
    parser.add_argument("--out-dir", default="results/tpot-prefix")
    parser.add_argument("--output", choices=("natural", "fixed"), default="natural")
    parser.add_argument("--cache-ram-zero", action="store_true", required=True,
                        help="Confirm the dedicated pilot servers were started with CACHE_RAM=0")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("pilot.csv", "capabilities.json")):
        parser.error("Choose an output directory without an existing pilot")
    dialogues = list(load_manifest(args.manifest).values())
    status = {}
    nodes = load_nodes(args.nodes)
    with requests.Session() as session:
        for name, node in nodes.items():
            url = node["url"].rstrip("/")
            try:
                status[name] = probe_node(
                    session, url, server_info(url), dialogues, args.output,
                    lambda row: append_rows(out / "pilot.csv", FIELDS, [{"node": name, **row}]),
                )
            except (requests.RequestException, KeyError, ValueError) as exc:
                status[name] = {"slot_control": False, "modalities": [], "error": str(exc)}
    (out / "capabilities.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    if any(not result["slot_control"] for result in status.values()):
        raise SystemExit("Explicit slot control and compatible text reuse were not verified on every node")


if __name__ == "__main__":
    main()
