"""Measure same-slot follow-up reuse with explicit cold and wrong-slot controls."""

from __future__ import annotations

import argparse
import base64
from hashlib import sha256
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


def media_hashes(body):
    """Hash ordered media bytes from the exact replay prefix."""
    hashes = []
    for part in body["messages"][0]["content"]:
        if part["type"] == "image_url":
            uri = part["image_url"]["url"]
        elif part["type"] == "input_audio":
            uri = part["input_audio"]["data"]
        else:
            continue
        hashes.append(sha256(base64.b64decode(uri.split(",", 1)[1], validate=True)).hexdigest())
    return tuple(hashes)


def expanded_prefix(rendered, lengths, cold, media):
    """Replace media placeholders using the expansion measured in every cold prompt."""
    if (not rendered or len(lengths) != len(cold)
            or any(type(row.get("usage_prompt_tokens")) is not int for row in cold)):
        return 0
    offsets = {row["usage_prompt_tokens"] - length for row, length in zip(cold, lengths)}
    if len(offsets) != 1:
        return 0
    offset = offsets.pop()
    if (media and offset <= 0) or (not media and offset != 0):
        return 0
    positions = rendered + offset
    return positions if all(positions < row["usage_prompt_tokens"] for row in cold) else 0


def usable_encoding(row):
    ms = row.get("encoding_ms")
    return finite_positive(row.get("server_prompt_ms")) and isinstance(ms, (float, int)) and 0 <= ms <= row["server_prompt_ms"]


def probe_node(session, url, signature, dialogues, output_mode, emit):
    _, _, slots, ctx = signature
    if not slots or not ctx:
        raise ValueError("The pilot requires visible slots and a reported context size")
    support = set()
    slot_control = False
    for dialogue in dialogues:
        dataset = dialogue["dataset"]
        run, modality = DATASETS[dataset]
        bodies = [dialogue_payload(dialogue, turn, output_mode) for turn in range(3)]
        media = media_hashes(bodies[0])
        try:
            rendered, token_hash, lengths = text_prefix(session, url, bodies)
        except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
            print(f"{url}: rendered prefix unavailable: {exc}", flush=True)
            rendered, token_hash, lengths = 0, "", []
        cold = []
        for body in bodies:
            reset_slots(session, url, slots)
            row = request_once(session, url, completion_body(body, 0, False))
            cold.append(row)
        positions = expanded_prefix(rendered, lengths, cold, media)
        verified = False
        comparisons = []
        if slots >= 2 and positions and all(
            observed_cached(row) == 0 and row.get("status") == "ok"
            and row["usage_prompt_tokens"] + body["max_tokens"] <= ctx
            and (not media or (finite_positive(row.get("encoding_ms")) and usable_encoding(row)))
            for row, body in zip(cold, bodies)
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
            if media:
                verified = verified and all(group["warm"].get("encoding_ms") == 0 for group in groups.values())
            if verified:
                slot_control = True
                support.add(modality)

        for turn, kind, row in [(t, "cold", r) for t, r in enumerate(cold)] + comparisons:
            emit({
                "dataset": dataset, "modality": modality, "run": run,
                "context_id": dialogue["context_id"], "turn_id": turn, "kind": kind,
                "payload_sha256": payload_hash(bodies[turn]), "output_mode": output_mode,
                "media_hashes": json.dumps(media),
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
    "output_mode", "prefix_positions", "prefix_sha256", "media_hashes", *RESULT_FIELDS,
]


def prepare_replay(path, signatures, trace, bodies, output_mode, table, reuse):
    """Attach paired costs only to exact measured inputs on matching servers."""
    path = Path(path)
    caps = json.loads(path.with_name("capabilities.json").read_text(encoding="utf-8"))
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
            for name in ("server_prompt_ms", "server_predicted_ms", "encoding_ms"):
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
            if (cold.get("status") != "ok" or cold.get("truncated") is True
                    or type(full) is not int or full < 1 or cold.get("server_cached_tokens") not in (None, 0)
                    or not all(finite_positive(v) for v in (prompt_ms, decode_ms, out))
                    or full + body["max_tokens"] > signature[3]):
                raise ValueError(f"{node}: request {q['id']} has no compatible in-budget cold measurement")
            costs.setdefault(q["run"], []).append({
                "prompt_s": prompt_ms / 1000, "tpot_s": decode_ms / out / 1000,
                "out": out, "prompt_tokens": full,
            })
            positions = cold.get("prefix_positions")
            if (not reuse or not positions or not cold["prefix_sha256"]
                    or not caps[node].get("slot_control")
                    or q["modality"] not in caps[node].get("modalities", [])):
                continue
            media = media_hashes(body)
            if (tuple(json.loads(cold.get("media_hashes") or "[]")) != media
                    or (q["modality"] in ("image", "audio") and
                        (not media or not finite_positive(cold.get("encoding_ms")) or not usable_encoding(cold)))):
                continue
            request_inputs = inputs.setdefault(q["id"], {
                "prefix_by_node": {}, "warm_prompt_by_node": {},
            })
            request_inputs["prefix_by_node"][node] = Evidence(
                q["session_id"], cold["prefix_sha256"], media, positions, full,
            )
            if (all(kind in kinds for kind in ("warm", "wrong", "disabled"))
                    and (not media or kinds["warm"].get("encoding_ms") == 0)) and verified_pair(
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
    if any("error" in result for result in status.values()):
        raise SystemExit("Incomplete cold profiling; see capabilities.json")


if __name__ == "__main__":
    main()
