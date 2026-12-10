"""Fixed-size conversation cohort for the Azure team experiment."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import random

import macro_config as C
import macro_core as core
from loaders.multiturn import DATASETS, dialogue_payload, load_manifest, payload_hash
from macro_dialogues import TURNS, verify_mixed
from profile_reuse import media_hashes, usable_encoding
import tracegen


def cold_problem(row, digest, media, cap, context_limit):
    if row is None:
        return "missing cold measurement"
    if (
        row["payload_sha256"] != digest
        or tuple(json.loads(row["media_hashes"])) != media
    ):
        return "payload or media hash mismatch"
    if (
        row["status"] != "ok"
        or row["truncated"] == "True"
        or row["server_cached_tokens"] not in ("", "0")
    ):
        return "failed, truncated or cached cold request"
    try:
        full = int(row["usage_prompt_tokens"])
        if full < 1 or full + cap > context_limit:
            return "prompt outside slot budget"
        if int(row["output_tokens"]) < 2:
            return "fewer than two output tokens"
        for field in ("ttft_s", "e2e_s", "server_prompt_ms", "server_predicted_ms"):
            value = float(row[field])
            if not math.isfinite(value) or value <= 0:
                return f"invalid {field}"
    except (ValueError, TypeError):
        return "invalid pilot timing or token count"
    return None


def checked_capabilities(pilot, nodes):
    caps = json.loads(pilot.with_name("capabilities.json").read_text())
    if set(caps) != set(nodes):
        raise ValueError(f"{pilot}: pilot capability nodes differ from the configured nodes")
    for node, capability in caps.items():
        if "error" in capability:
            raise ValueError(f"{pilot}: {node} pilot error: {capability['error']}")
        signature = capability.get("signature")
        if not isinstance(signature, list) or len(signature) != 4 or type(signature[3]) is not int or signature[3] < 1:
            raise ValueError(f"{pilot}: {node} has an invalid pilot signature or context limit")
    if not any(c.get("slot_control") is True for c in caps.values()):
        raise ValueError(f"{pilot}: no node verified slot control; inspect the pilot controls")
    return caps


def choose_contexts(dialogues, pilot, nodes, output):
    caps = checked_capabilities(pilot, nodes)
    samples = {}
    with pilot.open(newline="") as f:
        for r in csv.DictReader(f):
            if (
                r["kind"] != "cold"
                or r["node"] not in nodes
                or r["output_mode"] != output
            ):
                continue
            key = r["dataset"], r["context_id"], int(r["turn_id"]), r["node"]
            if key in samples:
                raise ValueError(f"duplicate cold measurement {key}")
            samples[key] = r
    selected = {dataset: [] for dataset in C.TEAM_DATASETS}
    reasons = defaultdict(list)
    evidence = {}
    for (dataset, context), dialogue in dialogues.items():
        if len(selected[dataset]) == C.TEAM_SESSIONS:
            continue
        problems = []
        for turn in range(TURNS):
            body = dialogue_payload(dialogue, turn, output)
            digest, media = payload_hash(body), media_hashes(body)
            by_node = {}
            for node in nodes:
                sample = samples.get((dataset, context, turn, node))
                problem = cold_problem(
                    sample,
                    digest,
                    media,
                    body["max_tokens"],
                    caps[node]["signature"][3],
                )
                if problem:
                    problems.append(f"{context} turn {turn} {node}: {problem}")
                else:
                    try:
                        timing = {
                            k: float(sample[k])
                            for k in ("encoding_ms", "server_prompt_ms")
                        }
                    except (TypeError, ValueError):
                        timing = {}
                    by_node[node] = (
                        timing["encoding_ms"] if usable_encoding(timing) else None
                    )
            evidence[dataset, context, turn] = by_node
        if problems:
            reasons[dataset].extend(problems)
        else:
            selected[dataset].append(context)
    for dataset, contexts in selected.items():
        if len(contexts) < C.TEAM_SESSIONS:
            raise ValueError(
                f"{dataset}: {len(contexts)} eligible contexts, need {C.TEAM_SESSIONS}; "
                + "; ".join(reasons[dataset])
            )
    return selected, evidence


def cohort(rows):
    """Validate actual session membership and order, including when reopening a trace for the queue."""
    sessions = {dataset: defaultdict(list) for dataset in C.TEAM_DATASETS}
    for row in rows:
        dataset = row.get("dataset")
        if not dataset:
            continue
        context = row["context_id"]
        turn = int(row["turn_id"])
        if (
            dataset not in sessions
            or (row["run"], row["modality"]) != DATASETS[dataset]
            or not context
            or row["session_id"] != f"{dataset}:{context}"
            or int(row["is_followup"]) != int(turn > 0)
            or int(row["input"]) != turn
            or row["cid"]
        ):
            raise ValueError(f"invalid dialogue metadata for request {row['id']}")
        sessions[dataset][context].append(turn)
    for dataset, group in sessions.items():
        if len(group) != C.TEAM_SESSIONS or any(
            turns != list(range(TURNS)) for turns in group.values()
        ):
            raise ValueError(
                f"{dataset}: expected {C.TEAM_SESSIONS} complete ordered three-turn sessions"
            )
    return {dataset: sorted(group) for dataset, group in sessions.items()}


def cohort_summary(contexts, total_rows):
    counts = {
        d: {
            "sessions": len(ids),
            "turns": TURNS * len(ids),
            "followups": (TURNS - 1) * len(ids),
        }
        for d, ids in contexts.items()
    }
    turns = sum(c["turns"] for c in counts.values())
    return {
        "selected_contexts": contexts,
        "per_dataset": counts,
        "dialogue_requests": turns,
        "dialogue_sessions": turns // TURNS,
        "followups": turns - turns // TURNS,
        "dialogue_share": turns / total_rows,
    }


def overlay(args, rows, factors, ttft):
    if (
        not (args.nodes and args.reuse_profile and args.manifest_dir)
        or args.output != "natural"
    ):
        raise ValueError(
            "fixed sessions require nodes, a merged pilot, a mixed manifest and natural output"
        )
    pilot = Path(args.reuse_profile)
    manifest_hash = verify_mixed(args.manifest_dir)
    dialogues = load_manifest(Path(args.manifest_dir) / "manifest.jsonl")
    nodes = core.load_nodes(args.nodes)
    selected, evidence = choose_contexts(dialogues, pilot, nodes, args.output)
    # Dialogue factors inherit the ordinary CoQA and VQA request factors. Audio shares the CoQA budget.
    donors = {"coqa": "21", "visdial": "20", "audio-dialogues": "21"}
    cold = tracegen.measured_dialogue_slos(
        pilot, args.output, nodes, factors, ttft, args.tpot_slo
    )
    rng = random.Random(f"{args.seed}:mixed-dialogues")
    available = {
        run: [i for i, r in enumerate(rows) if r["run"] == run]
        for run in sorted(set(donors.values()))
    }
    for run, positions in available.items():
        need = list(donors.values()).count(run) * C.TEAM_SESSIONS * TURNS
        if len(positions) < need:
            raise ValueError(f"run {run}: need {need} positions, have {len(positions)}")
        rng.shuffle(positions)
    cold_encoding = {}
    for dataset, contexts in selected.items():
        run, modality = DATASETS[dataset]
        positions = available[donors[dataset]]
        chosen = sorted(positions.pop() for _ in range(len(contexts) * TURNS))
        for index, position in enumerate(chosen):
            context, turn = contexts[index // TURNS], index % TURNS
            key = dataset, context, turn
            m = cold[key]
            size = (
                m["prompt_tokens"]
                if modality == "text"
                else dialogues[dataset, context]["media_size"]
            )
            row = rows[position]
            row.update(
                run=run,
                modality=modality,
                size=size,
                input=turn,
                cid="",
                dataset=dataset,
                context_id=context,
                session_id=f"{dataset}:{context}",
                turn_id=turn,
                is_followup=int(turn > 0),
                prompt_tokens_est=m["prompt_tokens"],
                slo_factor=factors[modality],
                **{k: m[k] for k in ("deadline_s", "ttft_deadline_s", "tpot_slo_ms")},
            )
            if modality != "text":
                cold_encoding[str(row["id"])] = evidence[key]
    contexts = cohort(rows)
    return rows, {
        **cohort_summary(contexts, len(rows)),
        "nodes_sha256": core.file_sha256(args.nodes),
        "profile_inputs": core.profile_input_hashes(args.nodes),
        "cold_encoding_ms": cold_encoding,
        "manifest_dir": str(args.manifest_dir),
        "manifest_sha256": manifest_hash,
        "reuse_profile": str(pilot),
        "pilot_sha256": core.file_sha256(pilot),
        "capabilities_sha256": core.file_sha256(pilot.with_name("capabilities.json")),
    }
