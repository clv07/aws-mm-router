"""Multi-turn dialogues (CoQA text, LLaVA-Instruct image, Audio Dialogues audio) for the KV-reuse runs 09-11:
manifest builder and reader, turn payloads and prefix hashes.

  python src/loaders/multiturn.py --download     # dataset/reuse/manifest.jsonl + media
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from benchmark import payload
from loaders.coco import COCODataset

REUSE_RUNS = {"09": ("text", "coqa"), "10": ("image", "llava"), "11": ("audio", "audiodialogues")}
MANIFEST_DIR = Path("dataset/reuse")
MANIFEST = "manifest.jsonl"   # file name inside a manifest folder
TURNS = 3                       # turns kept per dialogue
PROMPT_BUDGET = 4096 - 128 - 256   # tokens: slot context - output - chat template and margin
IMAGE_TOKENS = 523                 # Phase 1 run 04 (one COCO image + question)


def load_manifest(folder: str | Path) -> dict[tuple[str, str], dict]:
    """Dialogues of a manifest folder by (dataset, context_id), each with its run and its context's SHA256 checked."""
    path = Path(folder) / MANIFEST
    run_of = {value: run for run, value in REUSE_RUNS.items()}
    dialogues = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        d = json.loads(line)
        modality, context = d["modality"], d["context"]
        d["run"] = run_of.get((modality, d["dataset"]))
        if d["run"] is None:
            raise ValueError(f"{path}:{line_no}: unsupported dataset {d['dataset']!r} / modality {modality!r}")
        # media paths are relative to the manifest
        media = None if modality == "text" else path.parent / context[modality]
        data = context["text"].encode("utf-8") if media is None else media.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != context["sha256"]:
            raise ValueError(f"{path}:{line_no}: context {d['context_id']} sha256 {digest} "
                             f"!= manifest {context['sha256']}")
        if [t["turn_id"] for t in d["turns"]] != list(range(len(d["turns"]))):
            raise ValueError(f"{path}:{line_no}: turns of {d['context_id']} are not numbered 0, 1, ...")
        key = (d["dataset"], d["context_id"])
        if key in dialogues:
            raise ValueError(f"{path}:{line_no}: duplicate dialogue {key}")
        if media is not None:
            d["media_url"] = COCODataset._data_url(media)   # same base64 data URL as the COCO loader
        dialogues[key] = d
    return dialogues


def dialogue_payload(dialogue: dict, turn_id: int, output_mode: str = "natural") -> dict:
    """HTTP body of one turn: context with the first question, earlier reference answers, current question."""
    turns = dialogue["turns"]
    modality, first = dialogue["modality"], turns[0]["question"]
    if modality == "text":
        content = [{"type": "text", "text": f"{dialogue['context']['text']}\n\n{first}"}]
    else:
        content = [{"type": modality, modality: dialogue["media_url"]}, {"type": "text", "text": first}]
    messages = [{"role": "user", "content": content}]
    for k in range(1, turn_id + 1):
        messages.append({"role": "assistant", "content": turns[k - 1]["answer"]})
        messages.append({"role": "user", "content": turns[k]["question"]})
    # benchmark.payload converts loader-style messages and sets the body keys
    source = SimpleNamespace(messages=lambda setting, start: messages)
    return payload(source, modality, turn_id, 0, output_mode)


def json_sha256(value) -> str:
    """SHA256 of a JSON value in canonical form."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def prefix_hashes(body: dict) -> tuple[str, str | None]:
    """(prompt_hash, parent_hash): SHA256 of the turn's messages and of the previous turn's messages."""
    messages = body["messages"]
    return json_sha256(messages), (json_sha256(messages[:-2]) if len(messages) > 1 else None)


def build(root: Path = MANIFEST_DIR, per_dataset: int = 5) -> None:
    """Write manifest.jsonl from the longest fitting CoQA stories and the first fitting LLaVA-Instruct dialogues."""
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    import requests

    def tokens(text):
        return len(text) / 4   # rough count; the budget leaves a margin

    root.mkdir(parents=True, exist_ok=True)
    lines = []
    # coqa: longest stories whose first TURNS turns fit
    stories = []
    for idx, row in enumerate(load_dataset("stanfordnlp/coqa", split="validation")):
        qs, ans = row["questions"][:TURNS], row["answers"]["input_text"][:TURNS]
        if len(qs) == TURNS and tokens(row["story"] + "".join(qs + ans)) <= PROMPT_BUDGET:
            stories.append({**row, "id": idx})   # the HF release has no story id: validation row index
    stories.sort(key=lambda r: (-len(r["story"]), r["id"]))
    for i, row in enumerate(stories[:per_dataset]):
        lines.append({"dataset": "coqa", "context_id": f"coqa-{i:04d}", "modality": "text",
                      "source_id": f"validation/{row['id']}",
                      "context": {"text": row["story"], "sha256": hashlib.sha256(row["story"].encode()).hexdigest()},
                      "turns": [{"turn_id": k, "question": q, "answer": a} for k, (q, a) in
                                enumerate(zip(row["questions"][:TURNS], row["answers"]["input_text"][:TURNS]))]})
    # llava: first dialogues with TURNS turns that fit, image from COCO train2017
    path = hf_hub_download("liuhaotian/LLaVA-Instruct-150K", "conversation_58k.json", repo_type="dataset")
    (root / "llava").mkdir(exist_ok=True)
    count = 0
    for conv in json.loads(Path(path).read_text(encoding="utf-8")):
        turns = conv["conversations"]
        pairs = [(turns[j]["value"].replace("<image>", "").strip(), turns[j + 1]["value"].strip())
                 for j in range(0, len(turns) - 1, 2)][:TURNS]
        if len(pairs) < TURNS or IMAGE_TOKENS + tokens("".join(q + a for q, a in pairs)) > PROMPT_BUDGET:
            continue
        image = root / "llava" / conv["image"]
        if not image.exists():
            resp = requests.get(f"http://images.cocodataset.org/train2017/{conv['image']}", timeout=60)
            resp.raise_for_status()
            image.write_bytes(resp.content)
        lines.append({"dataset": "llava", "context_id": f"llava-{count:04d}", "modality": "image",
                      "source_id": conv["id"],
                      "context": {"image": f"llava/{conv['image']}",
                                  "sha256": hashlib.sha256(image.read_bytes()).hexdigest()},
                      "turns": [{"turn_id": k, "question": q, "answer": a} for k, (q, a) in enumerate(pairs)]})
        count += 1
        if count == per_dataset:
            break
    (root / MANIFEST).write_text("".join(json.dumps(d) + "\n" for d in lines), encoding="utf-8")
    print(f"{len(lines)} dialogues -> {root / MANIFEST}")




if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--root", default=str(MANIFEST_DIR))
    parser.add_argument("--per-dataset", type=int, default=5)
    args = parser.parse_args()
    if args.download:
        build(Path(args.root), args.per_dataset)
        print(f"checked {len(load_manifest(args.root))} dialogues")
