"""Fixed native dialogues and their self-contained replay messages."""

from __future__ import annotations

import base64
from hashlib import sha256
import json
import mimetypes
import wave
from pathlib import Path

DATASETS = {"quac": ("09", "text"), "visdial": ("10", "image"),
            "audio-dialogues": ("11", "audio")}
DIALOGUE_RUNS = {run: modality for run, modality in DATASETS.values()}
TRACE_FIELDS = ("dataset", "context_id", "session_id", "turn_id", "is_followup")


def load_manifest(path):
    """Read JSONL keyed by (dataset, context_id), verifying local media before use."""
    path = Path(path)
    dialogues = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        entry = json.loads(line)
        key = entry["dataset"], entry["context_id"]
        if key in dialogues or key[0] not in DATASETS or not all(key) or not entry["source_id"]:
            raise ValueError(f"{path}:{line_no}: invalid or duplicate dialogue {key}")
        _, modality = DATASETS[key[0]]
        if len(entry["turns"]) < 3 or any(
            not isinstance(turn.get(field), str) or not turn[field].strip()
            for turn in entry["turns"] for field in ("question", "answer")
        ):
            raise ValueError(f"{path}:{line_no}: incomplete dialogue turns")
        text = entry.get("context", "")
        media = entry.get("media", [])
        if not isinstance(text, str) or (modality == "text" and (not text.strip() or media)):
            raise ValueError(f"{path}:{line_no}: invalid text context")
        if modality != "text" and not media:
            raise ValueError(f"{path}:{line_no}: missing {modality} media")
        content = []
        size = len(media) if modality == "image" else 0
        for asset in media:
            base = path.parent.resolve()
            file = (base / asset["path"]).resolve()
            if not file.is_relative_to(base):
                raise ValueError(f"{path}:{line_no}: media must be inside the manifest directory")
            raw = file.read_bytes()
            if sha256(raw).hexdigest() != asset["sha256"]:
                raise ValueError(f"{path}:{line_no}: media SHA256 mismatch for {file.name}")
            mime = mimetypes.guess_type(file)[0]
            if mime is None or not mime.startswith(modality + "/"):
                raise ValueError(f"{path}:{line_no}: unexpected media type for {file.name}")
            if modality == "audio":
                if mime in ("audio/wav", "audio/x-wav"):
                    with wave.open(str(file), "rb") as wav:
                        size += wav.getnframes() / wav.getframerate()
                else:
                    import soundfile
                    size += soundfile.info(file).duration
            encoded = base64.b64encode(raw).decode("ascii")
            url = f"data:{mime};base64,{encoded}"
            if modality == "image":
                content.append({"type": "image_url", "image_url": {"url": url}})
            else:
                content.append({"type": "input_audio", "input_audio": {"data": url}})
        if text:
            content.append({"type": "text", "text": text})
        dialogues[key] = {**entry, "content": content, "media_size": size}
    return dialogues


def dialogue_payload(dialogue, turn_id, output_mode="natural", *,
                     prompt_positions=None, context_size=None):
    """Use one context message followed by published Q&A and the current question."""
    from benchmark import completion_payload

    turns = dialogue["turns"]
    if not 0 <= turn_id < len(turns):
        raise ValueError(f"invalid turn {turn_id} for {dialogue['context_id']}")
    messages = [{"role": "user", "content": [part.copy() for part in dialogue["content"]]}]
    for i, turn in enumerate(turns[:turn_id + 1]):
        messages.append({"role": "user", "content": turn["question"]})
        if i < turn_id:
            messages.append({"role": "assistant", "content": turn["answer"]})
    body = completion_payload(messages, output_mode)
    if context_size is not None and (
        prompt_positions is None or prompt_positions < 1
        or prompt_positions + body["max_tokens"] > context_size
    ):
        raise ValueError("measured prompt and output exceed the slot context budget, or are unknown")
    return body


def payload_hash(body):
    raw = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(raw.encode("utf-8")).hexdigest()
