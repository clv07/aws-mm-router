
import hashlib
import json

import pytest

from loaders import multiturn


def test_manifest_payload_preserves_media_and_native_history(tmp_path):
    media = tmp_path / "sample.jpg"
    media.write_bytes(b"sample")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({
        "dataset": "visdial", "context_id": "img-1", "source_id": "row-1",
        "context": "A caption", "media": [{"path": media.name,
             "sha256": hashlib.sha256(b"sample").hexdigest()}],
        "turns": [{"question": "First?", "answer": "Yes."},
                  {"question": "Second?", "answer": "No."},
                  {"question": "Third?", "answer": "Maybe."}],
    }) + "\n")
    dialogue = multiturn.load_manifest(manifest)["visdial", "img-1"]
    first = multiturn.dialogue_payload(dialogue, 0)
    second = multiturn.dialogue_payload(dialogue, 1)
    assert first["messages"] == second["messages"][:2]
    assert second["messages"][0]["content"][0]["image_url"]["url"] == "data:image/jpeg;base64,c2FtcGxl"
    assert second["messages"][2:] == [
        {"role": "assistant", "content": "Yes."},
        {"role": "user", "content": "Second?"},
    ]
    assert second == multiturn.dialogue_payload(dialogue, 1)
    assert not second["cache_prompt"]
    with pytest.raises(ValueError, match="context"):
        multiturn.dialogue_payload(dialogue, 1, prompt_positions=70, context_size=128)
    media.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        multiturn.load_manifest(manifest)


def test_overlay_preserves_arrivals_and_keeps_session_turns_in_order():
    import random

    from tracegen import overlay_dialogues

    rows = [{"id": i, "arrival_s": f"{i}.0", "modality": "text" if i % 2 else "chat",
             "run": "01" if i % 2 else "00"} for i in range(14)]
    dialogues = {("quac", "t"): {"media_size": 0}}
    cold = {("quac", "t", turn): {"deadline_s": 10, "ttft_deadline_s": 4,
                                 "tpot_slo_ms": 500, "prompt_tokens": 300 + turn}
            for turn in range(3)}
    first = overlay_dialogues(rows, dialogues, cold, .5, random.Random(1))
    assert first == overlay_dialogues(rows, dialogues, cold, .5, random.Random(1))
    assert [r["arrival_s"] for r in first] == [r["arrival_s"] for r in rows]
    converted = [r for r in first if r.get("dataset")]
    assert [r["turn_id"] for r in converted] == [0, 1, 2]
    assert [r["is_followup"] for r in converted] == [0, 1, 1]
    assert {r["session_id"] for r in converted} == {"quac:t"}
    assert all(r["run"] == "09" and r["modality"] == "text" for r in converted)
    assert [r["size"] for r in converted] == [300, 301, 302]


def test_checked_in_multimodal_contexts_use_model_media_fields():
    from collections import Counter
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "data/reuse/manifest.jsonl"
    dialogues = multiturn.load_manifest(path)
    assert Counter(dataset for dataset, _ in dialogues) == {
        "quac": 5, "visdial": 5, "audio-dialogues": 5,
    }
    for (dataset, _), dialogue in dialogues.items():
        if dataset == "quac":
            continue
        assert len(dialogue["turns"]) == 3
        body = multiturn.dialogue_payload(dialogue, 2)
        kind = "image_url" if dataset == "visdial" else "input_audio"
        assert body["messages"][0]["content"][0]["type"] == kind
        assert dialogue["media_size"] > 0
