"""Check the shared live replay entry point without an AWS cluster."""

from contextlib import nullcontext
import sys
from types import SimpleNamespace

import pytest

import main
from benchmark import RUNS


@pytest.mark.parametrize("policy", (
    "least", "ect", "stage", "stage-split", "stage-tpot", "stage-prefix", "stage-both",
))
def test_policies_accept_the_same_mixed_trace(tmp_path, monkeypatch, policy):
    trace = [
        dict(id="1", arrival_s="0", run="00", modality="chat", size="short", input="0",
             deadline_s="100", ttft_deadline_s="100", tpot_slo_ms="1000"),
        dict(id="2", arrival_s="0", run="10", modality="image", size="1", input="1",
             deadline_s="100", ttft_deadline_s="100", tpot_slo_ms="1000",
             dataset="visdial", context_id="img", session_id="dialogue",
             turn_id="1", is_followup="1"),
    ]
    bodies = {q["id"]: {"messages": [], "cache_prompt": False, "max_tokens": 128} for q in trace}
    table = {run: dict(prompt_s=.2, tpot_s=.1, out=2, prompt_tokens=400) for run in RUNS}
    nodes = {"node": {"url": "http://test", "ssh": "test", "peer": "test"}}
    calls = []

    def prepare(profile, signatures, received, payloads, output, tables, reuse):
        assert received == trace and payloads == bodies and output == "natural"
        assert signatures == {"node": ("model", "build", 2, 4096)}
        assert reuse is (policy in ("stage-prefix", "stage-both"))
        tables["node"]["10"] = table["04"]
        return {}

    def reset(*args):
        calls.append("reset")

    def http(_session, _url, body, **_kwargs):
        calls.append(body)
        assert body["cache_prompt"] is (policy == "stage-split")
        assert body["verbose"] is True
        return dict(status="ok", error="", e2e_s=.02, ttft_s=.01, output_tokens=2,
                    decode_tok_s=20., prompt_tokens=400, usage_prompt_tokens=400,
                    processed_prompt_tokens=400, server_cached_tokens=0, truncated=False,
                    server_prompt_ms=10., server_predicted_ms=10., encoding_ms=2.,
                    actual_slot_id=body.get("id_slot"))

    monitor = SimpleNamespace(samples=[], metrics=lambda: (None, None))
    monkeypatch.setattr(main, "RemoteSamples", lambda _host: nullcontext(monitor))
    monkeypatch.setattr(main, "OUT_DIR", tmp_path)
    monkeypatch.setattr(main, "setup_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(main, "load_nodes", lambda _: nodes)
    monkeypatch.setattr(main, "read_trace", lambda *_: trace)
    monkeypatch.setattr(main, "server_info", lambda _: ("model", "build", 2, 4096))
    monkeypatch.setattr(main, "load_stage_table", lambda *_: {"node": dict(table)})
    monkeypatch.setattr(main, "load_decode_slowdown", lambda _: {"node": 1.})
    monkeypatch.setattr(main, "node_model", lambda _: (
        {"node": {run: .4 for run in RUNS}}, set(), {"node": 1.},
    ))
    monkeypatch.setattr(main, "load_datasets", lambda _: {})
    monkeypatch.setattr(main, "build_requests", lambda *args, **kwargs: bodies)
    monkeypatch.setattr(main, "prepare_replay", prepare)
    monkeypatch.setattr(main, "reset_slots", reset)
    monkeypatch.setattr(main, "request_once", http)
    monkeypatch.setattr(sys, "argv", ["main.py", "run", "--trace", "trace.csv",
                                     "--policy", policy, "--cluster", "fake",
                                     "--reuse-profile", "pilot.csv", "--no-warmup"])
    main.main()
    assert calls[0] == "reset" and len(calls) == 3
    rows = main.read_csv(tmp_path / "requests_dialogue.csv")
    assert {(r["id"], r["dataset"], r["observed_cached_positions"]) for r in rows} == {
        ("1", "", "0"), ("2", "visdial", "0"),
    }
    groups = {r["group"] for r in main.read_csv(tmp_path / "summary_dialogue.csv")}
    assert {"all", "chat", "image", "followup", "image:followup"} <= groups
