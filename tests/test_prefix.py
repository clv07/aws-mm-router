
import pytest

from router import prefix
from router.models import Request
from test_stage_router import table
from router.stage import StageRouter


def evidence(media=()):
    return prefix.Evidence("dialogue", "verified-token-sha", media, 3000, 3200)


def test_busy_stale_and_overwritten_slots_are_not_reusable():
    slots = prefix.ResidentSlots({"a": 1})
    slot = slots["a", 0]
    first = slot.reserve(1)
    assert slot.cached(evidence()) == 0
    assert slot.finish(1, first, evidence())
    cached = slot.cached(evidence())
    assert (cached, 3200 - cached, cached / 3200) == (3000, 200, .9375)
    assert slot.cached(evidence(("other-media",))) == 0
    second = slot.reserve(2)
    with pytest.raises(RuntimeError):
        slot.reserve(3)
    assert not slot.finish(1, first, evidence())
    assert slot.cached(evidence()) == 0
    assert slot.finish(2, second, None)
    assert slot.cached(evidence()) == 0


def test_slot_replay_reserves_and_prefers_verified_prompt_cost():
    router = StageRouter({"a":{"slots":1}, "b":{"slots":1}},
                         {"a":table(.1), "b":table(.1)}, {"a":1., "b":1.},
                         policy="stage-prefix", params={"hold":False})
    prime = Request(1, "02", "text", 3200, 0, 1000, prefix_by_node={"a": evidence()})
    follow = Request(2, "02", "text", 3200, 1, 1000,
                     prefix_by_node={"a": evidence()}, warm_prompt_by_node={"a": .5})
    assert router.dispatch(0, arrived=prime) == [(prime, "a")]
    assert router.active["a"][1]["slot_id"] == 0
    router.dispatch_adaptive(1, finished=(prime, "a", 1, True), telemetry={
        "actual_slot_id": 0, "usage_prompt_tokens": 3200, "processed_prompt_tokens": 3200,
        "server_cached_tokens": 0, "retained_tokens": 3200, "truncated": False,
    })
    assert router.options(follow, 1)[0]["cached_positions"] == 3000
    router.table["b"]["02"]["prompt_s"] = .1
    assert router.options(follow, 1)[0]["node"] == "b"
    router.healthy["b"] = False
    assert router.dispatch(1, arrived=follow) == [(follow, "a")]
    assert router.active["a"][2]["slot_id"] == 0
    queued = Request(3, "02", "text", 3200, 2, 1000)
    assert router.dispatch(2, arrived=queued) == []
    assert router.dispatch_adaptive(3, finished=(follow, "a", 2, False)) == [(queued, "a")]
    assert router.slots_inventory["a", 0].cached(evidence()) == 0


def test_stream_uses_final_slot_evidence_and_keeps_body_immutable():
    from benchmark import request_once
    from router.prefix import completion_body, observed_cached

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def iter_lines(self):
            yield b'data: {"choices":[{"delta":{"content":"ok"}}],"__verbose":{"id_slot":0,"stop":false}}'
            yield b'data: {"choices":[{"finish_reason":"stop"}],"__verbose":{"id_slot":1,"stop":true,"truncated":false,"tokens_cached":201}}'
            yield b'data: {"usage":{"prompt_tokens":200,"prompt_tokens_details":{"cached_tokens":100}},"timings":{"prompt_n":100}}'
            yield b'data: [DONE]'

    class Session:
        def post(self, url, *, json, **kwargs):
            assert json["id_slot"] == 1 and json["cache_prompt"] is True
            return Stream()

    body = {"cache_prompt": False}
    result = request_once(Session(), "http://test", completion_body(body, 1, True))
    assert body == {"cache_prompt": False}
    assert result["actual_slot_id"] == 1 and result["retained_tokens"] == 201
    assert observed_cached(result) == 100
    assert observed_cached({**result, "processed_prompt_tokens": 200}) is None


def test_pilot_requires_compatible_same_slot_and_cold_controls():
    from profile_reuse import verified_pair

    def sample(slot, processed, cached):
        return {"status": "ok", "actual_slot_id": slot, "usage_prompt_tokens": 3200,
                "processed_prompt_tokens": processed, "server_cached_tokens": cached,
                "truncated": False, "server_prompt_ms": 1000}

    cold = sample(0, 3200, 0)
    warm = sample(0, 200, 3000)
    wrong = sample(1, 3200, 0)
    assert verified_pair(cold, warm, wrong, cold, prefix_positions=3000)
    assert not verified_pair(cold, warm, sample(1, 200, 3000), cold, prefix_positions=3000)
    assert not verified_pair(cold, sample(1, 200, 3000), wrong, cold, prefix_positions=3000)
    assert not verified_pair(cold, warm, wrong, warm, prefix_positions=3000)


def test_live_replay_sends_followup_to_retained_slot(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import main

    monkeypatch.setattr(main, "OUT_DIR", tmp_path)
    router = StageRouter({"a": {"slots": 1}}, {"a": table(.1)}, {"a": 1.},
                         policy="stage-both", params={"hold": False})
    router.prefix_inputs = {
        "1": {"prefix_by_node": {"a": evidence()}},
        "2": {"prefix_by_node": {"a": evidence()}, "warm_prompt_by_node": {"a": .5}},
    }
    nodes = {"a": {"url": "http://fake", "model": "fake"}}
    trace = [dict(id=str(i), arrival_s=0, run="02", modality="text", size=3200,
                  input=i, deadline_s=100, ttft_deadline_s=100, tpot_slo_ms=1000)
             for i in (1, 2)]
    bodies = {str(i): {"fixture": i, "cache_prompt": False} for i in (1, 2)}

    def http(_session, _url, body, **_kwargs):
        assert body["id_slot"] == 0 and body["cache_prompt"] is True
        cached = 3000 if body["fixture"] == 2 else 0
        return {"status": "ok", "error": "", "output_tokens": 3, "e2e_s": .01, "ttft_s": .005,
                "decode_tok_s": 20., "prompt_tokens": 3200, "server_predicted_ms": 5.,
                "server_prompt_ms": 4., "actual_slot_id": 0, "usage_prompt_tokens": 3200,
                "processed_prompt_tokens": 3200 - cached, "server_cached_tokens": cached,
                "retained_tokens": 3202, "truncated": False}

    monkeypatch.setattr(main, "request_once", http)
    rows, _, _ = main.replay_adaptive(SimpleNamespace(max_drain_s=3), nodes, trace,
                                      router, bodies, {"run_id": "prefix-test", "policy": "stage-both"})
    assert all(body["cache_prompt"] is False for body in bodies.values())
    assert [r["predicted_cached_positions"] for r in rows] == [0, 3000]
    assert [r["observed_cached_positions"] for r in rows] == [0, 3000]
    assert (tmp_path / "requests_stage.csv").is_file()


def test_slot_probe_clears_prefix_after_server_state_changes():
    router = StageRouter({"a": {"slots": 1}}, {"a": table(.1)}, {"a": 1.},
                         policy="stage-prefix", params={"hold": False})
    snapshot = {0: {"id_task": 41, "n_prompt_tokens": 3202, "is_processing": False}}
    router.slot_probe = lambda node: snapshot
    prime = Request(1, "02", "text", 3200, 0, 1000, prefix_by_node={"a": evidence()})
    assert router.dispatch(0, arrived=prime) == [(prime, "a")]
    router.dispatch_adaptive(1, finished=(prime, "a", 1, True), telemetry={
        "actual_slot_id": 0, "usage_prompt_tokens": 3200, "processed_prompt_tokens": 3200,
        "server_cached_tokens": 0, "retained_tokens": 3202, "truncated": False,
    })
    assert router.slots_inventory["a", 0].cached(evidence()) == 3000
    snapshot.clear()
    follow = Request(2, "02", "text", 3200, 2, 1000,
                     prefix_by_node={"a": evidence()}, warm_prompt_by_node={"a": .5})
    assert router.dispatch(2, arrived=follow) == [(follow, "a")]
    assert router.active["a"][2]["cached_positions"] == 0


def test_profile_expands_verified_media_positions(tmp_path):
    import csv
    import json

    from profile_reuse import FIELDS, expanded_prefix, media_hashes, prepare_replay
    from loaders.multiturn import payload_hash

    body = {"messages": [{"content": [{"type": "image_url", "image_url": {
        "url": "data:image/jpeg;base64,YQ=="}}]}], "max_tokens": 128}
    media = media_hashes(body)
    assert expanded_prefix(20, [100, 110], [
        {"usage_prompt_tokens": 400}, {"usage_prompt_tokens": 410}], media) == 320
    assert expanded_prefix(20, [100, 110], [
        {"usage_prompt_tokens": 400}, {"usage_prompt_tokens": 411}], media) == 0

    signature = ("model", "build", 2, 4096)
    caps = tmp_path / "capabilities.json"
    caps.write_text(json.dumps({"node": {"signature": signature, "slot_control": True,
                                        "modalities": ["image"]}}))
    pilot = tmp_path / "pilot.csv"
    with pilot.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for kind, slot, cached, encoding, prompt in (
            ("cold", 0, 0, 300, 800), ("warm", 0, 320, 0, 100),
            ("wrong", 1, 0, 300, 800), ("disabled", 0, 0, 300, 800),
        ):
            writer.writerow(dict(node="node", kind=kind, output_mode="natural", status="ok",
                                 payload_sha256=payload_hash(body), prefix_positions=320,
                                 prefix_sha256="template", media_hashes=json.dumps(media),
                                 actual_slot_id=slot, usage_prompt_tokens=400, truncated=False,
                                 processed_prompt_tokens=400 - cached, server_cached_tokens=cached,
                                 output_tokens=2, encoding_ms=encoding, server_prompt_ms=prompt,
                                 server_predicted_ms=100))
    trace = [dict(id="1", dataset="visdial", modality="image", run="10", session_id="d")]
    table = {"node": {}}
    args = (pilot, {"node": signature}, trace, {"1": body}, "natural", table)
    assert prepare_replay(*args, reuse=False) == {}
    assert table["node"]["10"]["prompt_s"] == .8
    inputs = prepare_replay(*args, reuse=True)
    assert inputs["1"]["prefix_by_node"]["node"].media_hashes == media
    assert inputs["1"]["warm_prompt_by_node"]["node"] == .1
    caps.write_text(json.dumps({"node": {"signature": signature, "slot_control": True,
                                        "modalities": ["text"]}}))
    assert prepare_replay(*args, reuse=True) == {}
    assert table["node"]["10"]["prompt_s"] == .8


@pytest.mark.parametrize("policy", ("stage-prefix", "stage-both"))
def test_prefix_policy_waits_for_overdue_slot_to_be_released(policy):
    router = StageRouter(
        {"a": {"slots": 1}}, {"a": table(.1)}, {"a": 1.},
        policy=policy, params={"hold": False},
    )
    active = Request(1, "02", "text", 3200, 0, 1000)
    queued = Request(2, "02", "text", 3200, 100, 1000)
    assert router.dispatch(0, arrived=active) == [(active, "a")]
    router.mark_first_token(active, "a", 7.0)

    assert router.dispatch(100, arrived=queued) == []
    assert router.slots_inventory["a", 0].owner == active.id
    assert router.dispatch(101, finished=(active, "a", 101, True)) == [(queued, "a")]
    assert router.slots_inventory["a", 0].owner == queued.id
