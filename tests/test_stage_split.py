"""EP+D split in the stage router (policy stage-split): router decisions, simulator node, live replay."""
import threading
from types import SimpleNamespace

import pytest

from benchmark import RUNS
from router.models import Request
from router.stage import StageRouter
import main
import stagesim

# Node p does prompt work 4x faster; node d decodes 6x faster (like c7a and m8g).
PROMPT = {"00": 0.2, "01": 3.0, "02": 7.0, "03": 22.0, "04": 6.0, "05": 10.0, "06": 20.0,
          "07": 8.0, "08": 16.0}


def table(prompt_x, tpot):
    return {run: {"prompt_s": PROMPT[run] * prompt_x, "tpot_s": tpot, "out": 100.0,
                  "prompt_tokens": 100.0} for run in RUNS}


def make_router(split=True, slots=2, **params):
    nodes = {"p": {"slots": slots}, "d": {"slots": slots}}
    tables = {"p": table(1.0, 0.3), "d": table(4.0, 0.05)}
    return StageRouter(nodes, tables, {"p": 1.0, "d": 1.0}, seed=0,
                       params={"split": split, **params}, policy="stage-split")


def req(rid, run, arrival=0.0, deadline=1e9):
    return Request(rid, run, RUNS[run][0], 100.0, arrival, deadline)


def test_split_beats_both_nodes_alone():
    router = make_router()
    r = req(1, "04")                                  # p: 6 + 30 s, d: 24 + 5 s, split: 6 + move + 5 s
    out = router.dispatch(0.0, arrived=r)
    assert out == [(r, "p")]
    assert router.role("p", 1) == "split_src" and router.role("d", 1) == "pending"
    assert router.splits[1]["dst"] == "d"
    assert router.slot_of("p", 1) == 0 and router.slot_of("d", 1) is None
    move = router.move_s(r)
    assert router.active["p"][1]["finish"] == pytest.approx(6.0 + move)
    assert router.active["d"][1]["occupy_from"] == pytest.approx(6.0 + move)


def test_split_ttft_counts_the_move():
    router = make_router()
    r = req(1, "04")
    c = router.evaluate_split(r, "p", "d", 0.0, 0.0)
    assert c["ttft_s"] == pytest.approx(6.0 + router.move_s(r))
    assert c["completion_s"] == pytest.approx(6.0 + router.move_s(r) + 5.0)


def test_kv_ready_binds_decode_on_planned_dst_and_frees_src():
    router = make_router()
    r = req(1, "04")
    router.dispatch(0.0, arrived=r)
    router.mark_http_start(r, "p", 0.0)
    router.mark_first_token(r, "p", 6.0)
    out = router.kv_ready(r, 6.6)
    assert out == [(r, "d")]
    assert 1 not in router.active["p"] and router.slot_of("p", 1) is None
    assert router.role("d", 1) == "split_dst" and router.slot_of("d", 1) == 0
    assert router.active["d"][1]["bind_s"] == pytest.approx(router.params["restore_s"])
    router.mark_http_start(r, "d", 6.6)
    router.dispatch(12.0, finished=(r, "d", 12.0, True))
    assert not router.splits and not router.active["d"] and not router.slot_ids["d"]
    # A split request's timings do not train the per-node prompt/decode corrections.
    fb = router.apply_online_feedback(r, "d", {"prompt_ms": 1.0, "decode_ms": 5000.0,
                                               "output_tokens": 100}, [], None, 100, 100)
    assert not fb["base_updated"] and router.c_decode["d"] == 1.0


def test_decode_goes_back_to_src_when_dst_is_gone():
    router = make_router()
    r = req(1, "04")
    router.dispatch(0.0, arrived=r)
    router.healthy["d"] = False
    assert router.kv_ready(r, 6.6) == [(r, "p")]
    assert router.role("p", 1) == "split_dst"
    assert router.active["p"][1]["bind_s"] == pytest.approx(router.params["restore_s"])


def test_failed_split_reruns_on_one_node():
    router = make_router()
    r = req(1, "04")
    router.dispatch(0.0, arrived=r)
    out = router.kv_ready(r, 3.0, ok=False)
    assert [n for _, n in out] in (["p"], ["d"])
    node = out[0][1]
    assert router.role(node, 1) == "single" and 1 in router.no_split and not router.splits


def test_chat_and_stage_never_split():
    router = make_router()
    out = router.dispatch(0.0, arrived=req(1, "00"))
    assert router.role(out[0][1], 1) == "single"
    plain = make_router(split=False)
    out = plain.dispatch(0.0, arrived=req(2, "04"))
    assert plain.role(out[0][1], 2) == "single" and not plain.pins_slots
    assert plain.slot_of(out[0][1], 2) is None


def test_split_pairs_restrict_options():
    router = make_router(split_pairs=[("d", "p")])
    out = router.dispatch(0.0, arrived=req(1, "04"))
    assert router.role(out[0][1], 1) == "single"       # p>d not allowed, d>p not worth it


def test_pinned_slots_wait_for_an_overdue_request():
    router = make_router(slots=1)
    for n in ("p", "d"):
        r = req(10 if n == "p" else 11, "00")
        router.healthy = {m: m == n for m in router.names}
        router.dispatch(0.0, arrived=r)
    router.healthy = {"p": True, "d": True}
    # Both chats are overdue at t = 100; with pinned slots nothing may start beside them.
    assert router.dispatch(100.0, arrived=req(1, "02", arrival=100.0)) == []
    assert [r.id for r in router.queue] == [1]


def test_sim_restored_job_waits_then_decodes_without_prompt_work():
    node = stagesim.Node("d", 2, 1.0)
    job = stagesim.Job(1, (6.0, 0.0, 0.05, 10), 0.0, role="split_dst", wait_s=0.5)
    node.jobs.append(job)
    assert node.head() is None and node.decoders() == []
    assert node.next_event(0.0) == pytest.approx(0.5)
    node.advance(0.5)
    assert job.wait_left == 0.0 and node.head() is job       # 1e-9 s of prompt: first token now
    src = stagesim.Job(2, (6.0, 0.0, 0.3, 10), 0.0, role="split_src")
    assert src.tokens_left == 0.0 and src.prompt_left == 6.0


# --- live replay with llama-server, scp and the slot API faked ---

class FakeSession:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class FakeMeasurements:
    def __init__(self, *args):
        self.thread = threading.Thread(target=lambda: None)
        self.ids = []

    def record(self, qid, *args):
        self.ids.append(qid)

    def complete(self, *args):
        pass

    def close(self):
        self.thread.join()


class NoMonitor:
    def __init__(self, *args):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def ok_result(prompt_n):
    return {"status": "ok", "error": "", "finish_reason": "stop", "e2e_s": 0.01, "ttft_s": 0.005,
            "decode_tok_s": 20.0, "prompt_tokens": 100, "output_tokens": 20,
            "server_prompt_ms": 4.0, "server_predicted_ms": 5.0, "prompt_n": prompt_n,
            "encoding_ms": 0.0}


def replay_one(monkeypatch, tmp_path, copy_fails=False):
    calls, rows = [], {}

    def fake_complete(url, body):
        calls.append(("complete", url, body["max_tokens"], body["id_slot"], body["stream"]))
        return 0.01, {"timings": {"prompt_n": 100, "prompt_ms": 6000.0, "encoding_ms": 2000.0}}, 10

    def fake_slot_action(url, slot, action, filename=None):
        calls.append((action, url, slot, filename))
        return 0.001, {"n_written": 3_690_000}

    def fake_shell(cmd):
        calls.append(("shell", cmd))
        if copy_fails:
            raise RuntimeError("scp failed")
        return 0.002

    def fake_request_once(session, url, body, on_token=None):
        calls.append(("request", url, body.get("id_slot"), body.get("cache_prompt")))
        if on_token:
            on_token(__import__("time").perf_counter())
        return ok_result(1 if url.endswith("d") and not copy_fails else 100)

    def fake_append_rows(path, fields, new_rows):
        rows.setdefault(path.name, []).extend(new_rows)

    monkeypatch.setattr(main.requests, "Session", FakeSession)
    monkeypatch.setattr(main, "request_once", fake_request_once)
    monkeypatch.setattr(main, "Measurements", FakeMeasurements)
    monkeypatch.setattr(main, "RemoteSamples", NoMonitor)
    monkeypatch.setattr(main, "append_rows", fake_append_rows)
    monkeypatch.setattr(main, "OUT_DIR", tmp_path)
    monkeypatch.setattr(main.kv_split, "complete", fake_complete)
    monkeypatch.setattr(main.kv_split, "slot_action", fake_slot_action)
    monkeypatch.setattr(main.kv_split, "shell", fake_shell)
    monkeypatch.setattr(main.subprocess, "Popen", lambda cmd, **kw: calls.append(("cleanup", cmd)))

    nodes = {n: {"url": f"http://node-{n}", "model": "m", "slots": 2, "ssh": f"s{n}",
                 "peer": f"peer-{n}", "slot_dir": "slots"} for n in ("p", "d")}
    router = make_router()
    router.prompt_tokens_by_run = {run: 100.0 for run in RUNS}
    trace = [{"id": "1", "arrival_s": "0", "run": "04", "modality": "image", "size": "1",
              "input": "1", "deadline_s": "1000", "ttft_deadline_s": "1000", "tpot_slo_ms": "1000"}]
    bodies = {"1": {"messages": [], "max_tokens": 128, "stream": True,
                    "stream_options": {"include_usage": True}}}
    labels = {"run_id": "t", "cluster": "c", "trace": "x", "policy": "stage-split", "seed": 0,
              "output_mode": "natural"}
    args = SimpleNamespace(max_drain_s=5.0, split_transport="direct")
    main.replay_adaptive(args, nodes, trace, router, bodies, labels)
    return calls, rows, router


def test_live_split_runs_prompt_on_src_and_decode_on_dst(monkeypatch, tmp_path):
    calls, rows, router = replay_one(monkeypatch, tmp_path)
    kinds = [c[0] for c in calls]
    assert kinds[:5] == ["complete", "save", "shell", "restore", "request"]
    assert calls[0] == ("complete", "http://node-p", 1, 0, False)        # prompt only, on p, slot 0
    assert calls[1] == ("save", "http://node-p", 0, "split-t-1.bin")
    assert calls[2] == ("shell", "ssh sp scp -q slots/split-t-1.bin peer-d:slots/split-t-1.bin")
    assert calls[3] == ("restore", "http://node-d", 0, "split-t-1.bin")
    assert calls[4] == ("request", "http://node-d", 0, True)
    assert kinds[-1] == "cleanup" and "ssh sp rm -f slots/split-t-1.bin" in calls[-1][1]
    (split,) = rows["splits.csv"]
    assert (split["src"], split["planned_dst"], split["dst"], split["status"]) == ("p", "d", "d", "ok")
    assert split["restored"] and split["dst_prompt_n"] == 1 and split["kv_bytes"] == 3_690_000
    (row,) = rows["requests.csv"]
    assert row["node"] == "d" and row["status"] == "ok"
    assert not any(router.active[n] for n in router.names) and not router.splits


def test_live_failed_copy_reruns_on_one_node(monkeypatch, tmp_path):
    calls, rows, router = replay_one(monkeypatch, tmp_path, copy_fails=True)
    kinds = [c[0] for c in calls]
    assert kinds[:3] == ["complete", "save", "shell"] and "restore" not in kinds
    assert ("cleanup", "ssh sd rm -f slots/split-t-1.bin ; ssh sp rm -f slots/split-t-1.bin") in calls
    assert kinds[-1] == "request"                                      # rerun on one node
    (split,) = rows["splits.csv"]
    assert split["status"] == "error" and "scp failed" in split["error"]
    (row,) = rows["requests.csv"]
    assert row["status"] == "ok" and 1 in router.no_split
