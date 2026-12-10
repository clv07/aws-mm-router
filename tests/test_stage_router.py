"""Stage-aware router (router/stage.py) and the stage-level simulator (stagesim.py)."""
import pytest

from benchmark import RUNS
from router.models import Request
from router.stage import StageRouter, slowdown_k
import stagesim

# Alone prompt time (encode + prefill) and decode for every workload, on two nodes.
PROMPT = {"00": 0.2, "01": 3.0, "02": 7.0, "03": 22.0, "04": 6.0, "05": 10.0, "06": 20.0,
          "07": 8.0, "08": 16.0}


def table(tpot):
    return {run: {"prompt_s": PROMPT[run], "tpot_s": tpot, "out": 100.0, "prompt_tokens": 100.0}
            for run in RUNS}


def make_router(slots=None, s2=None, **params):
    slots = slots or {"a": 2, "b": 2}
    nodes = {n: {"slots": k} for n, k in slots.items()}
    tables = {n: table(0.1) for n in nodes}
    s2 = s2 or {n: 1.0 for n in nodes}
    return StageRouter(nodes, tables, s2, seed=0, params=params)


def req(rid, run, arrival=0.0, deadline=1e9):
    return Request(rid, run, RUNS[run][0], 100.0, arrival, deadline)


def start(router, r, node, now):
    """Dispatch r alone onto node via the router (other nodes made infeasible)."""
    for n in router.names:
        router.healthy[n] = n == node
    out = router.dispatch(now, arrived=r)
    for n in router.names:
        router.healthy[n] = True
    assert out == [(r, node)]
    router.mark_http_start(r, node, now)


def test_slowdown_k():
    assert slowdown_k(1.9, 1) == 1.0
    assert slowdown_k(1.9, 2) == pytest.approx(1.9)
    assert slowdown_k(1.9, 3) == pytest.approx(2.8)


def test_new_request_waits_for_neighbours_prompt_work():
    router = make_router()
    start(router, req(1, "03"), "a", 0.0)            # 22 s prompt, then 10 s decode
    c = router.evaluate(req(2, "00", arrival=5.0), "a", 5.0, 5.0)
    assert c["prompt_start"] == pytest.approx(22.0)   # behind the text prompt (FIFO)
    assert c["ttft_s"] == pytest.approx(22.2 - 5.0)
    # Text's decode is frozen only for chat's own 0.2 s prompt, after text's prompt ends.
    assert c["delays"][1] == pytest.approx(0.2)


def test_big_prompt_freezes_decoding_neighbour():
    router = make_router()
    start(router, req(1, "00"), "a", 0.0)
    router.mark_first_token(req(1, "00"), "a", 0.2)    # chat decoding until 10.2
    c = router.evaluate(req(2, "02", arrival=1.0), "a", 1.0, 1.0)
    assert c["prompt_start"] == pytest.approx(1.0)
    assert c["delays"][1] == pytest.approx(7.0)        # frozen for the whole 7 s text prompt
    assert c["added_delay_s"] == pytest.approx(7.0)


def test_decode_slowdown_when_sharing_decode():
    router = make_router(s2={"a": 2.0, "b": 2.0})
    start(router, req(1, "00"), "a", 0.0)
    router.mark_first_token(req(1, "00"), "a", 0.2)    # alone it would finish at 10.2
    c = router.evaluate(req(2, "00", arrival=0.2), "a", 0.2, 0.2)
    # Chat 2's 0.2 s prompt freezes chat 1, then both decode at half speed.
    assert c["delays"][1] > 0.2
    assert c["completion_s"] > 0.4 + 10.0


def test_view_corrects_overrun_prompt_and_first_token():
    router = make_router()
    start(router, req(1, "02"), "a", 0.0)              # predicted prompt end 7, finish 17
    (_, pe, fin), = router.view("a", 9.0)
    assert pe > 9.0 and fin == pytest.approx(pe + 10.0)  # no first token yet: still in prompt
    router.mark_first_token(req(1, "02"), "a", 8.0)
    (_, pe, fin), = router.view("a", 9.0)
    assert pe == pytest.approx(8.0) and fin == pytest.approx(18.0)


def test_dispatch_pushes_neighbour_timeline():
    router = make_router(slots={"a": 2})
    start(router, req(1, "00"), "a", 0.0)
    router.mark_first_token(req(1, "00"), "a", 0.2)
    before = router.active["a"][1]["finish"]
    router.dispatch(1.0, arrived=req(2, "02", arrival=1.0))
    assert router.active["a"][1]["finish"] == pytest.approx(before + 7.0)
    assert router.active["a"][1]["shared"] and router.active["a"][2]["shared"]


def test_holds_for_a_better_node_and_dispatches_without_hold():
    # Node b is one slot and busy with a chat about to finish; node a is free but its free slot sits
    # beside a decoding chat with a tight deadline that a big prompt would push past.
    def setup(hold):
        router = make_router(slots={"a": 2, "b": 1}, hold=hold)
        start(router, req(1, "00", deadline=11.0), "a", 0.0)
        router.mark_first_token(req(1, "00"), "a", 0.2)
        start(router, req(2, "00"), "b", 0.0)
        router.mark_first_token(req(2, "00"), "b", 0.2)
        return router, router.dispatch(9.0, arrived=req(3, "03", arrival=9.0))

    router, out = setup(hold=False)
    assert [n for _, n in out] == ["a"]
    router, out = setup(hold=True)
    assert out == [] and [r.id for r in router.queue] == [3]
    # The held request starts when b's chat completes (a's chat is done by then too: either node).
    out = router.dispatch(10.2, finished=(req(2, "00"), "b", 10.2, True))
    assert [r.id for r, _ in out] == [3] and not router.queue


def test_least_slack_first():
    router = make_router(slots={"a": 1})
    start(router, req(1, "00"), "a", 0.0)
    router.dispatch(1.0, arrived=req(2, "00", arrival=1.0, deadline=500.0))
    router.dispatch(2.0, arrived=req(3, "00", arrival=2.0, deadline=30.0))
    out = router.dispatch(10.2, finished=(req(1, "00"), "a", 10.2, True))
    assert [r.id for r, _ in out] == [3]


def test_learns_prompt_and_decode_from_requests_alone():
    router = make_router()
    r = req(1, "02")
    start(router, r, "a", 0.0)
    router.dispatch(20.0, finished=(r, "a", 20.0, True))
    obs = {"prompt_ms": 14000.0, "decode_ms": 20000.0, "output_tokens": 100}
    fb = router.apply_online_feedback(r, "a", obs, [], None, 100, 100)
    assert fb["base_updated"]
    assert router.c_prompt["a"] == pytest.approx(0.9 + 0.1 * 2.0)
    assert router.c_decode["a"] == pytest.approx(0.9 + 0.1 * 2.0)


def test_sim_node_freezes_decode_during_prompt():
    t = table(0.1)
    # Chat (0.2 s + 10 s) beside back-to-back 22 s text prompts is frozen for each one.
    sd = stagesim.pair_slowdown(t, 1.0, "00", "03", horizon=2000)
    assert 2.5 < sd < 3.5
    # Text beside chat barely slows (chat's prompt is 0.2 s).
    assert stagesim.pair_slowdown(t, 1.0, "03", "00", horizon=2000) < 1.05


def test_overdue_request_still_holds_its_slot():
    router = make_router(slots={"a": 1})
    start(router, req(1, "02"), "a", 0.0)
    router.mark_first_token(req(1, "02"), "a", 7.0)     # predicted to finish at 17 s
    now = 60.0
    assert all(t > now + 1e-3 for t in router.start_times("a", now, router.view("a", now)))


def tpot_case(target, protect=True):
    """A decoding chat (0.1 s/token, 100 tokens) beside a new 7 s text prompt, with its TPOT target."""
    router = make_router()
    router.protect_tpot = protect
    start(router, req(1, "00"), "a", 0.0)
    router.mark_first_token(req(1, "00"), "a", 0.2)
    if target is not None:
        router.request_slos[1] = {"tpot_s": target}
    return router.evaluate(req(2, "02", arrival=1.0), "a", 1.0, 1.0)


def test_tpot_overshoot_adds_time_not_a_violation():
    c, free = tpot_case(0.150), tpot_case(None)
    assert c["delays"][1] == pytest.approx(7.0)
    assert c["tpot_violated"] == 1 and c["key"][0] == free["key"][0]
    # decode 10 s + 7 s delay over a budget of 0.150 x 99 tokens
    assert c["tpot_over_s"] == pytest.approx(10.0 + 7.0 - 0.150 * 99)
    assert c["key"][1] == pytest.approx(free["key"][1] + c["tpot_over_s"])


def test_tpot_already_violating_or_no_target_adds_nothing():
    for target in (0.09, None):
        c = tpot_case(target)
        assert c["tpot_violated"] == 0 and c["tpot_over_s"] == 0.0


def test_tpot_not_protected_while_others_wait():
    router = make_router()
    router.protect_tpot = True
    start(router, req(1, "00"), "a", 0.0)
    router.mark_first_token(req(1, "00"), "a", 0.2)
    router.request_slos[1] = {"tpot_s": 0.150}
    r = req(2, "02", arrival=1.0)
    router.queue.extend([r, req(3, "00", arrival=1.0)])
    c = router.evaluate(r, "a", 1.0, 1.0)
    assert c["tpot_over_s"] > 0                              # computed for the log, not in the score
    assert c["key"][1] == pytest.approx(c["completion_s"] + c["added_delay_s"])


def test_tpot_flag_off_keeps_key():
    c = tpot_case(0.150, protect=False)
    assert c["tpot_violated"] == 1
    assert c["key"] == tpot_case(None, protect=False)["key"]


def test_no_hold_past_own_ttft_target():
    router = make_router()
    r = req(5, "00", arrival=0.0)
    router.request_slos[5] = {"ttft_s": 1.0}
    now = {"start": 0.0, "ttft_s": 0.5, "completion_s": 20.0, "key": (1, 20.0, 20.0)}
    later = {"start": 10.0, "ttft_s": 10.5, "completion_s": 15.0, "key": (0, 15.0, 15.0)}
    router.options = lambda request, t: [later, now]
    router.queue.append(r)
    assert router.pick_adaptive(0.0) == (r, now)          # holding would miss its TTFT, starting now does not


def test_stream_telemetry_preserves_missing_timings():
    from benchmark import request_once

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def iter_lines(self):
            yield b'data: {"choices":[{"delta":{"content":"hi"}}]}'
            yield b'data: {"usage":{"prompt_tokens":23,"completion_tokens":1}}'
            yield b'data: [DONE]'

    class Session:
        def post(self, *args, **kwargs):
            return Stream()

    row = request_once(Session(), "http://test", {})
    assert row["usage_prompt_tokens"] == 23
    assert row["processed_prompt_tokens"] is None
    assert row["max_content_gap_ms"] is None
    assert row["content_event_count"] == 1
    assert row["server_prompt_ms"] is None
    assert row["encoding_ms"] is None


def test_no_interference_predicts_each_request_alone():
    router = make_router(s2={"a": 2.0, "b": 2.0}, interference=False)
    start(router, req(1, "03"), "a", 0.0)              # 22 s prompt, then 10 s decode
    c = router.evaluate(req(2, "00", arrival=5.0), "a", 5.0, 5.0)
    assert c["prompt_start"] == pytest.approx(5.0)     # no wait behind the text prompt
    assert c["completion_s"] == pytest.approx(5.2 + 10.0)  # s(k) = 1
    assert c["added_delay_s"] == 0.0 and c["delays"][1] == 0.0
