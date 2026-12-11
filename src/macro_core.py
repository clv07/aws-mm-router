"""The macrobenchmark's only connection to the Phase 1/2 code (benchmark, router, main, tracegen).

No core file is edited. Macro scripts call the unchanged Phase 1/2 functions inside `with active():`,
which, for that block only (undone on exit, so Phase 1/2 code in the same process is unaffected):
  - registers runs 20-24 in benchmark.RUNS and their size units;
  - points the router's profile readers at a "profile view": each node of a node file becomes one
    merged Phase 1-style folder ([<node>-macro, <node>-p2], earlier folders win per run), so the
    unchanged load_nodes / node_model / best_costs / best_ttft_tpot / analyze read macro node files;
  - lets main.replay / main.sim_policy use ect-token (MacroRouter) and per-request time limits
    (wrapped session: the original request_once still does all the timing);
  - lets benchmark.run_pass save answer text (--save-answers).

After a merge that moves or renames one of the names in HOOKS, fix it here; check_hooks() (run on
import and by tests/test_core_hooks.py) names whatever is missing.
"""
from __future__ import annotations

import atexit
from collections import deque
from contextlib import contextmanager
import csv
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time

import requests

import benchmark
from loaders import multiturn
import router as _router_module
import main as runner
import tracegen

# The router moved into a package on teammates' branches (src/router/router.py); accept both layouts.
R = _router_module if hasattr(_router_module, 'Router') else importlib.import_module('router.router')
STAGE = importlib.import_module('router.stage') if hasattr(_router_module, '__path__') else None

# Policies macro_run can run through the team runner (main.py run); least/ect also have macro's own replay.
TEAM_POLICIES = ('least', 'ect', 'stage', 'stage-split', 'stage-tpot', 'stage-prefix', 'stage-both', 'adaptive')
TEAM_ONLY_POLICIES = tuple(p for p in TEAM_POLICIES if p not in R.POLICIES)   # always the team runner
# Policies that may hold a request in the router queue (not commit-on-arrival).
HOLDING_POLICIES = tuple(dict.fromkeys(tuple(R.QUEUE_POLICIES) + TEAM_ONLY_POLICIES))
RUN_META = {}

# ---------------------------------------------------------------- run ids (D4)
MACRO_RUNS = {"20": ("vqa", "q"),            # VQAv2 question on one COCO val2017 image
              "21": ("coqa", "turn"),         # CoQA turn with earlier turns as history
              "22": ("sharegpt", "s"), "23": ("sharegpt", "m"), "24": ("sharegpt", "l")}   # by prompt length
# CoQA conversations (macro_dialogues.py): the team's conversation registry, inside active() only.
# Run 25 stays out of benchmark.RUNS; its costs come from the pilot (profile_reuse.prepare_replay).
DIALOGUE_DATASET = ("coqa", ("25", "text"))
PHASE1_RUNS = tuple(r for r in benchmark.RUNS if r not in MACRO_RUNS)
RUNS = {**benchmark.RUNS, **MACRO_RUNS}        # the full registry, for macro code (benchmark.RUNS is untouched)
SIZE_UNITS = {"vqa": "question", "coqa": "turn", "sharegpt": "class"}
FAMILY = {"chat": "text", "text": "text", "sharegpt": "text", "coqa": "text",
          "image": "image", "vqa": "image", "audio": "audio"}   # headline grouping in the analysis
MODALITIES = tuple(dict.fromkeys(m for m, _ in RUNS.values()))
ANSWERS_JSONL = "answers_v2.jsonl"             # --save-answers side file, next to the profile CSVs
RUN_META_FIELDS = ["nodes_file", "catalog_sha256", "trace_sha256", "output_cap", "trace_requests"]
MIN_DECODE_TOKENS = 16                         # the token model's time per output token ignores shorter answers
ECT_TOKEN_FLOOR = 0.1                          # ect-token never predicts less than this x the class median cost
PROFILE_FILES = (("summary.csv", "summary_v2.csv"), ("requests.csv", "requests_v2.csv"))

# Every core name the macrobenchmark reads or swaps (module, attribute).
HOOKS = [(benchmark, n) for n in ("RUNS", "SIZE_UNITS", "RESULTS_DIR", "OUTPUT_TOKENS", "WARMUPS", "payload",
                                  "request_once", "run_pass", "server_info", "save_system_info",
                                  "append_rows", "instance_type", "median")] + \
        [(R, n) for n in ("RESULTS_DIR", "POLICIES", "QUEUE_POLICIES", "Router", "Request", "load_nodes",
                          "load_costs", "slot_gain",
                          "node_model", "profile_costs", "profile_rows", "phase1_requests", "per_run", "read_csv")] + \
        [(runner, n) for n in ("OUT_DIR", "REQUEST_FIELDS", "SUMMARY_FIELDS", "STAGE_REQUEST_FIELDS",
                               "DIALOGUE_REQUEST_FIELDS", "DIALOGUE_SUMMARY_FIELDS", "MODALITIES", "POLICIES",
                               "Router", "request_once", "append_rows", "replay", "sim_policy", "evaluate_run",
                               "evaluate_sim", "warm_up", "load_datasets", "calibrate_node", "print_model",
                               "attach_live_slos", "read_trace", "new_run_id", "utc_now")] + \
        ([(STAGE, n) for n in ("RESULTS_DIR", "load_stage_table", "solo_rows", "load_decode_slowdown")]
         if STAGE is not None else []) + \
        [(multiturn, n) for n in ("DATASETS", "DIALOGUE_RUNS")] + \
        [(tracegen, n) for n in ("SHAPES", "SEED_STREAMS", "FIELDS", "DIALOGUE_FIELDS", "arrivals_from_shape",
                                 "arrivals_from_replay", "overlay_dialogues", "measured_dialogue_slos", "best_costs",
                                 "best_ttft_tpot", "parse_mix", "stats", "print_stats")]


def check_hooks():
    missing = [f'{m.__name__}.{n}' for m, n in HOOKS if not hasattr(m, n)]
    if missing:
        raise ImportError('macro_core: the core code no longer has ' + ', '.join(missing)
                          + ' (moved or renamed by a merge?): update src/macro_core.py')


check_hooks()

# ---------------------------------------------------------------- the active() context

_state = {'depth': 0, 'saved': []}
_lock = threading.RLock()


def _swap(module, name, value):
    _state['saved'].append((module, name, getattr(module, name)))
    setattr(module, name, value)


@contextmanager
def active(out_dir=None):
    """Macro mode for the enclosed block (re-entrant): runs 20-24 registered, profile view, ect-token,
    request limits; main writes to out_dir if given. Everything is restored on exit."""
    with _lock:
        outer = _state['depth'] == 0
        mark = len(_state['saved'])          # this block's swaps come after it (undone even if setup fails)
        saved_runs, saved_units = dict(benchmark.RUNS), dict(benchmark.SIZE_UNITS)
        saved_dialogues = dict(multiturn.DATASETS), dict(multiturn.DIALOGUE_RUNS)
        _state['depth'] += 1
    try:
        with _lock:
            if outer:
                if os.environ.get('PHASE1_RESULTS_DIR'):   # tests and dry runs: never the real profiles
                    _swap(benchmark, 'RESULTS_DIR', Path(os.environ['PHASE1_RESULTS_DIR']))
                benchmark.RUNS.update(MACRO_RUNS)
                benchmark.SIZE_UNITS.update(SIZE_UNITS)
                # One shared dict object in main, tracegen and profile_reuse (imported by name): mutate it.
                name, (run, modality) = DIALOGUE_DATASET
                multiturn.DATASETS[name] = (run, modality)
                multiturn.DIALOGUE_RUNS[run] = modality
                _swap(R, 'RESULTS_DIR', view_root())
                if STAGE is not None:
                    _swap(STAGE, 'RESULTS_DIR', view_root())
                _swap(runner, 'MODALITIES', MODALITIES)
                _swap(runner, 'POLICIES', tuple(R.POLICIES) + ('ect-token',))
                _swap(runner, 'Router', MacroRouter)
                _swap(runner, 'request_once', limited_request_once)
                _swap(runner, 'load_datasets', macro_load_datasets)
                _swap(runner, 'calibrate_node', macro_calibrate_node)
                _swap(runner, 'print_model', macro_print_model)
                _swap(runner, 'attach_live_slos', macro_attach_live_slos)
                _swap(runner, 'REQUEST_FIELDS', list(runner.REQUEST_FIELDS) + RUN_META_FIELDS)
                _swap(runner, 'SUMMARY_FIELDS', list(runner.SUMMARY_FIELDS) + ['scheduled'] + RUN_META_FIELDS)
                _swap(runner, 'STAGE_REQUEST_FIELDS', list(runner.STAGE_REQUEST_FIELDS) + RUN_META_FIELDS)
                _swap(runner, 'DIALOGUE_REQUEST_FIELDS', list(runner.DIALOGUE_REQUEST_FIELDS) + RUN_META_FIELDS)
                _swap(runner, 'DIALOGUE_SUMMARY_FIELDS',
                      list(runner.DIALOGUE_SUMMARY_FIELDS) + ['scheduled'] + RUN_META_FIELDS)
                _swap(runner, 'append_rows', macro_append_rows)
                _swap(benchmark, 'payload', recorded_payload)
                _swap(benchmark, 'request_once', answer_request_once)
            if out_dir is not None:
                _swap(runner, 'OUT_DIR', Path(out_dir))
        yield
    finally:
        with _lock:
            _state['depth'] -= 1
            while len(_state['saved']) > mark:
                module, name, value = _state['saved'].pop()
                setattr(module, name, value)
            if outer:
                benchmark.RUNS.clear()
                benchmark.RUNS.update(saved_runs)
                benchmark.SIZE_UNITS.clear()
                benchmark.SIZE_UNITS.update(saved_units)
                for registry, saved in zip((multiturn.DATASETS, multiturn.DIALOGUE_RUNS), saved_dialogues):
                    registry.clear()
                    registry.update(saved)
                MacroRouter.model, MacroRouter.prompts, MacroRouter.chosen = None, deque(), {}
                RUN_META.clear()


@contextmanager
def runs_scope(runs):
    """benchmark.RUNS narrowed to `runs` for the block: the core cost functions loop over RUNS, and a
    trace needs profiles only for its own runs (no estimates for the others)."""
    saved = dict(benchmark.RUNS)
    benchmark.RUNS.clear()
    benchmark.RUNS.update({r: RUNS[r] for r in sorted(set(runs), key=list(RUNS).index)})
    try:
        yield
    finally:
        benchmark.RUNS.clear()
        benchmark.RUNS.update(saved)


# ---------------------------------------------------------------- profile view (node files with `profiles`)

_view = {'root': None}


def view_root():
    if _view['root'] is None:
        _view['root'] = Path(tempfile.mkdtemp(prefix='macro-profiles-'))
        atexit.register(shutil.rmtree, _view['root'], True)
    return _view['root']


def profiles_of(cfg):
    """A node's Phase 1 folders in priority order: `profiles` if given, else [`profile`]."""
    return list(cfg['profiles']) if cfg.get('profiles') else [cfg['profile']]


def profile_input_hashes(nodes_path):
    """Pin the files used to construct each node's profile view, including optional absent inputs."""
    nodes = json.loads(Path(nodes_path).read_text())
    root = Path(os.environ.get('PHASE1_RESULTS_DIR') or benchmark.RESULTS_DIR)
    paths = {root / folder / filename for cfg in nodes.values() for folder in profiles_of(cfg)
             for group in PROFILE_FILES for filename in group}
    for name, cfg in nodes.items():
        if not cfg.get('decode_slowdown'):
            profile = cfg.get('interference_profile', f'view-{Path(nodes_path).stem}-{name}')
            paths.add(STAGE.INTERFERENCE_DIR / profile / 'matrix.csv')
    return {str(p): file_sha256(p) if p.is_file() else None for p in sorted(paths)}


def merge_folders(folders, dest):
    """One folder with the given folders' profile CSVs; a run measured in an earlier folder hides
    that run's rows in later folders (per file group), so every run comes from exactly one folder."""
    dest.mkdir(parents=True, exist_ok=True)
    for group in PROFILE_FILES:
        claimed = set()
        merged = {name: [] for name in group}
        for folder in folders:
            src = Path(benchmark.RESULTS_DIR) / folder
            if not src.is_dir():
                raise SystemExit(f'no profile folder {src}')
            rows = {name: R.read_csv(src / name) if (src / name).exists() else [] for name in group}
            runs = {r.get('run') for rs in rows.values() for r in rs}
            for name in group:
                merged[name] += [r for r in rows[name] if r.get('run') not in claimed]
            claimed |= runs
        for name, rows in merged.items():
            path = dest / name
            if path.exists():
                path.unlink()
            if rows:
                fields = list(dict.fromkeys(k for r in rows for k in r))
                with path.open('w', newline='', encoding='utf-8') as f:
                    w = csv.DictWriter(f, fields, restval='')
                    w.writeheader()
                    w.writerows(rows)


def view_file(nodes_path):
    """A node file whose nodes each use one merged view folder (`profile`), for the core functions.
    Must be called inside active(). The view is rebuilt on every call (profiles may have grown)."""
    nodes = json.loads(Path(nodes_path).read_text())
    out = {}
    for name, cfg in nodes.items():
        if 'url' not in cfg or not (cfg.get('profiles') or cfg.get('profile')):
            raise SystemExit(f'{nodes_path}: node {name!r} needs "url" and "profiles" (or "profile")')
        folder = f'view-{Path(nodes_path).stem}-{name}'
        merge_folders(profiles_of(cfg), view_root() / folder)
        out[name] = {**cfg, 'profile': folder, 'profiles': profiles_of(cfg)}
    path = view_root() / f'nodes-{Path(nodes_path).stem}.json'
    path.write_text(json.dumps(out, indent=1))
    return path


def load_nodes(nodes_path):
    """The nodes of a (macro) node file, with view folders, as the core functions expect them."""
    return R.load_nodes(view_file(nodes_path))


def missing_profiles(nodes, runs):
    """(node, run) pairs without a concurrency-1 profile (macro runs are never estimated). The CoQA
    conversation run has no profile by design (its costs come from the pilot) and is skipped."""
    runs = [r for r in runs if r not in multiturn.DIALOGUE_RUNS and r != DIALOGUE_DATASET[1][0]]
    have = {n: R.profile_costs(cfg['profile']) for n, cfg in nodes.items()}
    return [(n, r) for n in nodes for r in dict.fromkeys(runs) if r not in have[n]]


def require_profiles(nodes, runs, nodes_path=''):
    missing = missing_profiles(nodes, runs)
    if missing:
        raise SystemExit(f'{nodes_path}: no concurrency-1 profile for (node, run): '
                         + ', '.join(f'({n}, {r})' for n, r in missing)
                         + ' - profile them first (macro_profile.py) into the folders of the node file')


def node_model(nodes, runs):
    """Costs, estimated cells and slot gains for exactly `runs` (all must be profiled)."""
    require_profiles(nodes, runs)
    with runs_scope(runs):
        costs, estimated = R.load_costs(nodes)
    # slot_gain's median runs over every registered run (as router.node_model does), not only the trace's.
    gains = {n: float(cfg.get('slot_gain') or R.slot_gain(cfg['profile'])) for n, cfg in nodes.items()}
    return costs, estimated, gains


def fit_service_model(nodes):
    """router.fit_service_model's token model, but with the time per output token d fitted only on
    answers of at least MIN_DECODE_TOKENS tokens (VQA/CoQA answers are 1-5 tokens: too short to time)."""
    model = {}
    for name, cfg in nodes.items():
        rows = R.phase1_requests(cfg['profile'])
        if not rows:
            raise SystemExit(f'node {name!r}: no concurrency-1 requests in {profiles_of(cfg)}')
        d = benchmark.median([float(r['tpot_ms']) / 1000 for r in rows
                              if r['tpot_ms'] and float(r['output_tokens']) >= MIN_DECODE_TOKENS])
        a, b = {}, {}
        for m in {r['modality'] for r in rows}:
            xs = [float(r['prompt_tokens']) for r in rows if r['modality'] == m]
            ys = [float(r['e2e_s']) - d * float(r['output_tokens']) for r in rows if r['modality'] == m]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            var = sum((x - mx) ** 2 for x in xs)
            b[m] = max(0.0, sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var) if var else 0.0
            a[m] = my - b[m] * mx
        natural = [r for r in rows if r['output_mode'] == 'natural']
        failed = {r['run'] for r in R.profile_rows(cfg['profile'], 'summary.csv', 'summary_v2.csv')
                  if r.get('concurrency') == '1' and r['failed'] not in ('', '0')}
        model[name] = {
            'a': a, 'b': b, 'd': d, 'infeasible': failed,
            'prompt': {run: benchmark.median(v) for run, v in R.per_run(rows, 'prompt_tokens').items()},
            'out': {run: benchmark.median(v) for run, v in R.per_run(natural, 'output_tokens').items()},
            'samples': R.per_run(natural, 'e2e_s')}
    return model


# ---------------------------------------------------------------- ect-token

def token_cost(model, costs, n, run, prompt_tokens):
    """ect-token's alone cost: the class median cost adjusted only for the request's prompt length,
    costs[n][run] + b[n, m] * (prompt_tokens - median prompt of run), floored at ECT_TOKEN_FLOOR x cost."""
    base, fit = costs[n][run], model[n]
    modality = RUNS[run][0]
    if prompt_tokens is None or run not in fit['prompt'] or modality not in fit['b']:
        return base
    return max(ECT_TOKEN_FLOOR * base, base + fit['b'][modality] * (prompt_tokens - fit['prompt'][run]))


class MacroRouter(R.Router):
    """router.Router plus ect-token. Core code calls assign(run, now) once per request in arrival
    order (main.replay and main.sim_policy), so the prompt lengths come from `prompts`, a queue of
    (run, prompt_tokens) in that order, filled by the caller; a run mismatch is an error."""
    model = None          # fit_service_model(nodes), when the core code does not pass one (replay)
    prompts = deque()     # (run, prompt_tokens, request id) in arrival order
    chosen = {}           # request id -> ect-token's cost on the chosen node (logged as predicted_s)

    def __init__(self, policy, nodes, costs, gains, seed, model=None, *args, **kwargs):
        self.token = policy == 'ect-token'
        super().__init__('ect' if self.token else policy, nodes, costs, gains, seed, model, *args, **kwargs)
        self.fit = model or MacroRouter.model
        if self.token and self.fit is None:
            raise ValueError('ect-token needs the token model (MacroRouter.model = fit_service_model(nodes))')

    def assign(self, run, now):
        if not self.token:
            return super().assign(run, now)
        expected, prompt, rid = MacroRouter.prompts.popleft()
        if expected != run:
            raise RuntimeError(f'ect-token: prompt queue out of order (expected run {expected}, got {run})')
        with self.lock:
            cost = {n: token_cost(self.fit, self.costs, n, run, prompt) for n in self.names}
            finish = {n: now + (self._backlog(n, now) + cost[n]) / self.gains[n] for n in self.names}
            n = min(self.names, key=lambda n: (finish[n], self.rng.random()))
            self.backlog[n] += cost[n]
            self.inflight[n] += 1
            MacroRouter.chosen[rid] = cost[n]
            return n, self.inflight[n], finish[n] - now


def queue_prompts(rows):
    """Fill MacroRouter.prompts with (run, prompt_tokens, id) of rows in arrival order."""
    MacroRouter.prompts = deque((r['run'], float(r['prompt']) if r.get('prompt') is not None else None,
                                 str(r.get('id'))) for r in rows)
    MacroRouter.chosen = {}


def macro_append_rows(path, fields, rows):
    """main.append_rows inside active(): inject RUN_META, log ect-token's predicted_s, and add
    scheduled (= requests) on summary rows."""
    for r in rows:
        for k, v in RUN_META.items():
            r[k] = r.get(k) or v
        if Path(path).name == 'requests.csv' and r.get('policy') == 'ect-token' and str(r.get('id')) in MacroRouter.chosen:
            r['predicted_s'] = MacroRouter.chosen[str(r['id'])]
        if Path(path).name in ('summary.csv', 'summary_dialogue.csv') and 'requests' in r:
            r['scheduled'] = r['requests']
    if 'trace_sidecar_sha256' in RUN_META and 'trace_sha256' in fields:
        fields = [*fields, 'trace_sidecar_sha256']
    return benchmark.append_rows(path, fields, rows)


# ---------------------------------------------------------------- requests: limits and answer text

class TapSession(requests.Session):
    """A Session for the original request_once: post() can override the read timeout (bounds the
    wait for headers: llama-server sends them only when a slot takes the request), hands the open
    response to `on_response` (closing it cancels the request), and keeps the streamed answer text
    and whether the stream reached its end (`done`, the [DONE] event)."""
    def __init__(self, read_timeout=None, on_response=None):
        super().__init__()
        self.read_timeout, self.on_response, self.text, self.done = read_timeout, on_response, [], False

    def post(self, url, *args, **kwargs):
        if self.read_timeout is not None:
            kwargs['timeout'] = (kwargs.get('timeout') or (15, None))[0], self.read_timeout
        response = super().post(url, *args, **kwargs)
        if self.on_response is not None:
            self.on_response(response)
        lines, text = response.iter_lines, self.text

        def tee(*a, **kw):
            for raw in lines(*a, **kw):
                if raw.startswith(b'data:') and raw[5:].strip() == b'[DONE]':
                    self.done = True
                elif raw.startswith(b'data:') and raw[5:].strip() != b'':
                    try:
                        for choice in json.loads(raw[5:]).get('choices', []):
                            content = (choice.get('delta') or {}).get('content')
                            if isinstance(content, str):
                                text.append(content)
                    except ValueError:
                        pass
                yield raw
        response.iter_lines = tee
        return response


def request_with_text(url, body, read_timeout=None, on_response=None):
    """The original request_once, plus the answer text as record['answer']."""
    with TapSession(read_timeout, on_response) as s:
        record = _orig_request_once(s, url, body)
        if record['status'] == 'ok':
            record['answer'] = ''.join(s.text)
    return record


_orig_request_once = benchmark.request_once
UNFINISHED = 'unfinished at drain limit'


class Limits:
    """Per-request limits of a live run: --timeout (total seconds per request) and --max-drain
    (seconds after the last arrival). Set by macro_run before main.replay, cleared after."""
    timeout = None
    max_drain = None
    last_arrival = 0.0
    arrivals = {}         # id(body) -> arrival_s, to place each request on the replay clock
    start = None          # perf_counter of the replay start, estimated from the first request

    @classmethod
    def reset(cls, timeout=None, max_drain=None, bodies=None, trace=None):
        cls.timeout, cls.max_drain, cls.start = timeout, max_drain, None
        cls.arrivals = {id(bodies[q['id']]): float(q['arrival_s']) for q in trace} if bodies else {}
        cls.last_arrival = max((float(q['arrival_s']) for q in trace), default=0.0) if trace else 0.0


def budget(now, arrival):
    """(reason, seconds) of the tighter of --timeout and the drain limit for a request sent now, or (None, None)."""
    # The replay clock: each request is sent at or just after its arrival, so now - arrival is an
    # upper bound on the start; the smallest so far is the best estimate (off by milliseconds).
    Limits.start = now - arrival if Limits.start is None else min(Limits.start, now - arrival)
    budgets = {'timeout': Limits.timeout}
    if Limits.max_drain is not None:
        budgets[UNFINISHED] = Limits.start + Limits.last_arrival + Limits.max_drain - now
    budgets = {k: v for k, v in budgets.items() if v is not None}
    if not budgets:
        return None, None
    reason = min(budgets, key=budgets.get)
    return reason, max(1.0, budgets[reason])


def limited_request_once(session, url, body, on_token=None):
    """main.request_once inside active(): the original request, closed after --timeout or at the
    drain limit (its error then starts with the reason). Without limits it is the original call."""
    arrival = Limits.arrivals.get(id(body))
    if arrival is None or (Limits.timeout is None and Limits.max_drain is None):
        return _orig_request_once(session, url, body, on_token)
    reason, seconds = budget(time.perf_counter(), arrival)
    state = {'response': None, 'cancelled': False}
    lock = threading.Lock()

    def attach(response):
        with lock:
            state['response'] = response
            if state['cancelled']:
                response.close()

    def cancel():
        with lock:
            state['cancelled'] = True
            if state['response'] is not None:
                state['response'].close()
    timer = threading.Timer(seconds, cancel)
    timer.daemon = True
    timer.start()
    with TapSession(seconds, attach) as s:
        record = _orig_request_once(s, url, body, on_token)
    timer.cancel()
    if state['cancelled'] and record['status'] == 'ok' and not s.done:
        # A stream closed between two reads can end without an error: a cut-off answer, never ok.
        record = {**record, 'status': 'error', 'error': 'stream closed before its end',
                  **{k: None for k in ('finish_reason', 'ttft_s', 'decode_tok_s', 'output_tokens', 'prompt_tokens',
                                       'server_prompt_ms', 'server_predicted_ms', 'encoding_ms', 'encoding_calls',
                                       'encoding_chunks', 'response_bytes')}}
    if record['status'] != 'ok' and (state['cancelled'] or 'timed out' in (record['error'] or '')):
        record['error'] = f'{reason}: {record["error"]}'[:180]
    return record


# ---------------------------------------------------------------- profiling answers (--save-answers)

class Answers:
    """What macro_profile needs to save each answer: the payloads' inputs and the current pass."""
    folder = None         # results folder of the profile (None: do not save)
    config = {}           # run_id, node, output_mode, concurrency of the current run_pass
    bodies = {}           # id(body) -> (dataset, modality, size, index)
    lock = threading.Lock()


def recorded_payload(ds, modality, setting, index, output_mode='natural'):
    """benchmark.payload, remembering which input each body is (for the answer file)."""
    body = _orig_payload(ds, modality, setting, index, output_mode)
    Answers.bodies[id(body)] = (ds, modality, setting, index)
    return body


_orig_payload = benchmark.payload


def answer_request_once(session, url, body, on_token=None):
    """benchmark.request_once inside active(): the original request; with Answers.folder set, the
    answer of every measured request (not the warm-ups) goes to <folder>/answers_v2.jsonl."""
    if Answers.folder is None:
        return _orig_request_once(session, url, body, on_token)
    record = request_with_text(url, body)
    ds, modality, size, index = Answers.bodies.get(id(body), (None, None, None, None))
    if ds is not None and index >= benchmark.WARMUPS:
        run = next(r for r, (m, s) in RUNS.items() if m == modality and s == size)
        item = {**Answers.config, 'run': run, 'modality': modality, 'size': size, 'input': index,
                **{k: record.get(k) for k in ('status', 'error', 'finish_reason', 'prompt_tokens',
                                              'output_tokens', 'answer')},
                'cid': ds.cid(size, index) if hasattr(ds, 'cid') else None}
        with Answers.lock, (Path(Answers.folder) / ANSWERS_JSONL).open('a', encoding='utf-8') as f:
            f.write(json.dumps(item) + '\n')
    record.pop('answer', None)
    return record


# ---------------------------------------------------------------- datasets

_orig_load_datasets = runner.load_datasets
_orig_attach_live_slos = runner.attach_live_slos


def macro_attach_live_slos(row, q):
    """main.attach_live_slos inside active(): tolerate blank tpot_slo_ms on tier1/bridge traces."""
    if q.get('tpot_slo_ms') not in (None, ''):
        return _orig_attach_live_slos(row, q)
    row.update({'deadline_s': float(q['deadline_s']), 'ttft_deadline_s': float(q['ttft_deadline_s']),
                'tpot_slo_ms': None})
    if row['status'] != 'ok':
        outcomes = (False, False, False)
    else:
        def met(field, limit):
            try:
                value = float(row[field])
                return math.isfinite(value) and value <= limit
            except (ValueError, TypeError, KeyError):
                return False
        outcomes = (met('e2e_s', row['deadline_s']), met('ttft_s', row['ttft_deadline_s']), False)
    row.update(dict(zip(('completion_slo_met', 'ttft_slo_met', 'tpot_slo_met'), outcomes)))
    row['overall_slo_met'] = False
    return row


def dataset_for(modality, split):
    """The loader for one modality: the catalog for runs 20-24, else Phase 1's loader."""
    if modality in ('vqa', 'coqa', 'sharegpt'):
        from loaders.catalog import CatalogDataset
        return CatalogDataset(modality, split)
    if modality not in ('chat', 'text', 'image', 'audio'):
        raise ValueError(f'no dataset loader for modality {modality!r}')
    return _orig_load_datasets([modality])[modality]


def macro_load_datasets(modalities):
    """main.load_datasets inside active(): catalog trace pools for runs 20-24, Phase 1 loaders otherwise."""
    return {m: dataset_for(m, 'trace') for m in modalities}


def macro_print_model(nodes, costs, estimated, gains, mix):
    """main.print_model inside active(): the same capacity (sum over nodes of gain / mean cost of the
    mix), with column labels for the macro runs too (main's labels know only chat/text/image/audio)."""
    print('predicted service time when alone, s (* = estimated from the other nodes):')
    dialogue = {run: dataset for dataset, (run, _) in multiturn.DATASETS.items()}
    label = {r: dialogue.get(r) or f'{RUNS[r][0][:4]}{RUNS[r][1]}' for r in mix}
    print(f'  {"node":<16}' + ''.join(f'{label[r]:>9}' for r in mix) + f'{"gain":>7}{"cap req/s":>11}')
    total = 0.0
    for n in nodes:
        cap = gains[n] / sum(p * costs[n][r] for r, p in mix.items())
        total += cap
        cells = ''.join(f'{costs[n][r]:>8.1f}' + ('*' if f'{n}:{r}' in estimated else ' ') for r in mix)
        print(f'  {n:<16}{cells}{gains[n]:>7.2f}{cap:>11.3f}')
    print(f'  cluster capacity for this mix ≈ {total:.3f} req/s; gain = slot_gain')
    return total


def macro_calibrate_node(rows):
    """main.calibrate_node inside active(): falls back when a trace lacks >= 2 image or audio sizes."""
    from router.calibrate import fit_audio_encoding, fit_image_encoding, fit_token_stages
    image_rows = [r for r in rows if r.get('modality') == 'image']
    audio_rows = [r for r in rows if r.get('modality') == 'audio']
    if len({r['size'] for r in image_rows}) >= 2:
        img = fit_image_encoding(image_rows)
    elif image_rows:
        per_img = benchmark.median([float(r['encoding_ms']) / 1000 / int(r['size']) for r in image_rows])
        img = {'image_encode_base': 0.0, 'image_encode_per_image': per_img}
    else:
        img = {'image_encode_base': 0.0, 'image_encode_per_image': 0.0}
    if len({r['size'] for r in audio_rows}) >= 2:
        aud = fit_audio_encoding(audio_rows)
    elif audio_rows:
        per_sec = benchmark.median([float(r['encoding_ms']) / 1000 / float(r['size']) for r in audio_rows])
        aud = {'audio_encode_base': 0.0, 'audio_encode_per_second': per_sec}
    else:
        aud = {'audio_encode_base': 0.0, 'audio_encode_per_second': 0.0}
    return {**img, **aud, **fit_token_stages(rows)}


def file_sha256(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
