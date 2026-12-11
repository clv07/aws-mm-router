#!/usr/bin/env python3
"""Frozen request catalog for the macrobenchmark: every real request (VQAv2, CoQA, ShareGPT), its
class, prompt-token estimate and reference answer, split into a profiling pool and a trace pool.

  python src/catalog.py download        # datasets + tokenizer at the pinned revisions
  python src/catalog.py build           # dataset/catalog/catalog.jsonl + catalog_meta.json
  python src/catalog.py stats           # per-class counts, lengths, ShareGPT shares; fails if a block is short
  python src/catalog.py show --run 20 -n 3          # read rendered requests by eye
  python src/catalog.py verify --url http://127.0.0.1:8080   # server token counts vs the estimates

Splits (D4): per class, PROFILE_POOL requests spread over the length range go to the profiling pool;
the rest (capped at TRACE_POOL_CAP, seeded shuffle) form the trace pool. Trace index 0 is the warm-up;
indices 1.. are cut into SEED_BLOCKS equal disjoint blocks, one per evaluation seed. Splits are by
group (image, story, conversation), so related requests never land on both sides.
Everything is seeded (CATALOG_SEED); two builds give the same sha256.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

import macro_config as C
from macro_core import MACRO_RUNS, RUNS
from loaders.catalog import blocks

RUN_OF = {"vqav2": "20", "coqa": "21"}   # ShareGPT runs come from SHAREGPT_CLASS_RUN by length
# The frozen catalog was built when runs 20-24 were numbered 09-13, and the build seeds its shuffles
# with the run id. A rebuild therefore seeds and stores the old ids (and readers map them back), so
# it reproduces the locked catalog byte for byte.
STORED_RUN_IDS = {new: old for old, new in C.CATALOG_RUN_IDS.items()}


def stored_run(run):
    """The run id the catalog file uses for run (09-13 for 20-24)."""
    return STORED_RUN_IDS.get(run, run)
DOWNLOADS = C.CATALOG_DIR / "downloads.json"
# Tracked in git (dataset/ is not): source-file hashes and the catalog sha256 every teammate must reproduce.
LOCK = Path("results/macro/catalog.lock.json")


# ---------------------------------------------------------------- download

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_files() -> list[Path]:
    """Every downloaded input file the catalog depends on."""
    return [C.VQAV2_DIR / C.VQAV2_QUESTIONS, C.VQAV2_DIR / C.VQAV2_ANNOTATIONS,
            *(C.COQA_DIR / f"{s}.parquet" for s in C.COQA_SPLITS),
            C.SHAREGPT_DIR / C.SHAREGPT_FILE,
            C.TOKENIZER_DIR / "tokenizer.json", C.TOKENIZER_DIR / "preprocessor_config.json"]


def download(args):
    """Fetch Phase 1's COCO val2017 and CNN/DailyMail (if missing) and every catalog source at its pinned
    revision, then record sizes and sha256."""
    import urllib.request
    import zipfile
    from huggingface_hub import hf_hub_download
    from loaders.cnn_dailymail import CNNDailyMailDataset
    from loaders.coco import COCODataset
    if not any(C.COCO_IMAGES.glob("*.jpg")):   # Phase 1's images (VQA and runs 05/06 use them)
        print("downloading COCO val2017", flush=True)
        COCODataset.download(C.COCO_IMAGES.parent)
    if not (C.CNN_DAILYMAIL_DIR / "dataset").exists():   # Phase 1's articles (run 03, the S2 mix)
        print("downloading CNN/DailyMail", flush=True)
        CNNDailyMailDataset.download(C.CNN_DAILYMAIL_DIR)
    C.VQAV2_DIR.mkdir(parents=True, exist_ok=True)
    for url in C.VQAV2_URLS:
        archive = C.VQAV2_DIR / url.rsplit("/", 1)[1]
        if not archive.exists():
            print("downloading", url, flush=True)
            urllib.request.urlretrieve(url, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(C.VQAV2_DIR)
    C.COQA_DIR.mkdir(parents=True, exist_ok=True)
    for split in C.COQA_SPLITS:
        path = hf_hub_download(C.COQA_HF_ID, f"data/{split}-00000-of-00001.parquet",
                               repo_type="dataset", revision=C.COQA_REVISION)
        Path(C.COQA_DIR / f"{split}.parquet").write_bytes(Path(path).read_bytes())
    hf_hub_download(C.SHAREGPT_HF_ID, C.SHAREGPT_FILE, repo_type="dataset",
                    revision=C.SHAREGPT_REVISION, local_dir=C.SHAREGPT_DIR)
    for name in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "chat_template.json"):
        hf_hub_download(C.TOKENIZER_HF_ID, name, revision=C.TOKENIZER_REVISION, local_dir=C.TOKENIZER_DIR)
    record_downloads()



def record_downloads():
    C.CATALOG_DIR.mkdir(parents=True, exist_ok=True)
    info = {str(p): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in source_files()}
    DOWNLOADS.write_text(json.dumps(info, indent=1, sort_keys=True))
    print(f"recorded {len(info)} source files in {DOWNLOADS}")


def check_downloads():
    """Fail unless every source file matches the lock file's (else the first build's) size and sha256."""
    if LOCK.exists():
        recorded = json.loads(LOCK.read_text())["downloads"]
    elif DOWNLOADS.exists():
        recorded = json.loads(DOWNLOADS.read_text())
    else:
        record_downloads()
        return
    for p in source_files():
        want = recorded.get(str(p))
        if want is None or not p.exists() or p.stat().st_size != want["bytes"] or sha256(p) != want["sha256"]:
            raise SystemExit(f"{p} differs from {DOWNLOADS}: re-download, or delete {DOWNLOADS} "
                             "on purpose to accept new source files (then rebuild and reprofile)")


# ---------------------------------------------------------------- build

def candidates(name, adapter, records):
    """Catalog rows (without split) from one source's records; drops prompts over the limit."""
    import macro_tokens as T
    rng = random.Random(f"{C.CATALOG_SEED}:{name}")
    rows, dropped = [], Counter()
    for record in records:
        item = adapter.build(record, rng)
        if item is None:
            dropped["unusable"] += 1
            continue
        tokens = T.prompt_tokens(item["messages"])
        if tokens > C.MAX_PROMPT_TOKENS:
            dropped["too_long"] += 1
            continue
        run = RUN_OF.get(name) or sharegpt_run(tokens)
        rows.append({"cid": f"{name}:{item['source_id']}", "run": run, "workload": RUNS[run][0],
                     "cls": RUNS[run][1], "source": name, "prompt_tokens_est": tokens, **item})
    return rows, dropped


def sharegpt_run(tokens):
    lo, hi = C.SHAREGPT_BOUNDS
    return C.SHAREGPT_CLASS_RUN["s" if tokens < lo else "m" if tokens < hi else "l"]


def required_per_block(shares):
    """Most requests of each run one seed's trace can need: largest planned mix share x the highest
    load x CAPACITY_GUESS x a 30-minute trace, plus 4 Poisson standard deviations."""
    saved = C.SHAREGPT_SHARES
    C.SHAREGPT_SHARES = shares
    try:
        mixes = C.macro_mixes()
    finally:
        C.SHAREGPT_SHARES = saved
    need = {}
    for spec in mixes.values():
        weights = dict((k, float(v)) for k, v in (p.split("=") for p in spec.split(",")))
        total = sum(weights.values())
        for run, w in weights.items():
            mean = w / total * max(C.SIM_LOADS) * C.CAPACITY_GUESS * max(C.DURATION_S, 1800)
            need[run] = max(need.get(run, 0), math.ceil(mean + 4 * math.sqrt(mean)))
    return need


def profile_pool(run, rows):
    """(shuffled rows, profiling pool, rows the pool was drawn from) of one run (class): the pool is
    length-stratified, PROFILE_POOL requests evenly spaced over the sorted prompt lengths."""
    rng = random.Random(f"{C.CATALOG_SEED}:split:{stored_run(run)}")
    rows = sorted(rows, key=lambda r: r["cid"])
    rng.shuffle(rows)
    # CoQA: profile from train when train was added, so every validation story stays in the trace pool
    # (the F1 check scores validation only; the model may have seen train).
    profile_from = [r for r in rows if r["reference"].get("split") == "train"] if run == "21" else []
    if len(profile_from) < 4 * C.PROFILE_POOL:
        profile_from = rows
    by_length = sorted(profile_from, key=lambda r: r["prompt_tokens_est"])   # stable: ties keep shuffled order
    n = len(by_length)
    if n < C.PROFILE_POOL + 1 + C.SEED_BLOCKS:
        raise SystemExit(f"run {run}: only {n} usable requests")
    picks = {round((i + 0.5) * n / C.PROFILE_POOL - 0.5) for i in range(C.PROFILE_POOL)}
    profile = [by_length[i] for i in sorted(picks)]
    rng.shuffle(profile)
    return rows, profile, profile_from


def trace_pool(run, rows, profile_groups, coqa_validation_first):
    """Shuffled trace pool of one run: no group that is in ANY run's profiling pool (a ShareGPT
    conversation's chunks can land in different classes), capped at TRACE_POOL_CAP."""
    rng = random.Random(f"{C.CATALOG_SEED}:trace:{stored_run(run)}")
    trace = [r for r in rows if r["group_id"] not in profile_groups]
    if coqa_validation_first:   # CoQA with train added: all validation turns, train fills the cap
        val = [r for r in trace if r["reference"].get("split") != "train"]
        train = [r for r in trace if r["reference"].get("split") == "train"]
        trace = val + train[:max(0, C.TRACE_POOL_CAP - len(val))]
        rng.shuffle(trace)   # validation spread evenly over the seed blocks
    return trace[:C.TRACE_POOL_CAP]


def split_all(rows):
    """Assign split and index within each run: profiling pools first, then trace pools without any
    profiled group."""
    pools = {run: profile_pool(run, [r for r in rows if r["run"] == run]) for run in MACRO_RUNS}
    profile_groups = {r["group_id"] for _, profile, _ in pools.values() for r in profile}
    out = []
    for run, (shuffled, profile, profile_from) in pools.items():
        trace = trace_pool(run, shuffled, profile_groups, profile_from is not shuffled)
        for split, pool in (("profile", profile), ("trace", trace)):
            for i, r in enumerate(pool):
                r.update(split=split, index=i)
        out += profile + trace
    return out


def build(args):
    """Build the whole catalog from the downloaded sources (deterministic)."""
    from catalog_sources import SOURCES, coqa
    check_downloads()
    rows, notes = [], {}
    for name, adapter in SOURCES.items():
        if name == "coqa":
            records = coqa.load(splits=C.COQA_SPLITS[:1])
        else:
            records = adapter.load()
        print(f"{name}: {len(records)} records", flush=True)
        got, dropped = candidates(name, adapter, records)
        notes[name] = {"records": len(records), "kept": len(got), "dropped": dict(dropped)}
        rows += got
    shares = natural_shares(rows)
    need = required_per_block(shares)
    # CoQA validation has 500 stories; add the train split when a seed block would run short.
    coqa_need = C.PROFILE_POOL + 1 + C.SEED_BLOCKS * need["21"]
    if sum(r["run"] == "21" for r in rows) < coqa_need:
        extra, dropped = candidates("coqa", coqa, coqa.load(splits=C.COQA_SPLITS[1:]))
        print(f"coqa: validation short of {coqa_need}; adding {len(extra)} train turns", flush=True)
        notes["coqa"]["train_added"] = len(extra)
        rows += extra
    out = split_all(rows)
    out.sort(key=lambda r: (r["run"], r["split"] != "profile", r["index"]))
    check_catalog(out, need)
    write_catalog(out, shares, need, notes)


def natural_shares(rows):
    counts = Counter(r["run"] for r in rows if r["source"] == "sharegpt")
    total = sum(counts.values())
    return {run: round(counts[run] / total, 4) for run in C.SHAREGPT_CLASS_RUN.values()}


def check_catalog(rows, need):
    """Fail loudly on anything that would make results wrong (plan §7 fail-loud checks)."""
    cids = Counter(r["cid"] for r in rows)
    dup = [c for c, k in cids.items() if k > 1]
    if dup:
        raise SystemExit(f"duplicate cids: {dup[:5]}")
    profiled = {r["group_id"] for r in rows if r["split"] == "profile"}
    leaked = profiled & {r["group_id"] for r in rows if r["split"] == "trace"}
    if leaked:
        raise SystemExit(f"{len(leaked)} groups in both splits, e.g. {sorted(leaked)[:3]}")
    for run in MACRO_RUNS:
        mine = [r for r in rows if r["run"] == run]
        profile = {r["group_id"] for r in mine if r["split"] == "profile"}
        trace = [r for r in mine if r["split"] == "trace"]
        if len(profile) < C.PROFILE_POOL:
            raise SystemExit(f"run {run}: profiling pool has {len(profile)} < {C.PROFILE_POOL}")
        size = blocks(len(trace))[0][1] - 1
        if size < need.get(run, 0):
            raise SystemExit(f"run {run}: seed block of {size} < {need[run]} needed "
                             "(30-minute trace at the highest simulated load)")
    for r in rows:
        if r["prompt_tokens_est"] > C.MAX_PROMPT_TOKENS:
            raise SystemExit(f"{r['cid']}: {r['prompt_tokens_est']} tokens > {C.MAX_PROMPT_TOKENS}")
        if r["image_path"] and not Path(r["image_path"]).exists():
            raise SystemExit(f"{r['cid']}: missing image {r['image_path']}")


def write_catalog(rows, shares, need, notes):
    """Write catalog.jsonl and catalog_meta.json in the stored run ids, only if the build matches the lock."""
    old = lambda d: {stored_run(k): v for k, v in d.items()}   # noqa: E731
    text = "".join(json.dumps({**r, "run": stored_run(r["run"])}, sort_keys=True) + "\n" for r in rows)
    meta = {"sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "rows": len(rows), "seed": C.CATALOG_SEED,
            "sources": {"vqav2": {"files": [C.VQAV2_QUESTIONS, C.VQAV2_ANNOTATIONS], "urls": list(C.VQAV2_URLS)},
                        "coqa": {"hf_id": C.COQA_HF_ID, "revision": C.COQA_REVISION},
                        "sharegpt": {"hf_id": C.SHAREGPT_HF_ID, "revision": C.SHAREGPT_REVISION,
                                     "file": C.SHAREGPT_FILE, "language": C.SHAREGPT_LANGUAGE},
                        "coco_images": str(C.COCO_IMAGES)},
            "downloads": json.loads(DOWNLOADS.read_text()),
            "tokenizer": {"hf_id": C.TOKENIZER_HF_ID, "revision": C.TOKENIZER_REVISION,
                          "system_prompt": C.SYSTEM_PROMPT, "image_extra_tokens": C.IMAGE_EXTRA_TOKENS},
            "templates": {"vqa": C.VQA_TEMPLATE, "coqa": C.COQA_TEMPLATE, "coqa_instruction": C.COQA_INSTRUCTION},
            "filters": {"max_prompt_tokens": C.MAX_PROMPT_TOKENS, "sharegpt_bounds": C.SHAREGPT_BOUNDS},
            "pools": {"profile": C.PROFILE_POOL, "trace_cap": C.TRACE_POOL_CAP, "seed_blocks": C.SEED_BLOCKS},
            "sharegpt_shares": old(shares), "required_per_block": old(need), "build_notes": notes,
            "per_run": old({run: summary([r for r in rows if r["run"] == run]) for run in MACRO_RUNS})}
    check_lock(meta, write=False)   # before writing: a build that differs must not replace the good files
    C.CATALOG_DIR.mkdir(parents=True, exist_ok=True)
    C.CATALOG_FILE.write_text(text, encoding="utf-8")
    C.CATALOG_META.write_text(json.dumps(meta, indent=1, sort_keys=True))
    check_lock(meta)
    print(f"wrote {C.CATALOG_FILE} ({len(rows)} rows, sha256 {meta['sha256'][:12]}) and {C.CATALOG_META}")
    print_stats(load_meta())


def check_lock(meta, write=True):
    """The tracked lock records the catalog everyone must get; a different build is an error. Without
    a lock, write one (unless write=False)."""
    if LOCK.exists():
        want = json.loads(LOCK.read_text())["catalog_sha256"]
        if want != meta["sha256"]:
            raise SystemExit(f"built catalog {meta['sha256'][:12]} != {LOCK} {want[:12]}: sources or settings "
                             f"differ (nothing written). If the change is intended, delete {LOCK}, rebuild, "
                             "and reprofile")
        return
    if not write:
        return
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(json.dumps({"catalog_sha256": meta["sha256"], "rows": meta["rows"],
                                "downloads": meta["downloads"], "sharegpt_shares": meta["sharegpt_shares"]},
                               indent=1, sort_keys=True))
    print(f"wrote {LOCK} (commit it)")


def summary(rows):
    tokens = sorted(r["prompt_tokens_est"] for r in rows if r["split"] == "trace")
    trace = [r for r in rows if r["split"] == "trace"]
    q = lambda p: tokens[min(len(tokens) - 1, int(p * len(tokens)))]
    return {"profile": sum(r["split"] == "profile" for r in rows), "trace": len(trace),
            "seed_blocks": blocks(len(trace)),
            "prompt_tokens": {"p10": q(.1), "median": statistics.median(tokens), "p90": q(.9),
                              "max": tokens[-1]}}


# ---------------------------------------------------------------- stats, show, verify

def load_catalog():
    if not C.CATALOG_FILE.exists():
        raise SystemExit(f"{C.CATALOG_FILE} missing: run `python src/catalog.py build`")
    rows = [json.loads(line) for line in C.CATALOG_FILE.read_text(encoding="utf-8").split("\n") if line]
    for r in rows:   # the catalog file predates the 20-24 run ids; it stays byte-identical
        r["run"] = C.CATALOG_RUN_IDS.get(r["run"], r["run"])
    return rows


def load_meta():
    if not C.CATALOG_META.exists():
        raise SystemExit(f"{C.CATALOG_META} missing: run `python src/catalog.py build`")
    meta = json.loads(C.CATALOG_META.read_text())
    for key in ("per_run", "required_per_block", "sharegpt_shares"):   # old run-id keys -> 20-24
        if isinstance(meta.get(key), dict):
            meta[key] = {C.CATALOG_RUN_IDS.get(k, k): v for k, v in meta[key].items()}
    return meta


def print_stats(meta):
    print(f"catalog {meta['sha256'][:12]}: {meta['rows']} rows")
    for run, s in meta["per_run"].items():
        t = s["prompt_tokens"]
        print(f"  {run} {RUNS[run][0]:<9}{RUNS[run][1]:<5} profile {s['profile']:>3}  trace {s['trace']:>5}  "
              f"block {s['seed_blocks'][0][1] - 1:>4} (need {meta['required_per_block'].get(run, 0):>3})  "
              f"prompt tokens p10/median/p90/max {t['p10']}/{t['median']:g}/{t['p90']}/{t['max']}")
    print(f"  ShareGPT natural shares (copy into macro_config.SHAREGPT_SHARES): {meta['sharegpt_shares']}")
    for name, n in meta["build_notes"].items():
        print(f"  {name}: {n}")


def stats(args):
    meta = load_meta()
    print_stats(meta)
    if sha256(C.CATALOG_FILE) != meta["sha256"]:
        raise SystemExit("catalog.jsonl does not match catalog_meta.json's sha256")
    if {k: float(v) for k, v in C.SHAREGPT_SHARES.items()} != meta["sharegpt_shares"]:
        raise SystemExit(f"macro_config.SHAREGPT_SHARES {C.SHAREGPT_SHARES} != catalog {meta['sharegpt_shares']}: "
                         "copy the catalog's shares into macro_config.py")
    for run, s in meta["per_run"].items():
        if s["seed_blocks"][0][1] - 1 < meta["required_per_block"].get(run, 0):
            raise SystemExit(f"run {run}: seed block too small")
    print("stats OK")


def show(args):
    rows = [r for r in load_catalog() if r["run"] == args.run and r["split"] == args.split]
    for r in rows[:args.n]:
        print(f"--- {r['cid']} ({r['run']} {r['split']} #{r['index']}, {r['prompt_tokens_est']} tokens)")
        for m in r["messages"]:
            content = m["content"] if isinstance(m["content"], str) else " ".join(
                f"[image {c['path']}]" if c["type"] == "image" else c["text"] for c in m["content"])
            print(f"  {m['role']}: {content[:args.chars]}{'...' if len(content) > args.chars else ''}")
        print(f"  reference: {json.dumps(r['reference'])[:300]}")


def verify(args):
    """Send a stratified sample with max_tokens 1; server prompt tokens must match the estimates."""
    import requests
    from loaders.catalog import to_openai
    rows = [r for r in load_catalog() if r["split"] == "trace"]
    rng = random.Random(f"{C.CATALOG_SEED}:verify")
    sample = []
    per_run = max(1, args.n // len(MACRO_RUNS))
    for run in MACRO_RUNS:
        mine = [r for r in rows if r["run"] == run]
        sample += rng.sample(mine, min(per_run, len(mine)))
    bad, moved, results = [], [], []
    for r in sample:
        body = {"messages": to_openai(r["messages"]), "max_tokens": 1, "temperature": 0,
                "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
        resp = requests.post(args.url.rstrip("/") + "/v1/chat/completions", json=body, timeout=600)
        resp.raise_for_status()
        server = resp.json()["usage"]["prompt_tokens"]
        est = r["prompt_tokens_est"]
        ok = abs(server - est) <= max(0.03 * server, 10)
        results.append({"cid": r["cid"], "run": r["run"], "estimate": est, "server": server, "ok": ok})
        if not ok:
            bad.append(results[-1])
        if r["source"] == "sharegpt" and sharegpt_run(server) != r["run"]:
            moved.append(results[-1])
    out = C.CATALOG_DIR / "verify.json"
    out.write_text(json.dumps({"url_host": "redacted", "catalog_sha256": load_meta()["sha256"],
                               "results": results}, indent=1))
    diffs = [x["server"] - x["estimate"] for x in results]
    print(f"{len(results)} requests: {len(bad)} outside max(3%, 10 tokens); server - estimate "
          f"median {statistics.median(diffs):+g}, min {min(diffs):+g}, max {max(diffs):+g} -> {out}")
    if moved:
        print(f"{len(moved)} ShareGPT requests change class by the server's count: {moved[:5]}")
    if bad or moved:
        raise SystemExit("token estimates disagree with the server: fix macro_config (IMAGE_EXTRA_TOKENS, "
                         "SYSTEM_PROMPT) or the template, rebuild the catalog, and verify again before profiling")
    print("verify OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="fetch datasets and tokenizer at the pinned revisions").set_defaults(func=download)
    sub.add_parser("build", help="build dataset/catalog/catalog.jsonl").set_defaults(func=build)
    sub.add_parser("stats", help="per-class counts and lengths; fails if anything is short").set_defaults(func=stats)
    p = sub.add_parser("show", help="print rendered requests")
    p.add_argument("--run", required=True, choices=MACRO_RUNS)
    p.add_argument("--split", default="trace", choices=("profile", "trace"))
    p.add_argument("-n", type=int, default=10)
    p.add_argument("--chars", type=int, default=300, help="characters per message to print")
    p.set_defaults(func=show)
    p = sub.add_parser("verify", help="compare server prompt token counts with the estimates")
    p.add_argument("--url", required=True, help="llama-server address")
    p.add_argument("-n", type=int, default=200, help="requests in the sample (default 200)")
    p.set_defaults(func=verify)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
