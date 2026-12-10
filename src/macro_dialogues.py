#!/usr/bin/env python3
"""CoQA conversation manifest for the macro conversation turns (run 25), in the team's format.

  python src/macro_dialogues.py build    # write dataset/reuse-coqa/manifest.jsonl (deterministic)
  python src/macro_dialogues.py verify   # check the manifest against macro_config.DIALOGUE_MANIFEST_SHA256

DIALOGUE_STORIES stories with a fixed seed, never a story the catalog uses (every catalog group_id is
excluded). Each story has at least 3 questions, a gold answer of 2+ words for each of the first 3, and
a turn-3 prompt under DIALOGUE_MAX_PROMPT_TOKENS. Turn k resends the story, the earlier questions and
their gold answers (loaders.multiturn.dialogue_payload), so a node holding turn k-1 can reuse it.
dataset/ is not in git: the build is deterministic and its sha256 is pinned in macro_config.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

import macro_config as C

TURNS = 3


def context_of(story):
    return f"{C.COQA_INSTRUCTION}\n\nStory:\n{story}"


def entry(split, row, story, questions, answers):
    """One manifest line (team format, loaders.multiturn.load_manifest); no media."""
    return {"dataset": "coqa", "context_id": f"{split}-{row}", "source_id": f"{split}-{row}",
            "context": context_of(story),
            "turns": [{"question": q, "answer": a} for q, a in zip(questions[:TURNS], answers[:TURNS])]}


def turn3_messages(e):
    """The turn-3 prompt's messages, as dialogue_payload builds them (strings; same text)."""
    messages = [{"role": "user", "content": e["context"]}]
    for i, t in enumerate(e["turns"]):
        messages.append({"role": "user", "content": t["question"]})
        if i < TURNS - 1:
            messages.append({"role": "assistant", "content": t["answer"]})
    return messages


def usable(record):
    _split, _row, story, questions, answers = record
    return (bool(story and story.strip()) and len(questions) >= TURNS
            and all(isinstance(q, str) and q.strip() for q in questions[:TURNS])
            and all(isinstance(a, str) and len(a.split()) >= 2 for a in answers[:TURNS]))


def group_id(story):
    """The catalog's group id of a CoQA story (catalog_sources.coqa.build)."""
    return f"coqa-{hashlib.sha1(story.encode()).hexdigest()[:12]}"


def select(records, excluded_groups, count_tokens, n=None, seed=None, max_tokens=None):
    """Manifest entries: n usable stories outside excluded_groups, in a seeded order, each with a
    turn-3 prompt under max_tokens (count_tokens(messages) -> int)."""
    n = C.DIALOGUE_STORIES if n is None else n
    seed = C.DIALOGUE_SEED if seed is None else seed
    max_tokens = C.DIALOGUE_MAX_PROMPT_TOKENS if max_tokens is None else max_tokens
    order = list(range(len(records)))
    random.Random(seed).shuffle(order)
    out, seen = [], set()
    for i in order:
        record = records[i]
        story = record[2]
        if not usable(record) or group_id(story) in excluded_groups or group_id(story) in seen:
            continue
        e = entry(*record)
        if count_tokens(turn3_messages(e)) >= max_tokens:
            continue
        seen.add(group_id(story))
        out.append(e)
        if len(out) == n:
            return out
    raise SystemExit(f"only {len(out)} usable CoQA stories outside the catalog (need {n})")


def render(entries):
    return "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries).encode("utf-8")


def build(args):
    from catalog import load_catalog
    from catalog_sources import coqa
    import macro_tokens as T
    excluded = {r["group_id"] for r in load_catalog()}
    data = render(select(coqa.load(), excluded, T.prompt_tokens))
    digest = hashlib.sha256(data).hexdigest()
    if C.DIALOGUE_MANIFEST_SHA256 and digest != C.DIALOGUE_MANIFEST_SHA256 and not args.force:
        raise SystemExit(f"built manifest {digest[:12]} != pinned DIALOGUE_MANIFEST_SHA256 "
                         f"{C.DIALOGUE_MANIFEST_SHA256[:12]}: sources or settings differ (--force writes it anyway)")
    C.DIALOGUE_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    C.DIALOGUE_MANIFEST.write_bytes(data)
    stories = data.count(b"\n")
    print(f"wrote {C.DIALOGUE_MANIFEST}: {stories} stories, sha256 {digest}")


def verify(args):
    path = Path(args.manifest)
    if not path.exists():
        raise SystemExit(f"{path} missing: run `python src/macro_dialogues.py build`")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != C.DIALOGUE_MANIFEST_SHA256:
        raise SystemExit(f"{path} sha256 {digest[:12]} != pinned {C.DIALOGUE_MANIFEST_SHA256[:12]}")
    print(f"{path}: sha256 matches the pinned manifest")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("build", help=f"write {C.DIALOGUE_MANIFEST}")
    s.add_argument("--force", action="store_true", help="write even if the sha256 differs from the pinned one")
    s.set_defaults(func=build)
    s = sub.add_parser("verify", help="check a manifest against the pinned sha256")
    s.add_argument("--manifest", default=str(C.DIALOGUE_MANIFEST))
    s.set_defaults(func=verify)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
