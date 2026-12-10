"""ShareGPT (ShareGPT_V3_unfiltered_cleaned_split.json): one random user turn per conversation with
the earlier turns as history, oldest user/assistant pairs dropped until the prompt fits
macro_config.MAX_PROMPT_TOKENS; English user turns only. Not scored (open-ended); the reference keeps
the length of the real assistant reply for statistics only (never given to the router)."""
from __future__ import annotations

import json

import macro_config as C

workload = "sharegpt"
ROLES = {"human": "user", "gpt": "assistant"}


def load(root=C.DATA_ROOT):
    path = C.SHAREGPT_DIR / C.SHAREGPT_FILE
    if not path.exists():
        raise SystemExit(f"{path} missing: run `python src/catalog.py download`")
    data = json.loads(path.read_text())
    return [(c["id"], c["conversations"]) for c in data]


def _alternates(turns):
    """True if turns start with a user turn and alternate user/assistant."""
    return all(t.get("from") == ("human" if i % 2 == 0 else "gpt") for i, t in enumerate(turns))


def is_english(text):
    from langdetect import DetectorFactory, LangDetectException, detect
    DetectorFactory.seed = 0   # langdetect is random otherwise
    try:
        return detect(text) == C.SHAREGPT_LANGUAGE
    except LangDetectException:
        return False


def build(record, rng):
    """Pick a user turn, keep it with its history; None if the conversation can't be used."""
    import macro_tokens as T
    conv_id, turns = record
    humans = [i for i, t in enumerate(turns) if t.get("from") == "human"]
    if not humans:
        return None
    k = rng.choice(humans)
    if not _alternates(turns[:k + 1]) or not str(turns[k].get("value", "")).strip():
        return None
    if not is_english(turns[k]["value"]):
        return None
    messages = [{"role": ROLES[t["from"]], "content": t["value"]} for t in turns[:k + 1]]
    sizes = [T.message_tokens(m) for m in messages]
    budget = C.MAX_PROMPT_TOKENS - T.overhead_tokens()
    while sum(sizes) > budget and len(messages) > 1:   # drop the oldest user/assistant pair
        messages, sizes = messages[2:], sizes[2:]
    if sum(sizes) > budget:
        return None
    reply = turns[k + 1]["value"] if k + 1 < len(turns) and turns[k + 1].get("from") == "gpt" else None
    return {"messages": messages, "image_path": None, "source_id": f"{conv_id}#{k}",
            # The _split file cuts long conversations into chunks "<id>_<n>": group by the original.
            "group_id": f"sharegpt-{conv_id.rsplit('_', 1)[0]}", "turn": k // 2,
            "reference": {"reply_tokens": T.text_tokens(reply) if reply else None,
                          "history_turns_kept": len(messages) - 1, "history_turns_original": k}}


score = None
