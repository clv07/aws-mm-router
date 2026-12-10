"""CoQA (stanfordnlp/coqa): one random turn per story, earlier turns (gold answers) as history.

Prompt: user "Read the story and answer each question briefly.\\n\\nStory:\\n{story}\\n\\n{q_0}", then
alternating assistant gold answer / user question up to the chosen question. Scored with SQuAD-style
token F1 against the gold answer."""
from __future__ import annotations

from collections import Counter
import hashlib
import re
import string

import macro_config as C

workload = "coqa"
RUN = "21"


def load(root=C.DATA_ROOT, splits=C.COQA_SPLITS):
    """[(split, row, story, questions, answers)] from the parquet files, validation first."""
    import pandas as pd
    out = []
    for split in splits:
        path = C.COQA_DIR / f"{split}.parquet"
        if not path.exists():
            raise SystemExit(f"{path} missing: run `python src/catalog.py download`")
        df = pd.read_parquet(path)
        for i, r in enumerate(df.itertuples(index=False)):
            questions, answers = list(r.questions), list(r.answers["input_text"])
            if len(questions) != len(answers) or not questions:
                raise SystemExit(f"{path} row {i}: {len(questions)} questions, {len(answers)} answers")
            out.append((split, i, r.story, questions, answers))
    return out


def build(record, rng):
    split, row, story, questions, answers = record
    t = rng.randrange(len(questions))
    messages = [{"role": "user", "content": C.COQA_TEMPLATE.format(
        instruction=C.COQA_INSTRUCTION, story=story, question=questions[0])}]
    for k in range(1, t + 1):
        messages.append({"role": "assistant", "content": answers[k - 1]})
        messages.append({"role": "user", "content": questions[k]})
    story_id = hashlib.sha1(story.encode()).hexdigest()[:12]
    return {"messages": messages, "image_path": None, "source_id": f"{split}-{row}",
            "group_id": f"coqa-{story_id}", "turn": t,
            "reference": {"answer": answers[t], "question": questions[t], "split": split}}


def _normalize(text):
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def score(answer, reference):
    """Token F1 between the answer and the gold answer (SQuAD/CoQA normalization)."""
    pred, gold = _normalize(answer).split(), _normalize(reference["answer"]).split()
    if not pred or not gold:
        return float(pred == gold)
    common = sum((Counter(pred) & Counter(gold)).values())
    if common == 0:
        return 0.0
    p, r = common / len(pred), common / len(gold)
    return 2 * p * r / (p + r)
