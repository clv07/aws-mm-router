"""VQAv2 (val2014 questions and annotations) on the COCO val2017 photos already in dataset/coco.

One question per image (seeded choice); prompt = the image + "{question}\\nAnswer the question using a
single word or phrase." Scored with the official VQA accuracy (normalized answer, min(matches/3, 1),
averaged over the 10 leave-one-out subsets of the human answers)."""
from __future__ import annotations

from collections import defaultdict
import json
import re

import macro_config as C

workload = "vqa"
RUN = "20"


def load(root=C.DATA_ROOT):
    """[(image_id, image_path, [(question, annotation), ...])] for every val2017 image, by image_id."""
    folder = C.VQAV2_DIR
    for name in (C.VQAV2_QUESTIONS, C.VQAV2_ANNOTATIONS):
        if not (folder / name).exists():
            raise SystemExit(f"{folder / name} missing: run `python src/catalog.py download`")
    questions = json.loads((folder / C.VQAV2_QUESTIONS).read_text())["questions"]
    annotations = {a["question_id"]: a for a in
                   json.loads((folder / C.VQAV2_ANNOTATIONS).read_text())["annotations"]}
    images = {int(p.stem): p for p in C.COCO_IMAGES.glob("*.jpg")}
    if not images:
        raise SystemExit(f"no COCO images in {C.COCO_IMAGES}: python src/loaders/coco.py --download")
    by_image = defaultdict(list)
    for q in questions:
        if q["image_id"] in images:
            by_image[q["image_id"]].append((q, annotations[q["question_id"]]))
    return [(image_id, images[image_id], sorted(pairs, key=lambda p: p[0]["question_id"]))
            for image_id, pairs in sorted(by_image.items())]


def build(record, rng):
    image_id, path, pairs = record
    q, a = rng.choice(pairs)
    assert q["image_id"] == a["image_id"] == image_id and path.stem == f"{image_id:012d}"
    text = C.VQA_TEMPLATE.format(question=q["question"])
    return {"messages": [{"role": "user", "content": [{"type": "image", "path": str(path)},
                                                      {"type": "text", "text": text}]}],
            "image_path": str(path), "source_id": str(q["question_id"]), "group_id": f"coco-{image_id}",
            "turn": 0,
            "reference": {"answers": [x["answer"] for x in a["answers"]],
                          "answer_type": a["answer_type"], "question_type": a["question_type"],
                          "question": q["question"]}}


# ---- official VQA answer normalization (VQA eval / EvalAI answer processor)
CONTRACTIONS = {
    "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've", "couldnt": "couldn't",
    "couldn'tve": "couldn't've", "couldnt've": "couldn't've", "didnt": "didn't", "doesnt": "doesn't",
    "dont": "don't", "hadnt": "hadn't", "hadnt've": "hadn't've", "hadn'tve": "hadn't've", "hasnt": "hasn't",
    "havent": "haven't", "hed": "he'd", "hed've": "he'd've", "he'dve": "he'd've", "hes": "he's",
    "howd": "how'd", "howll": "how'll", "hows": "how's", "Id've": "I'd've", "I'dve": "I'd've", "Im": "I'm",
    "Ive": "I've", "isnt": "isn't", "itd": "it'd", "itd've": "it'd've", "it'dve": "it'd've", "itll": "it'll",
    "let's": "let's", "maam": "ma'am", "mightnt": "mightn't", "mightnt've": "mightn't've",
    "mightn'tve": "mightn't've", "mightve": "might've", "mustnt": "mustn't", "mustve": "must've",
    "neednt": "needn't", "notve": "not've", "oclock": "o'clock", "oughtnt": "oughtn't",
    "ow's'at": "'ow's'at", "'ows'at": "'ow's'at", "'ow'sat": "'ow's'at", "shant": "shan't",
    "shed've": "she'd've", "she'dve": "she'd've", "she's": "she's", "shouldve": "should've",
    "shouldnt": "shouldn't", "shouldnt've": "shouldn't've", "shouldn'tve": "shouldn't've",
    "somebody'd": "somebodyd", "somebodyd've": "somebody'd've", "somebody'dve": "somebody'd've",
    "somebodyll": "somebody'll", "somebodys": "somebody's", "someoned": "someone'd",
    "someoned've": "someone'd've", "someone'dve": "someone'd've", "someonell": "someone'll",
    "someones": "someone's", "somethingd": "something'd", "somethingd've": "something'd've",
    "something'dve": "something'd've", "somethingll": "something'll", "thats": "that's",
    "thered": "there'd", "thered've": "there'd've", "there'dve": "there'd've", "therere": "there're",
    "theres": "there's", "theyd": "they'd", "theyd've": "they'd've", "they'dve": "they'd've",
    "theyll": "they'll", "theyre": "they're", "theyve": "they've", "twas": "'twas", "wasnt": "wasn't",
    "wed've": "we'd've", "we'dve": "we'd've", "weve": "we've", "werent": "weren't", "whatll": "what'll",
    "whatre": "what're", "whats": "what's", "whatve": "what've", "whens": "when's", "whered": "where'd",
    "wheres": "where's", "whereve": "where've", "whod": "who'd", "whod've": "who'd've",
    "who'dve": "who'd've", "wholl": "who'll", "whos": "who's", "whove": "who've", "whyll": "why'll",
    "whyre": "why're", "whys": "why's", "wont": "won't", "wouldve": "would've", "wouldnt": "wouldn't",
    "wouldnt've": "wouldn't've", "wouldn'tve": "wouldn't've", "yall": "y'all", "yall'll": "y'all'll",
    "y'allll": "y'all'll", "yall'd've": "y'all'd've", "y'alld've": "y'all'd've", "y'all'dve": "y'all'd've",
    "youd": "you'd", "youd've": "you'd've", "you'dve": "you'd've", "youll": "you'll", "youre": "you're",
    "youve": "you've"}
NUMBERS = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
           "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
ARTICLES = {"a", "an", "the"}
PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
COMMA_STRIP = re.compile(r"(\d)(,)(\d)")
PUNCT = [";", r"/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-", ">", "<", "@", "`",
         ",", "?", "!"]


def _punctuation(text):
    out = text
    for p in PUNCT:
        if (p + " " in text or " " + p in text) or COMMA_STRIP.search(text) is not None:
            out = out.replace(p, "")
        else:
            out = out.replace(p, " ")
    return PERIOD_STRIP.sub("", out)


def _digits_articles(text):
    words = []
    for word in text.lower().split():
        word = NUMBERS.get(word, word)
        if word not in ARTICLES:
            words.append(CONTRACTIONS.get(word, word))
    return " ".join(words)


def normalize(answer: str) -> str:
    answer = answer.replace("\n", " ").replace("\t", " ").strip()
    return _digits_articles(_punctuation(answer))


def score(answer, reference):
    """Official VQA accuracy of one answer against the 10 human answers."""
    pred = normalize(answer)
    gts = [normalize(a) for a in reference["answers"]]
    accs = []
    for i in range(len(gts)):
        others = gts[:i] + gts[i + 1:]
        accs.append(min(1.0, sum(g == pred for g in others) / 3))
    return sum(accs) / len(accs)
