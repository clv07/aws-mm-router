# Macrobenchmarking: what it is and how to build yours

> Note (2026-12-09): the macro run ids 09–13 in this historical design note are now 20–24 (20 vqa, 21 coqa, 22/23/24 sharegpt s/m/l); 25 is the CoQA conversation turn.

## 1. The short version

A **microbenchmark** measures one piece of a system alone. A **macrobenchmark** measures the whole system doing realistic work.

Your idea is mostly right: you are building user-like requests from these datasets to see how the router handles them. Two adjustments:

- **The datasets only supply what users ask.** When requests arrive, and in what mix, comes from a trace. `src/tracegen.py` already makes those.
- **The goal is realistic, not "more intensive".** Load is a setting you vary: you test light, medium and heavy traffic with the same requests.

## 2. Micro vs macro in this project

| Benchmark | What it measures | Type |
| --- | --- | --- |
| `benchmark.py` | One request type on one node | Micro |
| `corun.py` | How requests sharing a node slow each other down | Micro |
| `split.py`, `movement.py` | Cost of splitting a request, or of moving data | Micro |
| `main.py run` with today's traces | The full cluster and router under mixed traffic | Macro traffic, artificial requests |
| **Your task** | The same, with real questions | **Macro** |

Today's requests are artificial in two ways. Text prompts are cut to exactly 512, 1,024 or 3,072 tokens, and every image request asks "Describe the image or images concisely."

**Why you need both.** This is chat latency in your existing results:

| Test | Median | p95 (slowest 5% take longer than this) |
| --- | --- | --- |
| Micro: chat alone on the m8g | 5.7 s | n/a |
| Macro: 60% load, `ect` policy | 5.7 s | 10.8 s |
| Macro: 100% load, `ect` policy | 7.6 s | 78 s |
| Macro: 100% load, `least` policy | 66 s | 214 s |

The microbenchmark can't show the last three rows, because waiting in line only happens under traffic. But the macrobenchmark can't easily tell you *why* a request was slow. Micro results explain macro results. (Each macro row is a single run, so treat the numbers as rough.)

## 3. How to create a benchmark

Every benchmark needs these six things:

1. **A question.** Yours could be: *"Does `ect` still beat `least` and `rr` when the requests are real questions?"*
2. **Requests.** Sample real ones with a fixed random seed, and keep their natural lengths.
3. **Traffic.** Choose a mix, an arrival pattern and several load levels. Use *open-loop* arrivals: requests arrive on schedule even if the system is behind, as real users do.
4. **A fair comparison.** Replay the same trace with every policy, so only the policy changes.
5. **Metrics.** Use p95 latency, time to first token, and the share of requests that meet their deadline (*SLO attainment*). Report each request type separately, because an average can hide a slow type.
6. **Repeats.** Use at least 2–3 seeds. One 15-minute run has only about 110–180 requests, so its p95 is noisy.

## 4. Your two datasets

### Images: VQAv2

VQAv2 is a set of human-written questions about COCO photos, such as "How many cones do you see?"

- **You already have the images.** All 5,000 photos in `dataset/coco/val2017` have VQAv2 questions, 26,333 in total. You only need the [validation questions file](https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Questions_Val_mscoco.zip) (3.5 MB).
- **Matching them up:** `image_id` 413552 is the file `000000413552.jpg`.

One request then looks like this:

```text
image: 000000413552.jpg
text:  "How old is the baby? Answer with a single word or phrase."
```

**This could change routing.** About 93% of the reference answers are one word, while today's image descriptions run to about 80–128 tokens. Here is where the time goes for one image today:

| Node | Read image and prompt | Write answer | Total |
| --- | --- | --- | --- |
| c7a | 6 s | 11 s | 17 s |
| m8g | 26 s | 6 s | 32 s |

With one-word answers, the writing time nearly disappears. I'd expect roughly 6 s against 26 s, so the c7a goes from about 2× faster to about 4× faster. That is a prediction your benchmark can test.

### Text: a `stanfordnlp` dataset

Your task says "stanfordmlp", but no Hugging Face organization has that name. It is almost certainly `stanfordnlp`, which has many datasets, so confirm which one with your team.

| Dataset | What it is | Fit |
| --- | --- | --- |
| [`coqa`](https://huggingface.co/datasets/stanfordnlp/coqa) | A passage plus a conversation of questions about it | Question answering, like VQAv2; questions about the same passage can share a node's cache |
| [`SHP`](https://huggingface.co/datasets/stanfordnlp/SHP) | Real Reddit posts asking for help | Most user-like; posts repeat across rows, so keep one row per `post_id` |
| [`web_questions`](https://huggingface.co/datasets/stanfordnlp/web_questions) | Very short factual questions | Close to the chat requests you already have |
| [`imdb`](https://huggingface.co/datasets/stanfordnlp/imdb) | Movie reviews | Weak: these aren't questions |

## 5. Building it

The build steps, the choices to make, and the traps in the current code are in [`macrobenchmark-plan.md`](macrobenchmark-plan.md), with the dataset measurements behind them. That plan recommends SHP as the main text dataset.

## 6. Check yourself

1. Why isn't a folder of VQAv2 questions a macrobenchmark by itself?
2. Why must every policy replay the same trace?
3. `ect` has only been profiled on today's image descriptions. What would it get wrong about VQA requests?

<details>
<summary>Answers</summary>

1. It has no arrival times, mix or load, so nothing ever queues and the router has nothing hard to decide.
2. Otherwise a difference could come from easier requests instead of a better policy.
3. It would expect long answers, so it would overestimate their time, especially on the c7a (about 17 s predicted against about 6 s). It could then send them to a worse node.

</details>
