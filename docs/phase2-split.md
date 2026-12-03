# Phase 2: Splitting a Request Across Nodes

## Why split

A request has two parts: reading the prompt (encode + prefill) and writing the answer (decode). Our nodes are good
at different parts: the c7a reads prompts fastest, and the m8g writes answers about twice as fast. So a request
might finish sooner if one node reads the prompt and another writes the answer.

The catch: the second node needs the first node's work. That work is the **KV cache**, about 37 KB per prompt
token (about 114 MB for a 3,072-token prompt). The split pays only if moving it costs less than the time saved.

## How it works

llama-server can save a slot's KV cache to a file and load it again. A split uses that:

1. Node A reads the prompt and stops after one token.
2. A saves its KV cache to a file.
3. The file is copied to node B.
4. B loads the file and writes the answer, without reading the prompt again.

We only split at this one point (prompt, then answer). The model is whole on every node.

Every node must be started with `CACHE_RAM=0 ./src/run.sh qwen`. That turns on slot saving; without it every
split fails with HTTP 501.

## The three files

| File | What it does |
| --- | --- |
| `src/split.py` | Measures each workload alone on each node, then split over each pair of nodes |
| `src/split_repeat.py` | Measures follow-up questions about the same article, image or audio |
| `src/split_costs.py` | Turns those measurements into numbers a router can read. Sends no requests |

```bash
python src/split.py run --nodes nodes.aws.json --label aws-p2 --transport direct
python src/split_costs.py split results/split/aws-p2

python src/split_repeat.py --nodes nodes.aws.json --label aws-rep --answer m8g.xlarge \
  --other c7i.2xlarge --transport direct
python src/split_costs.py reuse results/split/aws-rep
```

Results go to `results/split/<label>/`. Each script lists its options with `--help`.

## Follow-up questions

A request leaves its KV cache behind. If the next question is about the same context, that cache can be reused
and only the new question has to be read. `split_repeat.py` measures what a follow-up costs on one node, depending
on where the cache is:

| Where the cache is | What the follow-up pays |
| --- | --- |
| Still in the node's slot | Question + answer |
| In a file on this node | Load the file, then question + answer |
| In a file on another node | Copy and load the file, then question + answer |
| Nowhere | The whole prompt + answer |

This tells the router where to send a follow-up: back to the same node, or to a faster one that fetches the cache.

## What we know so far

- **The split works across CPU types.** On Nov 27, c7i -> m8g succeeded for all 21 requests, with no prompt
  recomputed and no image or audio encoded twice.
- **Moving the cache is cheap.** Copies took about 0.5-1.2 s and loading about 0.01 s.
- **The gain is small on idle nodes.** c7i -> m8g saved about 3 s against the c7i alone, and still lost to the
  c7a alone.
- **The c7a pairs are not measured.** All 42 requests failed with HTTP 501 because its server was started without
  slot saving. Rerun them.
- **Follow-ups are not measured yet.**

## Limits

- Measured one request at a time on idle nodes, so it shows what a split costs, not how it behaves under load.
- The router does not use splits yet; the policy is still to be written.
