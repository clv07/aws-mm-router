"""Requests from the frozen macrobenchmark catalog (dataset/catalog/catalog.jsonl, see catalog.py).

CatalogDataset(workload, split) has the same interface as the other loaders: messages(size, start)
returns row `start` of the (class `size`, split) pool, e.g. CatalogDataset('sharegpt', 'trace')
.messages('m', 17). macro_profile.py profiles from split 'profile'; macro_run.py replays split 'trace'.
An index past the end of a pool is an error (never wraps). Images are read and base64-encoded at
request time, like COCODataset.
"""
from __future__ import annotations

import base64
from functools import lru_cache
import json
import mimetypes
from pathlib import Path

import macro_config as C


@lru_cache(maxsize=1)
def _rows():
    if not C.CATALOG_FILE.exists():
        raise FileNotFoundError(f"{C.CATALOG_FILE} missing: run `python src/catalog.py build`")
    return tuple(json.loads(line) for line in C.CATALOG_FILE.read_text(encoding="utf-8").split("\n") if line)


def data_url(path) -> str:
    path = Path(path)
    mime = mimetypes.guess_type(path)[0] or "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def with_images(messages):
    """Catalog messages with image paths replaced by data URLs (loader format for benchmark.messages_for)."""
    out = []
    for m in messages:
        if isinstance(m["content"], str):
            out.append(dict(m))
            continue
        out.append({"role": m["role"], "content": [
            {"type": "image", "image": data_url(c["path"])} if c["type"] == "image" else dict(c)
            for c in m["content"]]})
    return out


def to_openai(messages):
    """Catalog messages in the OpenAI chat format llama-server takes (as benchmark.messages_for)."""
    out = []
    for m in with_images(messages):
        if isinstance(m["content"], str):
            out.append(m)
            continue
        out.append({"role": m["role"], "content": [
            {"type": "image_url", "image_url": {"url": c["image"]}} if c["type"] == "image"
            else {"type": "text", "text": c["text"]} for c in m["content"]]})
    return out


def blocks(n_trace: int) -> list[tuple[int, int]]:
    """[(start, end)] trace-pool index ranges of the evaluation seeds (index 0 = warm-up)."""
    size = (n_trace - 1) // C.SEED_BLOCKS
    return [(1 + i * size, 1 + (i + 1) * size) for i in range(C.SEED_BLOCKS)]


def seed_block(seed: int, allow_reuse: bool = False) -> int:
    """Block number (0-based) of an evaluation seed; seeds past SEED_BLOCKS wrap only with allow_reuse."""
    if not 1 <= seed <= C.SEED_BLOCKS and not allow_reuse:
        raise SystemExit(f"seed {seed}: the catalog has {C.SEED_BLOCKS} disjoint seed blocks (seeds 1-"
                         f"{C.SEED_BLOCKS}); pass --allow-reuse to reuse a block (recorded in the trace)")
    return (seed - 1) % C.SEED_BLOCKS


class CatalogDataset:
    def __init__(self, workload: str, split: str = "trace"):
        if split not in ("profile", "trace"):
            raise ValueError("split must be 'profile' or 'trace'")
        self.workload, self.split = workload, split
        self.pools = {}
        for r in _rows():
            if r["workload"] == workload and r["split"] == split:
                self.pools.setdefault(r["cls"], []).append(r)
        if not self.pools:
            raise ValueError(f"catalog has no {workload!r} requests in split {split!r}")
        for cls, pool in self.pools.items():
            pool.sort(key=lambda r: r["index"])
            if [r["index"] for r in pool] != list(range(len(pool))):
                raise ValueError(f"catalog {workload}/{cls}/{split}: indices are not 0..{len(pool) - 1}")

    def row(self, size, start: int) -> dict:
        pool = self.pools.get(str(size))
        if pool is None:
            raise ValueError(f"no class {size!r} for {self.workload}: {sorted(self.pools)}")
        if not 0 <= start < len(pool):
            raise IndexError(f"{self.workload}/{size}/{self.split}: index {start} outside 0..{len(pool) - 1}")
        return pool[start]

    def cid(self, size, start: int) -> str:
        return self.row(size, start)["cid"]

    def messages(self, size, start: int = 0) -> list[dict]:
        return with_images(self.row(size, start)["messages"])

    def __len__(self):
        return sum(len(p) for p in self.pools.values())
