"""Resident KV inventory of the prefix policies (`stage-prefix`, `stage-both`): who holds each (node, slot) and
which completed prompt it verifiably retains. No lock of its own: StageRouter calls it under its lock."""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class SlotInventory:
    """Owner, generation and retained prompt of every (node, slot)."""

    def __init__(self, slots: dict[str, int]):
        # every slot starts invalid: its KV content is unknown until a tracked request completes on it
        self.slots = {(node, k): {"owner": None, "generation": 0, "valid": False, "prompt_hash": None,
                                  "positions": 0, "run": None, "turn_id": None, "keep_until": 0.0}
                      for node, count in slots.items() for k in range(count)}

    def free(self, node: str) -> list[int]:
        """Slots of node with no owner."""
        return sorted(k for (n, k), s in self.slots.items() if n == node and s["owner"] is None)

    def cached(self, node: str, slot: int, parent_hash: str | None, total: float | None, out: float,
               n_ctx: int) -> int:
        """Positions a follow-up can reuse from its parent's prompt retained on a free slot; 0 if unsure."""
        s = self.slots.get((node, slot))
        if s is None or s["owner"] is not None or not s["valid"] or parent_hash is None:
            return 0
        if s["prompt_hash"] != parent_hash:
            return 0
        if not total or max(total, s["positions"]) + out >= n_ctx:
            return 0
        return int(min(s["positions"], total - 1))   # the server recomputes at least the last position

    def reserve(self, node: str, slot: int, owner) -> int:
        """Give a free slot to owner; returns the slot's new generation."""
        s = self.slots[(node, slot)]
        if s["owner"] is not None:
            raise ValueError(f"slot {node}/{slot} is held by request {s['owner']}")
        s.update(owner=owner, generation=s["generation"] + 1, valid=False, prompt_hash=None, positions=0,
                 run=None, turn_id=None, keep_until=0.0)
        return s["generation"]

    def kept(self, node: str, slot: int, now: float) -> dict | None:
        """The slot's state if it is free and retains a dialogue prompt whose next turn may still come."""
        s = self.slots[(node, slot)]
        return s if s["owner"] is None and s["valid"] and s["keep_until"] > now else None

    def complete(self, node: str, slot: int, owner, generation: int, prompt_hash: str | None = None,
                 positions: float | None = None, run: str | None = None, turn_id: int | None = None,
                 keep_until: float = 0.0) -> None:
        """Release owner's slot; it retains prompt_hash's positions only when both are known, kept until keep_until."""
        s = self.slots[(node, slot)]
        if s["owner"] != owner or s["generation"] != generation:
            logger.warning("SLOT_STALE node=%s slot=%s owner=%s generation=%s holder=%s current=%s",
                           node, slot, owner, generation, s["owner"], s["generation"])
            return
        valid = prompt_hash is not None and (positions or 0) > 0
        s.update(owner=None, valid=valid, prompt_hash=prompt_hash if valid else None,
                 positions=int(positions) if valid else 0, run=run if valid else None,
                 turn_id=turn_id if valid else None, keep_until=keep_until if valid else 0.0)
