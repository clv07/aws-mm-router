"""Per-slot resident prefix state. The stage router serializes accesses under its lock."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Evidence:
    session_id: str
    token_hash: str
    media_hashes: tuple[str, ...]
    prefix_positions: int
    full_positions: int

    def __post_init__(self):
        if not self.session_id or not self.token_hash or not 0 < self.prefix_positions < self.full_positions:
            raise ValueError("Invalid verified prefix evidence")

    @property
    def signature(self):
        return self.session_id, self.token_hash, self.media_hashes, self.prefix_positions


@dataclass
class ResidentSlot:
    owner: int | None = None
    generation: int = 0
    retained: Evidence | None = None
    server_task_id: int | None = None

    def matches_server(self, snapshot):
        return self.server_task_id is not None and self.server_task_id == resident_task(
            snapshot, self.retained.prefix_positions,
        )


    def cached(self, evidence):
        if (self.owner is None and self.retained is not None and evidence is not None
                and self.retained.signature == evidence.signature):
            return evidence.prefix_positions
        return 0

    def reserve(self, owner):
        if self.owner is not None:
            raise RuntimeError("Resident slot is busy")
        self.owner = owner
        self.retained = None
        self.server_task_id = None
        self.generation += 1
        return self.generation

    def finish(self, owner, generation, retained, server_task_id=None):
        if self.owner != owner or self.generation != generation:
            return False
        self.owner = None
        self.retained = retained
        self.server_task_id = server_task_id
        return True


class ResidentSlots(dict):
    def __init__(self, nodes):
        super().__init__(((node, slot), ResidentSlot())
                         for node, count in nodes.items() for slot in range(count))

    def invalidate(self, node):
        for (name, _), state in self.items():
            if name == node:
                state.retained = None
                state.server_task_id = None


def resident_task(snapshot, positions):
    task = snapshot.get("id_task")
    count = snapshot.get("n_prompt_tokens")
    if (snapshot.get("is_processing") is False and type(task) is int
            and type(count) is int and count >= positions):
        return task
    return None


def observed_cached(telemetry):
    """Read compatible final counters. Unknown or inconsistent counts stay unknown."""
    full = telemetry.get("usage_prompt_tokens")
    processed = telemetry.get("processed_prompt_tokens")
    cached = telemetry.get("server_cached_tokens")
    if (telemetry.get("truncated") is False
            and all(type(n) is int for n in (full, processed, cached))
            and 0 <= cached < full and processed == full - cached):
        return cached
    return None


def confirmed_prefix(evidence, slot, telemetry):
    if (evidence is not None
            and telemetry.get("actual_slot_id") == slot
            and telemetry.get("usage_prompt_tokens") == evidence.full_positions
            and observed_cached(telemetry) is not None
            and type(telemetry.get("retained_tokens")) is int
            and telemetry["retained_tokens"] >= evidence.full_positions):
        return evidence
    return None


def completion_body(body, slot, cache_prompt):
    """Keep the workload body intact across policies."""
    return {**body, "id_slot": slot, "cache_prompt": cache_prompt, "verbose": True}
