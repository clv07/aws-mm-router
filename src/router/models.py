from dataclasses import dataclass, field
from typing import Optional

from .prefix import Evidence


@dataclass(eq=False)
class Request:
    id: int
    run: str
    modality: str
    prompt_tokens: float
    arrival: float
    deadline: float
    prefix_by_node: dict[str, Evidence] = field(default_factory=dict)
    warm_prompt_by_node: dict[str, float] = field(default_factory=dict)


@dataclass
class StagePrediction:
    encoding_s: float
    prefill_s: float
    decode_s: float

    @property
    def total_s(self) -> float:
        return (
            self.encoding_s
            + self.prefill_s
            + self.decode_s
        )


@dataclass
class Decision:
    action: str
    request_id: Optional[int] = None
    node: Optional[str] = None
