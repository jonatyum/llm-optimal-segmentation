from dataclasses import dataclass, field


@dataclass
class Segment:
    index: int
    sentences: list[str]
    text: str
    token_count: int
    start: int = -1
    end: int = -1


@dataclass
class SegmentationResult:
    segments: list[Segment]
    total_cost: float
    num_segments: int
    cost_breakdown: dict[str, float] = field(default_factory=dict)
