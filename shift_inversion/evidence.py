from dataclasses import dataclass
from .labels import Labels

@dataclass(frozen=True, slots=True)
class Evidence:
    labels: Labels
    confusion: tuple[tuple[int, ...], ...]
    target: tuple[int, ...]
    shard_count: int
