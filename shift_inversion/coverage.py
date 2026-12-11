from dataclasses import dataclass
from .support import missing_labels

@dataclass(frozen=True, slots=True)
class Coverage:
    source_count: int
    target_count: int
    missing_source: tuple[str, ...]

def coverage(evidence):
    return Coverage(sum(map(sum, evidence.confusion)), sum(evidence.target), missing_labels(evidence))
