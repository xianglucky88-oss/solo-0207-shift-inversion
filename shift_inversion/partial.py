from dataclasses import dataclass
from .labels import Labels

@dataclass(frozen=True, slots=True)
class Partial:
    shard: str
    labels: Labels
    confusion: tuple[tuple[int, ...], ...]
    target: tuple[int, ...]

    def __post_init__(self):
        width = len(self.labels.values)
        if not self.shard or len(self.confusion) != width or len(self.target) != width:
            raise ValueError('invalid shard shape or ID')
        if any(len(row) != width for row in self.confusion):
            raise ValueError('invalid confusion matrix shape')
        if any(type(x) is not int or x < 0 for row in (*self.confusion, self.target) for x in row):
            raise ValueError('partial counts must be nonnegative integers')
        object.__setattr__(self, 'confusion', tuple(tuple(row) for row in self.confusion))
        object.__setattr__(self, 'target', tuple(self.target))
