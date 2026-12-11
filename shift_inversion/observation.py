from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class Labeled:
    label: str
    prediction: str
    count: int = 1

@dataclass(frozen=True, slots=True)
class Unlabeled:
    prediction: str
    count: int = 1
