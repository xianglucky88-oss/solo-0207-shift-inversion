from dataclasses import dataclass
from .labels import Labels

@dataclass(frozen=True, slots=True)
class Estimate:
    status: str
    labels: Labels
    source: tuple[float, ...] | None = None
    target: tuple[float, ...] | None = None
    predicted_target: tuple[float, ...] | None = None
    condition: float | None = None
    residual: float | None = None
