from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True, slots=True)
class Policy:
    pivot_tolerance: float = 1e-12
    probability_tolerance: float = 1e-8
    residual_tolerance: float = 1e-8
    condition_limit: float = 1e8

    def __post_init__(self):
        for limit in (self.pivot_tolerance, self.probability_tolerance, self.residual_tolerance):
            if not isfinite(limit) or not 0 < limit < 1:
                raise ValueError('invalid estimate tolerance')
        if not isfinite(self.condition_limit) or self.condition_limit < 1:
            raise ValueError('invalid condition limit')
