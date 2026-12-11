from math import fsum, isfinite
from .ratio import prior_ratios

def adjust(result, probabilities):
    values = tuple(probabilities)
    if len(values) != len(result.labels.values) or any(not isfinite(p) or p < 0 for p in values):
        raise ValueError('invalid source posterior')
    if abs(fsum(values) - 1.0) > 1e-8:
        raise ValueError('source posterior must sum to one')
    weights = tuple(p * w for p, w in zip(values, prior_ratios(result), strict=True))
    mass = fsum(weights)
    if not mass:
        raise ValueError('target posterior has zero supported mass')
    return tuple(w / mass for w in weights)
