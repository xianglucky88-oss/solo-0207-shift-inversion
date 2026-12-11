from math import fsum

def require_probability(candidate, tolerance):
    if min(candidate) < -tolerance or abs(fsum(candidate) - 1.0) > tolerance:
        return None
    clipped = tuple(max(0.0, p) for p in candidate)
    total = fsum(clipped)
    return tuple(p / total for p in clipped)
