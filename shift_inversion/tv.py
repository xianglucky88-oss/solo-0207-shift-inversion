from math import fsum

def total_variation(first, second):
    return 0.5 * fsum(abs(a - b) for a, b in zip(first, second, strict=True))
