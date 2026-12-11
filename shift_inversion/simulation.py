from bisect import bisect_right
from itertools import accumulate
from math import isfinite
from random import Random

def draw(labels, probabilities, n, seed):
    if len(probabilities) != len(labels.values) or n < 0 or any(not isfinite(p) or p < 0 for p in probabilities):
        raise ValueError('invalid simulation inputs')
    cuts = tuple(accumulate(probabilities))
    if abs(cuts[-1] - 1) > 1e-8:
        raise ValueError('probabilities must sum to one')
    random = Random(seed)
    return tuple(labels.values[bisect_right(cuts, random.random() * cuts[-1])] for _ in range(n))
