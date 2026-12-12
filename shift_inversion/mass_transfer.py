from math import fsum, inf

from .matvec import apply


def move(prior, donor, receiver, fraction):
    shifted = list(prior)
    transfer = shifted[donor] * fraction
    shifted[donor] -= transfer
    shifted[receiver] += transfer
    return tuple(shifted)


def best_transfer(prior, donor, receiver, operator, observed, current):
    """Minimize cross-entropy over the feasible donor-to-receiver segment."""
    endpoint = move(prior, donor, receiver, 1.0)
    full = apply(operator, endpoint)
    changes = [row[receiver] - row[donor] for row in operator]
    active = tuple((y, start, stop, delta)
                   for y, start, stop, delta in zip(observed, current, full, changes, strict=True) if y)

    def slope(fraction):
        terms = []
        for count, start, stop, change in active:
            mass = (1 - fraction) * start + fraction * stop
            if not mass:
                return inf
            terms.append(-change * (count / mass))
        return fsum(terms)

    if slope(1.0) <= 0.0:
        return endpoint
    low, high = 0.0, 1.0
    for _ in range(56):
        mid = (low + high) / 2
        if mid == low or mid == high:
            break
        if slope(mid) < 0:
            low = mid
        else:
            high = mid
    return move(prior, donor, receiver, (low + high) / 2)
