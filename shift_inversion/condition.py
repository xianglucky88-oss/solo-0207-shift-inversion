from math import fsum

from .factor import inverse
from .pivot import SingularSystem

def infinity_norm(matrix):
    return max(fsum(abs(x) for x in row) for row in matrix)

def condition_number(matrix, inverse):
    return infinity_norm(matrix) * infinity_norm(inverse)


def assess_operator(operator, policy):
    """Factor the operator and record whether the inverse is usable."""
    try:
        factor = inverse(operator, policy.pivot_tolerance)
    except SingularSystem:
        return 'unidentifiable', None, None
    condition = condition_number(operator, factor)
    if condition > policy.condition_limit:
        return 'ill-conditioned', None, condition
    return 'ok', factor, condition
