from .condition import condition_number
from .factor import inverse
from .matvec import apply
from .mixture import conditional_matrix, source_prior
from .normalize import normalize
from .pivot import SingularSystem
from .policy import Policy
from .report import Estimate
from .residual import mismatch
from .simplex import require_probability

def estimate(evidence, policy=Policy()):
    labels = evidence.labels
    operator = conditional_matrix(evidence.confusion)
    if operator is None or not any(evidence.target):
        return Estimate('insufficient-evidence', labels)
    source = source_prior(evidence.confusion)
    predicted = normalize(evidence.target)
    try:
        factor = inverse(operator, policy.pivot_tolerance)
    except SingularSystem:
        return Estimate('unidentifiable', labels, source, predicted_target=predicted)
    condition = condition_number(operator, factor)
    if condition > policy.condition_limit:
        return Estimate('ill-conditioned', labels, source, predicted_target=predicted, condition=condition)
    candidate = require_probability(apply(factor, predicted), policy.probability_tolerance)
    if candidate is None:
        return Estimate('incompatible-observations', labels, source, predicted_target=predicted, condition=condition)
    error = mismatch(operator, candidate, predicted)
    if error > policy.residual_tolerance:
        return Estimate('incompatible-observations', labels, source, predicted_target=predicted, condition=condition, residual=error)
    return Estimate('ok', labels, source, candidate, predicted, condition, error)
