from .condition import assess_operator
from .matvec import apply
from .mixture import prepare_mixture
from .policy import Policy
from .report import Estimate
from .residual import mismatch
from .simplex import require_probability

def estimate(evidence, policy=Policy()):
    labels = evidence.labels
    problem = prepare_mixture(evidence)
    if problem is None:
        return Estimate('insufficient-evidence', labels)
    operator, source, predicted = problem
    status, factor, condition = assess_operator(operator, policy)
    if status != 'ok':
        return Estimate(status, labels, source, predicted_target=predicted, condition=condition)
    candidate = require_probability(apply(factor, predicted), policy.probability_tolerance)
    if candidate is None:
        return Estimate('incompatible-observations', labels, source, predicted_target=predicted, condition=condition)
    error = mismatch(operator, candidate, predicted)
    if error > policy.residual_tolerance:
        return Estimate('incompatible-observations', labels, source, predicted_target=predicted, condition=condition, residual=error)
    return Estimate('ok', labels, source, candidate, predicted, condition, error)
