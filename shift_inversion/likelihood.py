from dataclasses import dataclass
from math import fsum, isfinite, log

from .condition import assess_operator
from .labels import Labels
from .mass_transfer import best_transfer
from .matvec import apply
from .mixture import prepare_mixture
from .policy import Policy


@dataclass(frozen=True, slots=True)
class LikelihoodFit:
    status: str
    labels: Labels
    source: tuple[float, ...] | None = None
    target: tuple[float, ...] | None = None
    predicted_target: tuple[float, ...] | None = None
    fitted_predictions: tuple[float, ...] | None = None
    cross_entropy: float | None = None
    duality_gap: float | None = None
    iterations: int = 0


def _scores(columns, observed, mixture):
    return tuple(fsum(y * (coefficient / p)
                      for coefficient, y, p in zip(column, observed, mixture, strict=True) if y)
                 for column in columns)


def _solve(operator, observed, prior, tolerance, max_steps):
    columns = tuple(zip(*operator, strict=True))
    classes = range(len(prior))
    for step in range(max_steps + 1):
        mixture = apply(operator, prior)
        scores = _scores(columns, observed, mixture)
        receiver = max(classes, key=scores.__getitem__)
        gap = max(0.0, fsum(weight * (scores[receiver] - score)
                            for weight, score in zip(prior, scores, strict=True)))
        if gap <= tolerance or step == max_steps:
            status = 'ok' if gap <= tolerance else 'iteration-limit'
            break
        donor = min((i for i in classes if prior[i]), key=scores.__getitem__)
        updated = best_transfer(prior, donor, receiver, operator, observed, mixture)
        if updated == prior or any(y and not p for y, p in zip(observed, apply(operator, updated), strict=True)):
            status = 'stalled'
            break
        prior = updated
    entropy = -fsum(y * log(p) for y, p in zip(observed, mixture, strict=True) if y)
    return status, prior, mixture, entropy, gap, step


def fit_likelihood(evidence, *, tolerance=1e-9, max_steps=1000, policy=Policy()):
    """Fit a multinomial target prior and certify it with a simplex duality gap."""
    if not isfinite(tolerance) or not 0 < tolerance < 1:
        raise ValueError('duality tolerance must be in (0, 1)')
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError('max_steps must be a nonnegative integer')
    problem = prepare_mixture(evidence)
    labels = evidence.labels
    if problem is None:
        return LikelihoodFit('insufficient-evidence', labels)
    operator, source, observed = problem
    if any(y and not any(row) for y, row in zip(observed, operator, strict=True)):
        return LikelihoodFit('unsupported-predictions', labels, source, predicted_target=observed)
    status, _, _ = assess_operator(operator, policy)
    if status != 'ok':
        return LikelihoodFit(status, labels, source, predicted_target=observed)
    status, target, model, entropy, gap, steps = _solve(operator, observed, source, tolerance, max_steps)
    return LikelihoodFit(status, labels, source, target, observed, model, entropy, gap, steps)
