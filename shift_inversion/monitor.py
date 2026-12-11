from dataclasses import dataclass
from .coverage import Coverage, coverage
from .fit import estimate
from .merge import merge
from .policy import Policy
from .report import Estimate
from .tv import total_variation

@dataclass(frozen=True, slots=True)
class Window:
    coverage: Coverage
    estimate: Estimate
    prior_distance: float | None

def inspect(labels, partials, policy=Policy()):
    evidence = merge(labels, partials)
    report = estimate(evidence, policy)
    distance = total_variation(report.source, report.target) if report.status == 'ok' else None
    return Window(coverage(evidence), report, distance)
