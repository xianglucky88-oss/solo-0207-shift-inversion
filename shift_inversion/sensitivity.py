from dataclasses import dataclass
from .fit import estimate
from .merge import merge
from .policy import Policy
from .tv import total_variation

@dataclass(frozen=True, slots=True)
class Influence:
    shard: str
    status: str
    prior_distance: float | None

def leave_one_out(labels, partials, policy=Policy()):
    rows = tuple(partials)
    overall = estimate(merge(labels, rows), policy)
    result = []
    for i, partial in enumerate(rows):
        omitted = estimate(merge(labels, rows[:i] + rows[i+1:]), policy)
        delta = total_variation(overall.target, omitted.target) if overall.status == omitted.status == 'ok' else None
        result.append(Influence(partial.shard, omitted.status, delta))
    return tuple(result)
