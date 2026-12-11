def prior_ratios(result):
    if result.status != 'ok':
        raise ValueError('a successful estimate is required')
    return tuple(q / p for q, p in zip(result.target, result.source, strict=True))
