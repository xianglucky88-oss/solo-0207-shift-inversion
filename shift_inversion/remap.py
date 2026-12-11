def remap(partial, labels):
    source = partial.labels.order()
    if source.keys() != labels.order().keys():
        raise ValueError('shards disagree on label vocabulary')
    indices = tuple(source[name] for name in labels.values)
    return (
        tuple(tuple(partial.confusion[i][j] for j in indices) for i in indices),
        tuple(partial.target[i] for i in indices),
    )
