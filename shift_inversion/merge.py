from .counts import add_counts
from .evidence import Evidence
from .remap import remap

def merge(labels, partials):
    zeros = (0,) * len(labels.values)
    target, matrix, keys = zeros, (zeros,) * len(zeros), set()
    for partial in partials:
        if partial.shard in keys:
            raise ValueError(f'duplicate shard ID: {partial.shard}')
        keys.add(partial.shard)
        confusion, predictions = remap(partial, labels)
        matrix = tuple(add_counts(a, b) for a, b in zip(matrix, confusion, strict=True))
        target = add_counts(target, predictions)
    return Evidence(labels, matrix, target, len(keys))
