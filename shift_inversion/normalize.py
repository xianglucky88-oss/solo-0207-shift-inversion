def normalize(counts):
    total = sum(counts)
    if total <= 0:
        raise ValueError('cannot normalize empty counts')
    return tuple(value / total for value in counts)
