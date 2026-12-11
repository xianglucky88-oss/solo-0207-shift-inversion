from .normalize import normalize

def conditional_matrix(counts):
    columns = tuple(zip(*counts, strict=True))
    if any(sum(col) == 0 for col in columns):
        return None
    return tuple(zip(*(normalize(col) for col in columns), strict=True))

def source_prior(counts):
    return normalize(tuple(sum(col) for col in zip(*counts, strict=True)))
