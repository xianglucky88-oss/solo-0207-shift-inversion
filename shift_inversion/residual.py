from .matvec import apply

def mismatch(matrix, estimate, target):
    predicted = apply(matrix, estimate)
    return max(abs(a - b) for a, b in zip(predicted, target, strict=True))
