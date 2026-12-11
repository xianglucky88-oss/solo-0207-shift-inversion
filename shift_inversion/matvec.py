from math import fsum

def apply(matrix, vector):
    return tuple(fsum(x * y for x, y in zip(row, vector, strict=True)) for row in matrix)
