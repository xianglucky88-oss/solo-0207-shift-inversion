from .pivot import pivot

def inverse(matrix, tolerance):
    n = len(matrix)
    augmented = [list(row) + [float(i == j) for j in range(n)] for i, row in enumerate(matrix)]
    for column in range(n):
        scale = pivot(augmented, column, tolerance)
        current = [value / scale for value in augmented[column]]
        augmented[column] = current
        for i in range(n):
            if i == column:
                continue
            weight = augmented[i][column]
            if weight:
                augmented[i] = [a - weight * b for a, b in zip(augmented[i], current, strict=True)]
    return tuple(tuple(row[n:]) for row in augmented)
