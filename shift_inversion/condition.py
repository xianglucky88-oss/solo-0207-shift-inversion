from math import fsum

def infinity_norm(matrix):
    return max(fsum(abs(x) for x in row) for row in matrix)

def condition_number(matrix, inverse):
    return infinity_norm(matrix) * infinity_norm(inverse)
