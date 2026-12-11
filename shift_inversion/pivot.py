class SingularSystem(ValueError):
    pass

def pivot(rows, column, tolerance):
    selected = max(range(column, len(rows)), key=lambda i: abs(rows[i][column]))
    if abs(rows[selected][column]) <= tolerance:
        raise SingularSystem('conditional matrix is rank deficient')
    rows[column], rows[selected] = rows[selected], rows[column]
    return rows[column][column]
