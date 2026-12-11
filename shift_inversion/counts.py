def count_value(value):
    if type(value) is not int or value <= 0:
        raise ValueError('observed counts must be positive integers')
    return value

def add_counts(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))
