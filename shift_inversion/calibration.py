from .counts import count_value

def confusion_counts(labels, records):
    indices = labels.order()
    cells = [[0] * len(indices) for _ in indices]
    for record in records:
        try:
            i, j = indices[record.prediction], indices[record.label]
        except KeyError as error:
            raise ValueError(f'unknown class: {error.args[0]!r}') from error
        cells[i][j] += count_value(record.count)
    return tuple(tuple(row) for row in cells)
