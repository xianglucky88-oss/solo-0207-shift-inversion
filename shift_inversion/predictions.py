from .counts import count_value

def prediction_counts(labels, records):
    indices = labels.order()
    totals = [0] * len(indices)
    for record in records:
        try:
            i = indices[record.prediction]
        except KeyError as error:
            raise ValueError(f'unknown class: {error.args[0]!r}') from error
        totals[i] += count_value(record.count)
    return tuple(totals)
