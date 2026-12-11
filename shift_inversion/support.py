def missing_labels(evidence):
    totals = (sum(column) for column in zip(*evidence.confusion, strict=True))
    return tuple(label for label, count in zip(evidence.labels.values, totals, strict=True) if count == 0)
