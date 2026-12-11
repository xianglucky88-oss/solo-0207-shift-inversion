from .posterior import adjust

def adjust_batch(result, predictions):
    outcomes = {}
    for sample, probs in predictions:
        if not sample or sample in outcomes:
            raise ValueError('sample IDs must be unique and nonempty')
        outcomes[sample] = adjust(result, probs)
    return outcomes
