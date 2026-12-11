from .calibration import confusion_counts
from .partial import Partial
from .predictions import prediction_counts

def collect(shard, labels, calibration=(), predictions=()):
    return Partial(shard, labels, confusion_counts(labels, calibration), prediction_counts(labels, predictions))
