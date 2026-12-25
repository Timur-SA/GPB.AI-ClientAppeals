import os

CONFIDENCE_THRESHOLD = max(0.5, float(os.environ.get("CLASSIFIER_CONFIDENCE_THRESHOLD", "0.5")))
