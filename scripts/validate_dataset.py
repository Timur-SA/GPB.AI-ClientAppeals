"""Check the complete organizer dataset: python -m scripts.validate_dataset."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.evaluation.integrity import validate_dataset

if __name__ == "__main__":
    try:
        print(validate_dataset())
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from error
