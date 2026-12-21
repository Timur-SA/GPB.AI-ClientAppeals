import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.classification.model import save_artifact, train_classifier
from pipeline.evaluation import load_holdout_split, load_synthetic_train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and persist the request classifier.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/classifier.pkl"),
        help="artifact destination",
    )
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="train on every text copy instead of deduplicated templates",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split = load_holdout_split()
    synthetic = load_synthetic_train()
    artifact = train_classifier(
        split.train,
        synthetic,
        dedupe=not args.keep_duplicates,
    )
    save_artifact(artifact, args.out)
    print(
        f"trained on {artifact.trained_rows} templates "
        f"(models: {artifact.model_names}) -> {args.out}"
    )


if __name__ == "__main__":
    main()
