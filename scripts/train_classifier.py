import argparse
from pathlib import Path

import pandas as pd
from pipeline.classification.model import save_artifact, train_classifier

DEFAULT_SOURCES = (
    Path("data/template_train_unique.csv"),
    Path("data/synthetic_train.csv"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and persist the request classifier.")
    parser.add_argument(
        "--data",
        nargs="+",
        type=Path,
        default=list(DEFAULT_SOURCES),
        help="CSV files with text and label columns",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/classifier.pkl"),
        help="artifact destination",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frames = [pd.read_csv(path, encoding="utf-8-sig") for path in args.data]
    frame = pd.concat(frames, ignore_index=True)
    artifact = train_classifier(frame)
    save_artifact(artifact, args.out)
    print(f"trained on {artifact.trained_rows} rows -> {args.out}")


if __name__ == "__main__":
    main()
