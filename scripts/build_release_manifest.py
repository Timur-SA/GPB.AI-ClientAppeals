"""Build or verify the pinned S5-02 release manifest.

Usage:
    PYTHONPATH=. python -m scripts.build_release_manifest
    PYTHONPATH=. python -m scripts.build_release_manifest --check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pipeline.release_manifest import (
    MANIFEST_PATH,
    ManifestMismatch,
    build_release_manifest,
    verify_release_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MANIFEST_PATH)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the checked-in manifest instead of rewriting it",
    )
    args = parser.parse_args()
    try:
        if args.check:
            verify_release_manifest(path=args.output)
            print(f"Release manifest matches code and data: {args.output}")
            return 0
        manifest = build_release_manifest()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    except ManifestMismatch as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
