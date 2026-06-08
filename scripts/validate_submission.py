from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from facegen.validation import format_validation_report, validate_submission


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a DGM face generation submission folder or zip.")
    parser.add_argument("--input", required=True, type=Path, help="Submission image folder or zip file.")
    parser.add_argument("--expected-count", default=1000, type=int, help="Required number of images.")
    parser.add_argument("--min-resolution", default=64, type=int, help="Minimum width and height.")
    parser.add_argument("--recommended-resolution", default=256, type=int, help="Recommended square resolution.")
    parser.add_argument("--max-zip-mb", default=200, type=int, help="Maximum zip size in MB.")
    parser.add_argument("--allow-metadata", action="store_true", help="Allow metadata.json in the input.")
    parser.add_argument(
        "--strict-images-only",
        action="store_true",
        help="Fail on metadata.json for folder validation. Zip validation is strict by default.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = args.input
    allow_metadata = args.allow_metadata or (input_path.is_dir() and not args.strict_images_only)
    result = validate_submission(
        input_path,
        expected_count=args.expected_count,
        min_resolution=args.min_resolution,
        recommended_resolution=args.recommended_resolution,
        max_zip_mb=args.max_zip_mb,
        allow_metadata_json=allow_metadata,
    )
    print(format_validation_report(result))
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
