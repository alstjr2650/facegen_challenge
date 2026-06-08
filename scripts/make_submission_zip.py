from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from facegen.validation import format_validation_report, validate_submission
from facegen.zip_utils import create_flat_submission_zip


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a flat leaderboard submission zip.")
    parser.add_argument("--input", default=Path("outputs/final_fastgan_submission_images"), type=Path, help="Folder with generated images.")
    parser.add_argument("--output", default=Path("outputs/final_submission_fastgan.zip"), type=Path, help="Output zip path.")
    parser.add_argument("--include-metadata", action="store_true", help="Include metadata.json in the zip.")
    parser.add_argument("--expected-count", default=1000, type=int, help="Required number of images.")
    parser.add_argument("--recommended-resolution", default=256, type=int, help="Recommended square resolution.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    folder_result = validate_submission(
        args.input,
        expected_count=args.expected_count,
        recommended_resolution=args.recommended_resolution,
        allow_metadata_json=True,
    )
    if not folder_result.passed:
        print("Folder validation failed; zip was not created.")
        print(format_validation_report(folder_result))
        return 1

    output = create_flat_submission_zip(args.input, args.output, include_metadata=args.include_metadata)
    zip_result = validate_submission(
        output,
        expected_count=args.expected_count,
        recommended_resolution=args.recommended_resolution,
        allow_metadata_json=args.include_metadata,
    )
    print(format_validation_report(zip_result))
    if not zip_result.passed:
        print("ERROR: Created zip did not pass validation.", file=sys.stderr)
        return 1

    size_mb = output.stat().st_size / (1024 * 1024)
    print(f"Submission zip created: {output}")
    print(f"Final zip size: {size_mb:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
