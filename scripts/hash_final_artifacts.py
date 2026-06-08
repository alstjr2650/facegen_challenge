from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from facegen.image_utils import sha256_file
from facegen.io_utils import utc_timestamp, write_json


MAX_MODEL_BYTES = 5 * 1024 * 1024 * 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hash final FastGAN reproducibility artifacts.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", default=Path("configs/fastgan_128.yaml"), type=Path)
    parser.add_argument("--metadata", default=Path("outputs/final_fastgan_submission_images/metadata.json"), type=Path)
    parser.add_argument("--submission-zip", default=Path("outputs/final_submission_fastgan.zip"), type=Path)
    parser.add_argument("--generation-script", default=Path("scripts/generate_final_fastgan_submission.py"), type=Path)
    parser.add_argument("--output", default=Path("outputs/final_selected_model/artifact_hashes.json"), type=Path)
    return parser.parse_args()


def _hash_entry(path: Path, required: bool = True) -> dict[str, object]:
    resolved = path.resolve()
    if not resolved.exists():
        if required:
            raise FileNotFoundError(f"Required artifact does not exist: {path}")
        return {"path": str(path), "exists": False}
    if not resolved.is_file():
        raise RuntimeError(f"Artifact must be a file: {path}")
    return {
        "path": str(resolved),
        "exists": True,
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def main() -> int:
    args = parse_args()
    try:
        checkpoint = _hash_entry(args.checkpoint)
        if int(checkpoint["size_bytes"]) >= MAX_MODEL_BYTES:
            raise RuntimeError("Final checkpoint is 5 GB or larger; competition limit requires weights below 5 GB.")
        hashes = {
            "timestamp_utc": utc_timestamp(),
            "model": "fastgan",
            "max_model_bytes": MAX_MODEL_BYTES,
            "checkpoint_under_5gb": True,
            "artifacts": {
                "checkpoint": checkpoint,
                "config": _hash_entry(args.config),
                "metadata": _hash_entry(args.metadata),
                "submission_zip": _hash_entry(args.submission_zip),
                "generation_script": _hash_entry(args.generation_script),
            },
        }
        write_json(args.output, hashes)
        print(f"Artifact hashes written: {args.output.resolve()}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
