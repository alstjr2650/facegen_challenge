from __future__ import annotations

import argparse
import filecmp
import shutil
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from facegen.fastgan_generation import generate_images_by_index, load_fastgan_generator, save_image_tensor
from facegen.io_utils import read_json, utc_timestamp, write_json
from facegen.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify final FastGAN reproducibility on the first N images.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--metadata", default=Path("outputs/final_fastgan_submission_images/metadata.json"), type=Path)
    parser.add_argument("--reference-dir", default=Path("outputs/final_fastgan_submission_images"), type=Path)
    parser.add_argument("--tmp-outdir", default=Path("outputs/repro_check_fastgan"), type=Path)
    parser.add_argument("--num-check", default=16, type=int)
    parser.add_argument("--full", action="store_true", help="Check all generated images recorded in metadata.")
    return parser.parse_args()


def _pixel_equal(left: Path, right: Path) -> bool:
    import numpy as np
    from PIL import Image

    with Image.open(left) as left_img, Image.open(right) as right_img:
        left_arr = np.asarray(left_img.convert("RGB"))
        right_arr = np.asarray(right_img.convert("RGB"))
    return left_arr.shape == right_arr.shape and bool(np.array_equal(left_arr, right_arr))


def _prepare_tmp(path: Path) -> None:
    path = path.resolve()
    if path.exists():
        try:
            path.relative_to(PROJECT_ROOT.resolve())
        except ValueError as exc:
            raise RuntimeError(f"Refusing to overwrite outside the project directory: {path}") from exc
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _save_image_with_resolution(image, output_path: Path, resolution: int) -> None:
    if image.shape[-1] == resolution and image.shape[-2] == resolution:
        save_image_tensor(image, output_path)
        return
    import torch
    from PIL import Image

    array = ((image.clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 0).numpy()
    Image.fromarray(array, "RGB").resize((resolution, resolution), Image.Resampling.LANCZOS).save(output_path)


def main() -> int:
    args = parse_args()
    if not args.checkpoint.exists():
        print(f"ERROR: checkpoint does not exist: {args.checkpoint}", file=sys.stderr)
        return 1
    if not args.metadata.exists():
        print(f"ERROR: metadata does not exist: {args.metadata}", file=sys.stderr)
        return 1
    if not args.reference_dir.exists():
        print(f"ERROR: reference directory does not exist: {args.reference_dir}", file=sys.stderr)
        return 1

    metadata = read_json(args.metadata)
    total_images = int(metadata.get("number_of_images", 1000))
    check_count = total_images if args.full else int(args.num_check)
    check_count = max(1, min(check_count, total_images))
    seed = int(metadata.get("seed", 20260515))
    z_scale = float(metadata.get("z_scale", metadata.get("truncation", 1.0)))
    use_ema = bool(metadata.get("use_ema", True))
    resolution = int(metadata.get("resolution", 128))

    try:
        import torch
        from tqdm import tqdm

        _prepare_tmp(args.tmp_outdir)
        set_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        generator, checkpoint_metadata = load_fastgan_generator(args.checkpoint.resolve(), device=device, use_ema=use_ema)

        for start in tqdm(range(0, check_count), desc="Regenerating FastGAN check images"):
            image = generate_images_by_index(generator, start, 1, seed, device, z_scale=z_scale)[0]
            _save_image_with_resolution(image, args.tmp_outdir / f"img_{start:04d}.png", resolution=resolution)

        results = []
        passed = True
        for idx in range(check_count):
            name = f"img_{idx:04d}.png"
            reference = args.reference_dir / name
            regenerated = args.tmp_outdir / name
            if not reference.exists():
                results.append({"file": name, "status": "missing_reference", "byte_match": False, "pixel_match": False})
                passed = False
                continue
            byte_match = filecmp.cmp(reference, regenerated, shallow=False)
            pixel_match = True if byte_match else _pixel_equal(reference, regenerated)
            if not pixel_match:
                passed = False
            results.append({"file": name, "status": "pass" if pixel_match else "mismatch", "byte_match": byte_match, "pixel_match": pixel_match})

        report = {
            "model": "fastgan",
            "timestamp_utc": utc_timestamp(),
            "checkpoint": str(args.checkpoint.resolve()),
            "metadata": str(args.metadata.resolve()),
            "reference_dir": str(args.reference_dir.resolve()),
            "tmp_outdir": str(args.tmp_outdir.resolve()),
            "seed": seed,
            "z_scale": z_scale,
            "resolution": resolution,
            "use_ema": use_ema,
            "ema_loaded": bool(checkpoint_metadata.get("loaded_ema", False)),
            "num_checked": check_count,
            "full": args.full,
            "passed": passed,
            "results": results,
        }
        write_json(args.tmp_outdir / "reproducibility_report.json", report)
        print("PASS: FastGAN reproducibility check passed." if passed else "FAIL: FastGAN reproducibility check failed.")
        print(f"Report: {(args.tmp_outdir / 'reproducibility_report.json').resolve()}")
        return 0 if passed else 1
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
