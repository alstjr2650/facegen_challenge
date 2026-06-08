from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from facegen.fastgan_generation import generate_images_by_index, load_fastgan_generator, save_image_tensor
from facegen.image_utils import expected_png_names, iter_direct_image_files, sha256_file
from facegen.io_utils import git_commit_hash, utc_timestamp, write_json
from facegen.seed import set_seed


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected true/false value, got: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate one reproducible FastGAN leaderboard candidate.")
    parser.add_argument("--label", default="fastgan_candidate")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", default=Path("configs/fastgan_128.yaml"), type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--num-images", default=1000, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--z-scale", default=1.0, type=float)
    parser.add_argument("--use-ema", default=True, type=str_to_bool)
    parser.add_argument("--batch-size", default=32, type=int)
    parser.add_argument("--resolution", default=128, type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _prepare_outdir(path: Path, overwrite: bool) -> Path:
    outdir = path.resolve()
    if outdir.exists() and any(outdir.iterdir()):
        if not overwrite:
            raise RuntimeError(f"Output directory already exists and is not empty: {outdir}. Use --overwrite.")
        try:
            outdir.relative_to(PROJECT_ROOT.resolve())
        except ValueError as exc:
            raise RuntimeError(f"Refusing to overwrite outside the project directory: {outdir}") from exc
        for child in outdir.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir


def _save_with_resolution(image, output_path: Path, resolution: int) -> None:
    if image.shape[-1] == resolution and image.shape[-2] == resolution:
        save_image_tensor(image, output_path)
        return
    import torch
    from PIL import Image

    array = ((image.clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 0).numpy()
    Image.fromarray(array, "RGB").resize((resolution, resolution), Image.Resampling.LANCZOS).save(output_path)


def _metadata(args: argparse.Namespace, checkpoint_metadata: dict[str, object], device) -> dict[str, object]:
    import torch

    cuda_available = torch.cuda.is_available()
    return {
        "label": args.label,
        "model": "fastgan",
        "backend": "fastgan_lite",
        "checkpoint_path": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_metadata": checkpoint_metadata,
        "config_path": str(args.config.resolve()),
        "config_sha256": sha256_file(args.config),
        "seed": args.seed,
        "z_scale": args.z_scale,
        "truncation": args.z_scale,
        "use_ema": args.use_ema,
        "ema_loaded": bool(checkpoint_metadata.get("loaded_ema", False)),
        "generator_state_key": checkpoint_metadata.get("loaded_generator_state_key"),
        "resolution": args.resolution,
        "number_of_images": args.num_images,
        "batch_size": args.batch_size,
        "generation_timestamp": utc_timestamp(),
        "git_commit_hash": git_commit_hash(PROJECT_ROOT),
        "torch_version": torch.__version__,
        "torch_cuda_build": getattr(torch.version, "cuda", None),
        "cuda_available": cuda_available,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_available else None,
        "selected_device": str(device),
        "command_line_arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "argv": sys.argv,
        "uses_custom_cuda_extensions": False,
    }


def main() -> int:
    args = parse_args()
    if args.num_images != 1000:
        print("WARNING: Candidate leaderboard submissions should contain exactly 1,000 images.", file=sys.stderr)
    if args.num_images < 1 or args.num_images > 1000:
        print("ERROR: --num-images must be between 1 and 1000.", file=sys.stderr)
        return 1
    if args.batch_size < 1:
        print("ERROR: --batch-size must be positive.", file=sys.stderr)
        return 1
    if not args.checkpoint.exists():
        print(f"ERROR: checkpoint does not exist: {args.checkpoint}", file=sys.stderr)
        return 1
    if not args.config.exists():
        print(f"ERROR: config does not exist: {args.config}", file=sys.stderr)
        return 1

    try:
        import torch
        from tqdm import tqdm

        outdir = _prepare_outdir(args.outdir, overwrite=args.overwrite)
        set_seed(args.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Selected device: {device}")
        print(f"Checkpoint: {args.checkpoint.resolve()}")
        print(f"Seed: {args.seed}, z-scale: {args.z_scale}, EMA: {args.use_ema}, batch size: {args.batch_size}")
        generator, checkpoint_metadata = load_fastgan_generator(args.checkpoint.resolve(), device=device, use_ema=args.use_ema)
        if args.use_ema and not checkpoint_metadata.get("loaded_ema", False):
            print("EMA requested, but no EMA generator state was found. Falling back to normal generator.")

        written = 0
        progress = tqdm(total=args.num_images, desc=f"Generating {args.label}")
        while written < args.num_images:
            current_batch = min(args.batch_size, args.num_images - written)
            images = generate_images_by_index(generator, written, current_batch, args.seed, device, z_scale=args.z_scale)
            for image in images:
                _save_with_resolution(image, outdir / f"img_{written:04d}.png", args.resolution)
                written += 1
                progress.update(1)
        progress.close()
        write_json(outdir / "metadata.json", _metadata(args, checkpoint_metadata, device))

        names = [path.name for path in iter_direct_image_files(outdir)]
        expected = expected_png_names(args.num_images)
        if names != expected:
            print("ERROR: Generated image filenames/count do not match expected sequence.", file=sys.stderr)
            return 1
        print(f"Generated candidate images: {outdir}")
        print("Next validation and zip commands:")
        zip_path = f"outputs\\candidate_{args.label}.zip"
        print(f"python scripts\\validate_submission.py --input {outdir} --recommended-resolution {args.resolution}")
        print(f"python scripts\\make_submission_zip.py --input {outdir} --output {zip_path} --recommended-resolution {args.resolution}")
        print(f"python scripts\\validate_submission.py --input {zip_path} --recommended-resolution {args.resolution}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
