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
from facegen.image_utils import sha256_file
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
    parser = argparse.ArgumentParser(description="Generate the final FastGAN leaderboard submission images.")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Final trained FastGAN checkpoint .pt.")
    parser.add_argument("--config", default=Path("configs/fastgan_128.yaml"), type=Path)
    parser.add_argument("--outdir", default=Path("outputs/final_fastgan_submission_images"), type=Path)
    parser.add_argument("--num-images", default=1000, type=int)
    parser.add_argument("--seed", default=20260515, type=int)
    parser.add_argument("--batch-size", default=32, type=int)
    parser.add_argument("--z-scale", default=None, type=float, help="Latent scale. Overrides --truncation if provided.")
    parser.add_argument("--truncation", default=1.0, type=float, help="Alias for latent scale.")
    parser.add_argument("--use-ema", default=True, type=str_to_bool)
    parser.add_argument("--resolution", default=128, type=int)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output folder contents.")
    return parser.parse_args()


def _prepare_outdir(outdir: Path, overwrite: bool) -> None:
    outdir = outdir.resolve()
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


def _torch_environment(device) -> dict[str, object]:
    import torch

    cuda_available = torch.cuda.is_available()
    return {
        "torch_version": torch.__version__,
        "torch_cuda_build": getattr(torch.version, "cuda", None),
        "cuda_available": cuda_available,
        "selected_device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if cuda_available else None,
    }


def _metadata(args: argparse.Namespace, checkpoint_metadata: dict[str, object], device) -> dict[str, object]:
    z_scale = args.z_scale if args.z_scale is not None else args.truncation
    data = {
        "model": "fastgan",
        "backend": "fastgan_lite",
        "checkpoint_path": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_metadata": checkpoint_metadata,
        "config_path": str(args.config.resolve()) if args.config.exists() else str(args.config),
        "seed": args.seed,
        "z_scale": z_scale,
        "truncation": z_scale,
        "use_ema": args.use_ema,
        "ema_loaded": bool(checkpoint_metadata.get("loaded_ema", False)),
        "generator_state_key": checkpoint_metadata.get("loaded_generator_state_key"),
        "resolution": args.resolution,
        "number_of_images": args.num_images,
        "batch_size": args.batch_size,
        "generation_timestamp": utc_timestamp(),
        "git_commit_hash": git_commit_hash(PROJECT_ROOT),
        "command_line_arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "argv": sys.argv,
        "uses_custom_cuda_extensions": False,
    }
    data.update(_torch_environment(device))
    return data


def main() -> int:
    args = parse_args()
    if args.num_images < 1 or args.num_images > 1000:
        print("ERROR: --num-images must be between 1 and 1000.", file=sys.stderr)
        return 1
    if args.num_images != 1000:
        print("Preview mode: leaderboard submission requires exactly 1,000 images.")
    if args.batch_size < 1:
        print("ERROR: --batch-size must be at least 1.", file=sys.stderr)
        return 1
    if not args.checkpoint.exists():
        print(f"ERROR: checkpoint does not exist: {args.checkpoint}", file=sys.stderr)
        return 1
    if not args.config.exists():
        print(f"WARNING: config file does not exist and will only be recorded as a path: {args.config}", file=sys.stderr)

    try:
        import torch
        from PIL import Image
        from tqdm import tqdm

        outdir = args.outdir.resolve()
        _prepare_outdir(outdir, overwrite=args.overwrite)
        set_seed(args.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Selected device: {device}")
        if device.type == "cpu":
            print("WARNING: CUDA is not available. Generation will run on CPU.", file=sys.stderr)

        generator, checkpoint_metadata = load_fastgan_generator(args.checkpoint.resolve(), device=device, use_ema=args.use_ema)
        if args.use_ema and not checkpoint_metadata.get("loaded_ema", False):
            print("EMA requested, but no EMA generator state was found. Falling back to normal generator.")

        z_scale = args.z_scale if args.z_scale is not None else args.truncation
        print(f"Checkpoint: {args.checkpoint.resolve()}")
        print(f"Seed: {args.seed}")
        print(f"EMA requested: {args.use_ema}")
        print(f"EMA loaded: {bool(checkpoint_metadata.get('loaded_ema', False))}")
        print(f"z_scale/truncation: {z_scale}")
        print(f"Batch size: {args.batch_size}")
        print(f"Resolution: {args.resolution}")
        print(f"Output directory: {outdir}")
        written = 0
        progress = tqdm(total=args.num_images, desc="Generating final FastGAN images")
        while written < args.num_images:
            current_batch = min(args.batch_size, args.num_images - written)
            images = generate_images_by_index(generator, written, current_batch, args.seed, device, z_scale=z_scale)
            for image in images:
                output_path = outdir / f"img_{written:04d}.png"
                if image.shape[-1] != args.resolution or image.shape[-2] != args.resolution:
                    array = ((image.clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 0).numpy()
                    pil_image = Image.fromarray(array, "RGB").resize((args.resolution, args.resolution), Image.Resampling.LANCZOS)
                    pil_image.save(output_path)
                else:
                    save_image_tensor(image, output_path)
                written += 1
                progress.update(1)
        progress.close()
        write_json(outdir / "metadata.json", _metadata(args, checkpoint_metadata, device))
        print(f"Generated {args.num_images} PNG images in: {outdir}")
        print(f"Metadata written to: {outdir / 'metadata.json'}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
