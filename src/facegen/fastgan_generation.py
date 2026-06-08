from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from facegen.fastgan_models import FastGANConfig, FastGANGenerator
from facegen.fastgan_training import load_fastgan_checkpoint


EMA_STATE_KEYS = ("generator_ema", "ema_generator", "g_ema", "G_ema")


def tensor_to_uint8(images: torch.Tensor) -> np.ndarray:
    images = ((images.clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)
    return images.cpu().permute(0, 2, 3, 1).numpy()


def save_image_tensor(image: torch.Tensor, path: str | Path) -> None:
    array = tensor_to_uint8(image.unsqueeze(0))[0]
    Image.fromarray(array, "RGB").save(path)


def make_grid(images: torch.Tensor, nrow: int = 8, padding: int = 2) -> Image.Image:
    arrays = tensor_to_uint8(images)
    count, height, width, channels = arrays.shape
    rows = (count + nrow - 1) // nrow
    grid_h = rows * height + max(0, rows - 1) * padding
    grid_w = nrow * width + max(0, nrow - 1) * padding
    grid = np.full((grid_h, grid_w, channels), 255, dtype=np.uint8)
    for idx, array in enumerate(arrays):
        row = idx // nrow
        col = idx % nrow
        y = row * (height + padding)
        x = col * (width + padding)
        grid[y : y + height, x : x + width] = array
    return Image.fromarray(grid, "RGB")


def _select_generator_state(checkpoint: dict[str, object], use_ema: bool = True) -> tuple[dict[str, torch.Tensor], bool, str]:
    if use_ema:
        for key in EMA_STATE_KEYS:
            state = checkpoint.get(key)
            if isinstance(state, dict):
                return state, True, key
    state = checkpoint.get("generator")
    if not isinstance(state, dict):
        raise KeyError("Checkpoint does not contain a usable 'generator' state_dict.")
    return state, False, "generator"


def load_fastgan_generator(
    checkpoint_path: str | Path,
    device: torch.device,
    use_ema: bool = True,
) -> tuple[FastGANGenerator, dict[str, object]]:
    checkpoint = load_fastgan_checkpoint(checkpoint_path, map_location=device)
    metadata = checkpoint.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}
    config = FastGANConfig(
        resolution=int(metadata.get("resolution", 128)),
        z_dim=int(metadata.get("z_dim", 256)),
        base_channels=int(metadata.get("base_channels", 64)),
        max_channels=int(metadata.get("max_channels", 512)),
        use_sle=bool(metadata.get("use_sle", True)),
    )
    generator = FastGANGenerator(
        resolution=config.resolution,
        z_dim=config.z_dim,
        base_channels=config.base_channels,
        max_channels=config.max_channels,
        use_sle=config.use_sle,
    ).to(device)
    state_dict, loaded_ema, state_key = _select_generator_state(checkpoint, use_ema=use_ema)
    generator.load_state_dict(state_dict)
    generator.eval()
    metadata = dict(metadata)
    metadata["loaded_generator_state_key"] = state_key
    metadata["loaded_ema"] = loaded_ema
    return generator, metadata


@torch.no_grad()
def generate_images(
    generator: FastGANGenerator,
    num_images: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    truncation: float = 1.0,
) -> torch.Tensor:
    output_batches = []
    rng = torch.Generator(device=device).manual_seed(int(seed))
    remaining = int(num_images)
    while remaining > 0:
        current_batch = min(batch_size, remaining)
        z = torch.randn(current_batch, generator.z_dim, generator=rng, device=device) * float(truncation)
        output_batches.append(generator(z).cpu())
        remaining -= current_batch
    return torch.cat(output_batches, dim=0)


@torch.no_grad()
def generate_images_by_index(
    generator: FastGANGenerator,
    start_index: int,
    num_images: int,
    seed: int,
    device: torch.device,
    z_scale: float = 1.0,
) -> torch.Tensor:
    """Generate images with one deterministic latent seed per output index.

    This keeps `img_0007.png` stable even if the generation batch size changes.
    """
    latents = []
    for image_index in range(int(start_index), int(start_index) + int(num_images)):
        rng = torch.Generator(device=device).manual_seed(int(seed) + image_index)
        latent = torch.randn(1, generator.z_dim, generator=rng, device=device) * float(z_scale)
        latents.append(latent)
    if not latents:
        return torch.empty(0, 3, generator.resolution, generator.resolution)
    return generator(torch.cat(latents, dim=0)).cpu()
