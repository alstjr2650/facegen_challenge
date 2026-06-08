from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from facegen.image_utils import SOURCE_IMAGE_EXTENSIONS


@dataclass(frozen=True)
class DDPMSampleConfig:
    resolution: int = 128
    channels: tuple[int, ...] = (64, 128, 128, 256)
    layers_per_block: int = 2


def list_training_images(folder: str | Path) -> list[Path]:
    root = Path(folder)
    if not root.exists() or not root.is_dir():
        raise NotADirectoryError(f"Training image folder does not exist: {root}")
    images = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SOURCE_IMAGE_EXTENSIONS
    )
    if not images:
        raise ValueError(f"No supported images found in: {root}")
    return images


def load_image_tensor(path: str | Path, resolution: int):
    import torch

    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img = ImageOps.fit(img, (resolution, resolution), method=Image.Resampling.LANCZOS)
        array = np.asarray(img, dtype=np.float32)
    array = array.transpose(2, 0, 1) / 127.5 - 1.0
    return torch.from_numpy(array)


class LocalImageDataset:
    def __init__(self, folder: str | Path, resolution: int):
        self.paths = list_training_images(folder)
        self.resolution = int(resolution)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        return load_image_tensor(self.paths[index], self.resolution)


def build_unet(config: DDPMSampleConfig):
    from diffusers import UNet2DModel

    channels = tuple(int(value) for value in config.channels)
    if len(channels) != 4:
        raise ValueError("--channels must contain exactly four comma-separated integers.")
    return UNet2DModel(
        sample_size=config.resolution,
        in_channels=3,
        out_channels=3,
        layers_per_block=config.layers_per_block,
        block_out_channels=channels,
        down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
    )


def parse_channels(value: str) -> tuple[int, ...]:
    channels = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if len(channels) != 4:
        raise ValueError("Expected four comma-separated channel values, e.g. 64,128,128,256")
    return channels
