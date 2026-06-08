from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from facegen.diffusers_ddpm_backend import list_training_images, load_image_tensor


class FastGANImageDataset(Dataset):
    def __init__(self, folder: str | Path, resolution: int):
        self.paths = list_training_images(folder)
        self.resolution = int(resolution)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        return load_image_tensor(self.paths[index], self.resolution)


def discriminator_hinge_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    return F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean()


def generator_hinge_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    return -fake_logits.mean()


def diff_augment(images: torch.Tensor, policy: str = "color,translation,cutout") -> torch.Tensor:
    if not policy:
        return images
    for item in (part.strip().lower() for part in policy.split(",")):
        if item == "color":
            images = _rand_brightness(images)
            images = _rand_saturation(images)
            images = _rand_contrast(images)
        elif item == "translation":
            images = _rand_translation(images, ratio=0.125)
        elif item == "cutout":
            images = _rand_cutout(images, ratio=0.25)
        elif item in {"", "none"}:
            pass
        else:
            raise ValueError(f"Unsupported diff augment policy item: {item}")
    return images


def _rand_brightness(images: torch.Tensor) -> torch.Tensor:
    return images + (torch.rand(images.shape[0], 1, 1, 1, device=images.device) - 0.5)


def _rand_saturation(images: torch.Tensor) -> torch.Tensor:
    mean = images.mean(dim=1, keepdim=True)
    scale = torch.rand(images.shape[0], 1, 1, 1, device=images.device) * 2.0
    return (images - mean) * scale + mean


def _rand_contrast(images: torch.Tensor) -> torch.Tensor:
    mean = images.mean(dim=(1, 2, 3), keepdim=True)
    scale = torch.rand(images.shape[0], 1, 1, 1, device=images.device) + 0.5
    return (images - mean) * scale + mean


def _rand_translation(images: torch.Tensor, ratio: float) -> torch.Tensor:
    batch, channels, height, width = images.shape
    max_shift_x = max(1, int(width * ratio + 0.5))
    max_shift_y = max(1, int(height * ratio + 0.5))
    shifts_x = torch.randint(-max_shift_x, max_shift_x + 1, (batch,), device=images.device)
    shifts_y = torch.randint(-max_shift_y, max_shift_y + 1, (batch,), device=images.device)
    grid_batch, grid_y, grid_x = torch.meshgrid(
        torch.arange(batch, device=images.device),
        torch.arange(height, device=images.device),
        torch.arange(width, device=images.device),
        indexing="ij",
    )
    grid_x = torch.clamp(grid_x + shifts_x.view(-1, 1, 1), 0, width - 1)
    grid_y = torch.clamp(grid_y + shifts_y.view(-1, 1, 1), 0, height - 1)
    return images.permute(0, 2, 3, 1)[grid_batch, grid_y, grid_x].permute(0, 3, 1, 2)


def _rand_cutout(images: torch.Tensor, ratio: float) -> torch.Tensor:
    batch, _, height, width = images.shape
    cutout_h = max(1, int(height * ratio + 0.5))
    cutout_w = max(1, int(width * ratio + 0.5))
    offset_x = torch.randint(0, width + (1 - cutout_w % 2), (batch,), device=images.device)
    offset_y = torch.randint(0, height + (1 - cutout_h % 2), (batch,), device=images.device)
    grid_batch, grid_y, grid_x = torch.meshgrid(
        torch.arange(batch, device=images.device),
        torch.arange(cutout_h, device=images.device),
        torch.arange(cutout_w, device=images.device),
        indexing="ij",
    )
    grid_x = torch.clamp(grid_x + offset_x.view(-1, 1, 1) - cutout_w // 2, 0, width - 1)
    grid_y = torch.clamp(grid_y + offset_y.view(-1, 1, 1) - cutout_h // 2, 0, height - 1)
    mask = torch.ones(batch, height, width, device=images.device)
    mask[grid_batch, grid_y, grid_x] = 0
    return images * mask.unsqueeze(1)


def save_fastgan_checkpoint(
    path: str | Path,
    generator,
    discriminator,
    g_optimizer,
    d_optimizer,
    metadata: dict[str, object],
    ema_generator=None,
) -> None:
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generator": generator.state_dict(),
        "discriminator": discriminator.state_dict(),
        "g_optimizer": g_optimizer.state_dict() if g_optimizer is not None else None,
        "d_optimizer": d_optimizer.state_dict() if d_optimizer is not None else None,
        "metadata": metadata,
    }
    if ema_generator is not None:
        payload["generator_ema"] = ema_generator.state_dict()
    torch.save(payload, checkpoint_path)


def load_fastgan_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, object]:
    return torch.load(Path(path), map_location=map_location)
