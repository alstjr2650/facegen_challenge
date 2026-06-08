from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils import spectral_norm


@dataclass(frozen=True)
class FastGANConfig:
    resolution: int = 128
    z_dim: int = 256
    base_channels: int = 64
    max_channels: int = 512
    use_sle: bool = True


def _check_resolution(resolution: int) -> None:
    if resolution not in {64, 128, 256}:
        raise ValueError("FastGAN-lite supports --resolution 64, 128, or 256.")


def _channel_for_resolution(resolution: int, base_channels: int, max_channels: int) -> int:
    return max(base_channels, min(max_channels, base_channels * max(1, 128 // resolution)))


def _resolutions(target_resolution: int) -> list[int]:
    _check_resolution(target_resolution)
    return [2**power for power in range(2, int(math.log2(target_resolution)) + 1)]


def weights_init(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(module.weight, 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class GLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left, right = x.chunk(2, dim=1)
        return left * torch.sigmoid(right)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(in_channels, out_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels * 2),
            GLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SLEBlock(nn.Module):
    """Skip-layer excitation gate used by FastGAN-style generators."""

    def __init__(self, low_channels: int, high_channels: int):
        super().__init__()
        hidden_channels = max(16, min(low_channels, high_channels) // 2)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(4),
            nn.Conv2d(low_channels, hidden_channels, kernel_size=4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_channels, high_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        return high * self.gate(low)


class FastGANGenerator(nn.Module):
    def __init__(
        self,
        resolution: int = 128,
        z_dim: int = 256,
        base_channels: int = 64,
        max_channels: int = 512,
        use_sle: bool = True,
    ):
        super().__init__()
        _check_resolution(resolution)
        self.resolution = resolution
        self.z_dim = z_dim
        self.base_channels = base_channels
        self.max_channels = max_channels
        self.use_sle = use_sle

        resolutions = _resolutions(resolution)
        channels = {
            res: _channel_for_resolution(res, base_channels, max_channels)
            for res in resolutions
        }
        self.input_channels = channels[4]
        self.fc = nn.Linear(z_dim, self.input_channels * 4 * 4)
        self.blocks = nn.ModuleDict()
        for current_res, next_res in zip(resolutions[:-1], resolutions[1:]):
            self.blocks[str(next_res)] = UpBlock(channels[current_res], channels[next_res])

        self.sle_pairs = ((8, 64), (16, 128), (32, 256))
        self.sle = nn.ModuleDict()
        if use_sle:
            for low_res, high_res in self.sle_pairs:
                if low_res in channels and high_res in channels:
                    self.sle[f"{low_res}_{high_res}"] = SLEBlock(channels[low_res], channels[high_res])

        self.to_rgb = nn.Sequential(
            nn.Conv2d(channels[resolution], 3, kernel_size=3, padding=1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z).view(z.shape[0], self.input_channels, 4, 4)
        features: dict[int, torch.Tensor] = {4: x}
        for res_key, block in self.blocks.items():
            res = int(res_key)
            x = block(x)
            for low_res, high_res in self.sle_pairs:
                key = f"{low_res}_{high_res}"
                if self.use_sle and res == high_res and key in self.sle and low_res in features:
                    x = self.sle[key](features[low_res], x)
            features[res] = x
        return self.to_rgb(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FastGANDiscriminator(nn.Module):
    def __init__(
        self,
        resolution: int = 128,
        base_channels: int = 64,
        max_channels: int = 512,
    ):
        super().__init__()
        _check_resolution(resolution)
        self.resolution = resolution
        self.base_channels = base_channels
        self.max_channels = max_channels

        resolutions = _resolutions(resolution)
        channels = {
            res: _channel_for_resolution(res, base_channels, max_channels)
            for res in resolutions
        }
        self.from_rgb = spectral_norm(nn.Conv2d(3, channels[resolution], kernel_size=3, padding=1))
        self.blocks = nn.ModuleList()
        for current_res, next_res in zip(reversed(resolutions[1:]), reversed(resolutions[:-1])):
            self.blocks.append(DownBlock(channels[current_res], channels[next_res]))
        self.final = nn.Sequential(
            spectral_norm(nn.Conv2d(channels[4] + 1, channels[4], kernel_size=3, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            spectral_norm(nn.Linear(channels[4] * 4 * 4, 1)),
        )

    @staticmethod
    def _minibatch_stddev(x: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(x.var(dim=0, unbiased=False) + 1e-8)
        mean_std = std.mean().view(1, 1, 1, 1)
        return mean_std.expand(x.shape[0], 1, x.shape[2], x.shape[3])

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.leaky_relu(self.from_rgb(image), negative_slope=0.2, inplace=True)
        for block in self.blocks:
            x = block(x)
        x = torch.cat([x, self._minibatch_stddev(x)], dim=1)
        return self.final(x).view(-1)


def build_fastgan_models(config: FastGANConfig) -> tuple[FastGANGenerator, FastGANDiscriminator]:
    generator = FastGANGenerator(
        resolution=config.resolution,
        z_dim=config.z_dim,
        base_channels=config.base_channels,
        max_channels=config.max_channels,
        use_sle=config.use_sle,
    )
    discriminator = FastGANDiscriminator(
        resolution=config.resolution,
        base_channels=config.base_channels,
        max_channels=config.max_channels,
    )
    generator.apply(weights_init)
    discriminator.apply(weights_init)
    return generator, discriminator
