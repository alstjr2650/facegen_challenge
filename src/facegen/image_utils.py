from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Iterable

from PIL import Image


SUBMISSION_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
SOURCE_IMAGE_EXTENSIONS = SUBMISSION_IMAGE_EXTENSIONS | {".bmp", ".webp"}


def is_submission_image(path_or_name: str | Path) -> bool:
    return Path(path_or_name).suffix.lower() in SUBMISSION_IMAGE_EXTENSIONS


def iter_direct_image_files(folder: str | Path) -> list[Path]:
    root = Path(folder)
    return sorted(
        (p for p in root.iterdir() if p.is_file() and is_submission_image(p)),
        key=lambda p: p.name.lower(),
    )


def count_source_images(folder: str | Path) -> int:
    root = Path(folder)
    return sum(1 for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SOURCE_IMAGE_EXTENSIONS)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_stream(stream: BinaryIO, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        digest.update(chunk)
    return digest.hexdigest()


def image_info_from_bytes(data: bytes) -> tuple[tuple[int, int], str]:
    with Image.open(BytesIO(data)) as img:
        img.load()
        return img.size, img.mode


def image_info_from_path(path: str | Path) -> tuple[tuple[int, int], str]:
    with Image.open(path) as img:
        img.load()
        return img.size, img.mode


def expected_png_names(count: int) -> list[str]:
    return [f"img_{idx:04d}.png" for idx in range(count)]
