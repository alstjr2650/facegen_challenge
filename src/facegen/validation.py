from __future__ import annotations

import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from facegen.image_utils import SUBMISSION_IMAGE_EXTENSIONS, is_submission_image, sha256_bytes, sha256_file


MAX_ZIP_MB = 200
MAX_ZIP_BYTES = MAX_ZIP_MB * 1024 * 1024
FILENAME_RE = re.compile(r"^img_(\d{4})\.(png|jpg|jpeg)$", re.IGNORECASE)


@dataclass
class ValidationResult:
    input_path: Path
    passed: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    image_count: int = 0
    zip_size_mb: float | None = None

    def add_error(self, message: str) -> None:
        self.passed = False
        self.errors.append(message)

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)


def validate_submission(
    input_path: str | Path,
    expected_count: int = 1000,
    min_resolution: int = 64,
    recommended_resolution: int = 256,
    max_zip_mb: int = MAX_ZIP_MB,
    allow_metadata_json: bool = False,
) -> ValidationResult:
    path = Path(input_path)
    result = ValidationResult(input_path=path)
    if not path.exists():
        result.add_error(f"Input path does not exist: {path}")
        return result

    if path.is_dir():
        _validate_directory(path, result, expected_count, min_resolution, recommended_resolution, allow_metadata_json)
    elif path.is_file() and path.suffix.lower() == ".zip":
        _validate_zip(path, result, expected_count, min_resolution, recommended_resolution, max_zip_mb, allow_metadata_json)
    else:
        result.add_error("Input must be a directory or a .zip file.")

    return result


def format_validation_report(result: ValidationResult) -> str:
    lines = [
        f"Input: {result.input_path}",
        f"Images: {result.image_count}",
    ]
    if result.zip_size_mb is not None:
        lines.append(f"Zip size: {result.zip_size_mb:.2f} MB")
    lines.append("Status: PASS" if result.passed else "Status: FAIL")

    if result.errors:
        lines.append("")
        lines.append("Errors:")
        lines.extend(f"- {message}" for message in result.errors)
    if result.warnings:
        lines.append("")
        lines.append("Warnings:")
        lines.extend(f"- {message}" for message in result.warnings)
    return "\n".join(lines)


def _validate_directory(
    path: Path,
    result: ValidationResult,
    expected_count: int,
    min_resolution: int,
    recommended_resolution: int,
    allow_metadata_json: bool,
) -> None:
    entries = sorted(path.iterdir(), key=lambda p: p.name.lower())
    image_names: list[str] = []
    hashes: dict[str, list[str]] = defaultdict(list)

    for entry in entries:
        if entry.is_dir():
            result.add_error(f"Subfolder found in submission directory: {entry.name}")
            continue
        if allow_metadata_json and entry.name.lower() == "metadata.json":
            result.add_warning("metadata.json was ignored for directory validation.")
            continue
        if not is_submission_image(entry):
            result.add_error(f"Non-image file found: {entry.name}")
            continue

        image_names.append(entry.name)
        try:
            size, mode = _open_image_path(entry)
        except (OSError, UnidentifiedImageError) as exc:
            result.add_error(f"Image cannot be opened by PIL: {entry.name} ({exc})")
            continue
        _validate_image_properties(entry.name, size, mode, min_resolution, recommended_resolution, result)
        hashes[sha256_file(entry)].append(entry.name)

    result.image_count = len(image_names)
    _validate_count_and_names(image_names, expected_count, result)
    _warn_duplicates(hashes, result)


def _validate_zip(
    path: Path,
    result: ValidationResult,
    expected_count: int,
    min_resolution: int,
    recommended_resolution: int,
    max_zip_mb: int,
    allow_metadata_json: bool,
) -> None:
    zip_size = path.stat().st_size
    result.zip_size_mb = zip_size / (1024 * 1024)
    if zip_size > max_zip_mb * 1024 * 1024:
        result.add_error(f"Zip exceeds {max_zip_mb} MB: {result.zip_size_mb:.2f} MB")

    image_names: list[str] = []
    hashes: dict[str, list[str]] = defaultdict(list)
    try:
        with zipfile.ZipFile(path, "r") as zf:
            for info in sorted(zf.infolist(), key=lambda item: item.filename.lower()):
                normalized = info.filename.replace("\\", "/")
                name = Path(normalized).name
                if info.is_dir() or "/" in normalized:
                    result.add_error(f"Zip contains a nested path or directory: {info.filename}")
                    continue
                if allow_metadata_json and name.lower() == "metadata.json":
                    result.add_warning("metadata.json was ignored for zip validation.")
                    continue
                if not is_submission_image(name):
                    result.add_error(f"Non-image file found in zip: {info.filename}")
                    continue
                data = zf.read(info)
                image_names.append(name)
                try:
                    size, mode = _open_image_bytes(data)
                except (OSError, UnidentifiedImageError) as exc:
                    result.add_error(f"Image cannot be opened by PIL: {name} ({exc})")
                    continue
                _validate_image_properties(name, size, mode, min_resolution, recommended_resolution, result)
                hashes[sha256_bytes(data)].append(name)
    except zipfile.BadZipFile as exc:
        result.add_error(f"Invalid zip file: {exc}")

    result.image_count = len(image_names)
    _validate_count_and_names(image_names, expected_count, result)
    _warn_duplicates(hashes, result)


def _open_image_path(path: Path) -> tuple[tuple[int, int], str]:
    with Image.open(path) as img:
        img.load()
        return img.size, img.mode


def _open_image_bytes(data: bytes) -> tuple[tuple[int, int], str]:
    with Image.open(BytesIO(data)) as img:
        img.load()
        return img.size, img.mode


def _validate_image_properties(
    name: str,
    size: tuple[int, int],
    mode: str,
    min_resolution: int,
    recommended_resolution: int,
    result: ValidationResult,
) -> None:
    width, height = size
    if width < min_resolution or height < min_resolution:
        result.add_error(f"{name} is below minimum resolution {min_resolution}x{min_resolution}: {width}x{height}")
    if width != recommended_resolution or height != recommended_resolution:
        result.add_warning(
            f"{name} is {width}x{height}; recommended resolution is "
            f"{recommended_resolution}x{recommended_resolution}."
        )
    if mode != "RGB":
        result.add_warning(f"{name} mode is {mode}; RGB is recommended.")


def _validate_count_and_names(image_names: list[str], expected_count: int, result: ValidationResult) -> None:
    if len(image_names) != expected_count:
        result.add_error(f"Expected exactly {expected_count} images, found {len(image_names)}.")

    if not image_names:
        return

    indexes: list[int] = []
    extensions: set[str] = set()
    invalid_names: list[str] = []
    for name in image_names:
        match = FILENAME_RE.match(name)
        if match is None:
            invalid_names.append(name)
            continue
        indexes.append(int(match.group(1)))
        extensions.add(Path(name).suffix.lower())

    if invalid_names:
        sample = ", ".join(invalid_names[:5])
        result.add_error(f"Invalid file names. Expected img_0000.png style names. Examples: {sample}")

    if len(extensions) > 1:
        result.add_error(f"Mixed image extensions detected: {', '.join(sorted(extensions))}")

    duplicates = sorted({idx for idx in indexes if indexes.count(idx) > 1})
    if duplicates:
        result.add_error(f"Duplicate numeric image indexes detected: {duplicates[:10]}")

    expected = set(range(expected_count))
    actual = set(indexes)
    if len(image_names) == expected_count and actual != expected:
        missing = sorted(expected - actual)[:10]
        extra = sorted(actual - expected)[:10]
        result.add_error(f"Image indexes are not exactly 0..{expected_count - 1}. Missing={missing}, extra={extra}")


def _warn_duplicates(hashes: dict[str, list[str]], result: ValidationResult) -> None:
    duplicate_groups = [names for names in hashes.values() if len(names) > 1]
    if not duplicate_groups:
        return
    samples = [" / ".join(group[:3]) for group in duplicate_groups[:5]]
    result.add_warning(f"Duplicate image files detected by hash: {'; '.join(samples)}")
