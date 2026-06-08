from __future__ import annotations

import zipfile
from pathlib import Path

from facegen.image_utils import iter_direct_image_files
from facegen.io_utils import ensure_dir


def create_flat_submission_zip(
    input_dir: str | Path,
    output_zip: str | Path,
    include_metadata: bool = False,
) -> Path:
    source = Path(input_dir)
    target = Path(output_zip)
    if not source.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {source}")

    ensure_dir(target.parent)
    image_files = iter_direct_image_files(source)
    metadata_file = source / "metadata.json"

    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in image_files:
            zf.write(path, arcname=path.name)
        if include_metadata and metadata_file.exists():
            zf.write(metadata_file, arcname=metadata_file.name)

    return target
