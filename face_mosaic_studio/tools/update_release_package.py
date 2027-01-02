"""Copy a freshly built Windows bundle into the tracked release layout."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


PART_SIZE = 1_000_000
RELEASE_TAG = "v2027.01.02-preview-drag-clock"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    dist = root / "dist"
    releases = root / "releases"
    releases.mkdir(parents=True, exist_ok=True)
    exe_name = "FaceMosaicStudio-windows-x64.exe"
    zip_name = "FaceMosaicStudio-windows-x64.zip"
    shutil.copy2(dist / "FaceMosaicStudio.exe", releases / exe_name)
    shutil.copy2(dist / zip_name, releases / zip_name)
    for part in releases.glob(f"{zip_name}.[0-9][0-9][0-9]"):
        part.unlink()
    zip_path = releases / zip_name
    with zip_path.open("rb") as source:
        # Existing release validation and download instructions use
        # one-based part names, .001 through .N.
        index = 1
        while True:
            payload = source.read(PART_SIZE)
            if not payload:
                break
            (releases / f"{zip_name}.{index:03d}").write_bytes(payload)
            index += 1
    exe_path = releases / exe_name
    metadata = {
        "file": zip_name,
        "sha256": sha256(zip_path),
        "size_bytes": zip_path.stat().st_size,
        "parts": index - 1,
        "part_size_bytes": PART_SIZE,
        "release_tag": RELEASE_TAG,
        "executable_file": exe_name,
        "executable_size_bytes": exe_path.stat().st_size,
        "executable_sha256": sha256(exe_path),
    }
    (releases / "FaceMosaicStudio-windows-x64-latest.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    (releases / "FaceMosaicStudio-windows-x64.sha256").write_text(
        metadata["executable_sha256"] + "\n", encoding="ascii"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
