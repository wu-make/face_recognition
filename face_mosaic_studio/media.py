"""Video input helpers used when OpenCV cannot decode a source directly.

Some Windows OpenCV builds do not include an HEVC decoder even though the
bundled ffmpeg executable can decode the same file.  The UI should not fail
silently on those videos.  A small H.264 proxy is created in the user's temp
directory and reused for preview/export frame decoding.  The original source
path remains available for audio muxing and editable draft packages.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2


def ffmpeg_path() -> str | None:
    """Return the bundled ffmpeg path, falling back to PATH."""

    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).with_name("ffmpeg.exe"))
    candidates.append(Path(__file__).with_name("ffmpeg.exe"))
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return shutil.which("ffmpeg")


def opencv_can_open(path: str | os.PathLike[str]) -> bool:
    capture = cv2.VideoCapture(str(path))
    try:
        return bool(capture.isOpened())
    finally:
        capture.release()


def _proxy_path(source: Path) -> Path:
    try:
        stat = source.stat()
        identity = f"{source.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8", "replace")
    except OSError:
        identity = str(source).encode("utf-8", "replace")
    key = hashlib.sha1(identity).hexdigest()[:20]
    cache = Path(tempfile.gettempdir()) / "face_mosaic_studio_media"
    cache.mkdir(parents=True, exist_ok=True)
    return cache / f"{key}.mp4"


def prepare_video_for_opencv(source_path: str | os.PathLike[str]) -> tuple[str, bool]:
    """Return a path OpenCV can decode and whether a proxy was created.

    The original path is returned when it already opens or when ffmpeg is not
    available.  Callers can then show the normal import error instead of
    replacing user media.  Proxy creation is deterministic and cached by
    source path, size, and modification time.
    """

    source = Path(source_path)
    source_text = str(source)
    if opencv_can_open(source_text):
        return source_text, False
    ffmpeg = ffmpeg_path()
    if not ffmpeg or not source.is_file():
        return source_text, False
    proxy = _proxy_path(source)
    if not proxy.is_file() or proxy.stat().st_size < 1024:
        temporary = proxy.with_name(f".{proxy.name}.tmp")
        temporary.unlink(missing_ok=True)
        command = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            source_text,
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(temporary),
        ]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=3600, check=False)
            if result.returncode == 0 and temporary.is_file() and temporary.stat().st_size >= 1024:
                temporary.replace(proxy)
        except (OSError, subprocess.SubprocessError):
            temporary.unlink(missing_ok=True)
    if opencv_can_open(proxy):
        return str(proxy), True
    return source_text, False
