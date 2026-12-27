"""Validate the editable draft package on a short real video sample."""

from __future__ import annotations

import argparse
import json
import queue
import shutil
import subprocess
import tempfile
import threading
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

from draft import DraftExportWorker, DraftProgress, render_from_draft  # noqa: E402
from processor import EffectMode, ProcessingConfig  # noqa: E402


def _video_info(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    opened = cap.isOpened()
    frames = 0
    first = False
    last = False
    width = height = 0
    fps = 0.0
    if opened:
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        ok, _ = cap.read()
        first = bool(ok)
        if frames > 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frames - 1))
            ok, _ = cap.read()
            last = bool(ok)
        else:
            last = first
    cap.release()
    return {"opened": opened, "frames": frames, "width": width, "height": height, "fps": fps, "first_frame_read": first, "last_frame_read": last}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=".tmp/yolo-stream/videos/crosswalk_red_car.mp4")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--output", default=".tmp/draft_validation/crosswalk_editable_draft.zip")
    parser.add_argument("--report", default="face_mosaic_studio/docs/editable-draft-validation.json")
    args = parser.parse_args()
    source = Path(args.input)
    output = Path(args.output)
    report_path = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    q: queue.Queue[DraftProgress] = queue.Queue()
    worker = DraftExportWorker(str(source), str(output), q, threading.Event(), ProcessingConfig(mode=EffectMode.FACE), max_frames=max(0, args.frames))
    worker.start()
    worker.join(timeout=600)
    progress = None
    while not q.empty():
        progress = q.get()
    result = {"source": str(source), "package": str(output), "package_exists": output.exists(), "worker_finished": not worker.is_alive(), "progress": progress.__dict__ if progress else None}
    with tempfile.TemporaryDirectory(prefix="draft_validation_") as temp:
        root = Path(temp)
        if output.exists():
            with zipfile.ZipFile(output) as archive:
                names = archive.namelist()
                archive.extractall(root)
            required = ["draft.json", "README.txt", "timeline.fcpxml", "tracks.jsonl", "media/original.mp4", "media/mosaic_preview.mp4", "media/privacy_mask.mp4"]
            result["required_files"] = {name: name in names for name in required}
            metadata = json.loads((root / "draft.json").read_text(encoding="utf-8"))
            overlay_manifest_path = root / "editable_overlays.json"
            overlay_manifest = json.loads(overlay_manifest_path.read_text(encoding="utf-8")) if overlay_manifest_path.exists() else []
            overlay_files = [root / item["file"] for item in overlay_manifest]
            result["editable_overlays"] = {
                "manifest_exists": overlay_manifest_path.exists(),
                "count": len(overlay_manifest),
                "files_exist": bool(overlay_manifest) and all(path.exists() and path.stat().st_size > 0 for path in overlay_files),
                "transparent_sample": False,
            }
            if overlay_files:
                ffmpeg = shutil.which("ffmpeg")
                if ffmpeg:
                    sample = subprocess.run(
                        [ffmpeg, "-v", "error", "-i", str(overlay_files[0]), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgba", "-"],
                        capture_output=True,
                        check=False,
                    )
                    result["editable_overlays"]["transparent_sample"] = sample.returncode == 0 and len(sample.stdout) > 3 and sample.stdout[3] == 0
            tracks = (root / "tracks.jsonl").read_text(encoding="utf-8").splitlines()
            ET.fromstring((root / "timeline.fcpxml").read_text(encoding="utf-8"))
            result["metadata"] = metadata
            result["track_lines"] = len(tracks)
            result["preview"] = _video_info(root / "media/mosaic_preview.mp4")
            result["mask"] = _video_info(root / "media/privacy_mask.mp4")
            corrected = root / "corrected.mp4"
            result["corrected_frames"] = render_from_draft(str(root / metadata["assets"]["original"]), str(root / metadata["assets"]["tracks"]), str(corrected))
            result["corrected"] = _video_info(corrected)
    result["pass"] = bool(
        result["package_exists"]
        and result["worker_finished"]
        and result.get("progress", {}).get("done")
        and all(result.get("required_files", {}).values())
        and result.get("track_lines") == result.get("metadata", {}).get("source", {}).get("frames")
        and result.get("preview", {}).get("opened")
        and result.get("mask", {}).get("opened")
        and result.get("corrected", {}).get("opened")
        and result.get("corrected_frames", 0) == result.get("track_lines", -1)
        and result.get("editable_overlays", {}).get("manifest_exists")
        and result.get("editable_overlays", {}).get("count", 0) > 0
        and result.get("editable_overlays", {}).get("files_exist")
        and result.get("editable_overlays", {}).get("transparent_sample")
    )
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
