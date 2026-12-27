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
import numpy as np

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


def _patch_alignment(source_path: Path, patch_path: Path, item: dict, tracks_path: Path) -> dict:
    """Check that an opaque patch matches source pixels outside its effect."""
    source = cv2.VideoCapture(str(source_path))
    patch = cv2.VideoCapture(str(patch_path))
    frame_index = int(item.get("first_frame", 0))
    source.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    patch.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok_source, source_frame = source.read()
    ok_patch, patch_frame = patch.read()
    source.release()
    patch.release()
    result = {"source_frame_read": bool(ok_source), "patch_frame_read": bool(ok_patch), "outside_effect_matches": False, "effect_changes_pixels": False, "outside_mean_abs_error": None, "outside_p99_abs_error": None}
    if not ok_source or not ok_patch:
        return result
    origin = item.get("canvas_origin", [0, 0])
    x0, y0 = int(origin[0]), int(origin[1])
    ph, pw = patch_frame.shape[:2]
    source_crop = source_frame[y0 : y0 + ph, x0 : x0 + pw]
    if source_crop.shape != patch_frame.shape:
        return result
    records = {}
    with tracks_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if int(record.get("frame", -1)) == frame_index:
                records = {str(region.get("id")): region for region in record.get("regions", ())}
                break
    region = records.get(str(item.get("id")))
    changed = np.any(patch_frame != source_crop, axis=2)
    effect_mask = np.zeros(changed.shape, dtype=bool)
    if region:
        points = region.get("points")
        if points and len(points) >= 3:
            polygon = np.asarray([[int(point[0]) - x0, int(point[1]) - y0] for point in points], dtype=np.int32)
            cv2.fillConvexPoly(effect_mask, polygon, True)
        elif region.get("box") and len(region["box"]) == 4:
            x, y, w, h = (int(value) for value in region["box"])
            x -= x0
            y -= y0
            effect_mask[max(0, y) : min(effect_mask.shape[0], y + h), max(0, x) : min(effect_mask.shape[1], x + w)] = True
    outside = ~effect_mask
    outside_diff = np.abs(patch_frame.astype(np.int16) - source_crop.astype(np.int16))
    if np.any(outside):
        outside_values = outside_diff[outside]
        result["outside_mean_abs_error"] = float(np.mean(outside_values))
        result["outside_p99_abs_error"] = float(np.percentile(outside_values, 99))
        result["outside_effect_matches"] = bool(result["outside_mean_abs_error"] <= 6.0 and result["outside_p99_abs_error"] <= 28.0)
    else:
        result["outside_effect_matches"] = True
    result["effect_changes_pixels"] = bool(np.any(changed & effect_mask)) if np.any(effect_mask) else bool(np.any(changed))
    return result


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
                "opaque_sample": False,
                "alignment": {},
            }
            if overlay_files:
                ffmpeg = shutil.which("ffmpeg")
                if ffmpeg:
                    sample = subprocess.run(
                        [ffmpeg, "-v", "error", "-i", str(overlay_files[0]), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                        capture_output=True,
                        check=False,
                    )
                    result["editable_overlays"]["opaque_sample"] = sample.returncode == 0 and len(sample.stdout) > 3
                result["editable_overlays"]["alignment"] = _patch_alignment(root / metadata["assets"]["original"], overlay_files[0], overlay_manifest[0], root / "tracks.jsonl")
            tracks = (root / "tracks.jsonl").read_text(encoding="utf-8").splitlines()
            fcpxml_text = (root / "timeline.fcpxml").read_text(encoding="utf-8")
            ET.fromstring(fcpxml_text)
            result["fcpxml_patch_transforms"] = fcpxml_text.count("adjust-transform") == len(overlay_manifest)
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
        and result.get("editable_overlays", {}).get("opaque_sample")
        and result.get("editable_overlays", {}).get("alignment", {}).get("outside_effect_matches")
        and result.get("editable_overlays", {}).get("alignment", {}).get("effect_changes_pixels")
        and result.get("fcpxml_patch_transforms")
    )
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
