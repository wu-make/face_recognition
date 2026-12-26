"""Run editable-draft regression checks on the four sample videos."""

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

SAMPLE_NAMES = (
    "crosswalk_red_car.mp4",
    "pedestrians_summer_street.mp4",
    "street_person_in_red.mp4",
    "yoga_warrior_pose.mp4",
)


def _probe_audio(path: Path) -> list[str]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return []
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _video_info(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    opened = cap.isOpened()
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else 0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else 0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) if opened else 0.0
    first = last = False
    if opened:
        ok, _ = cap.read()
        first = bool(ok)
        if frames > 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frames - 1)
            ok, _ = cap.read()
            last = bool(ok)
        else:
            last = first
    cap.release()
    return {"opened": opened, "frames": frames, "width": width, "height": height, "fps": fps, "first": first, "last": last}


def _manual_edit_changed(source: Path, tracks: Path, output: Path, width: int, height: int) -> tuple[int, bool]:
    records = [json.loads(line) for line in tracks.read_text(encoding="utf-8").splitlines()]
    if not records:
        return 0, False
    edited_box = [0, 0, min(80, width), min(24, height)]
    records[0].setdefault("regions", []).append({"id": "manual-regression-edit", "kind": "white_bar", "target": "manual", "box": edited_box})
    tracks.write_text("\n".join(json.dumps(record, ensure_ascii=False, separators=(",", ":")) for record in records) + "\n", encoding="utf-8")
    written = render_from_draft(str(source), str(tracks), str(output))
    source_cap = cv2.VideoCapture(str(source))
    corrected_cap = cv2.VideoCapture(str(output))
    ok_a, original = source_cap.read()
    ok_b, corrected = corrected_cap.read()
    source_cap.release()
    corrected_cap.release()
    changed = bool(ok_a and ok_b and np.any(original[: edited_box[3], : edited_box[2]] != corrected[: edited_box[3], : edited_box[2]]))
    return written, changed


def run_case(source: Path, output: Path, frames: int) -> dict:
    q: queue.Queue[DraftProgress] = queue.Queue()
    worker = DraftExportWorker(str(source), str(output), q, threading.Event(), ProcessingConfig(mode=EffectMode.FACE), max_frames=frames)
    worker.start()
    worker.join(timeout=900)
    progress = None
    while not q.empty():
        progress = q.get()
    result = {"source": str(source), "package": str(output), "worker_finished": not worker.is_alive(), "progress": progress.__dict__ if progress else None}
    with tempfile.TemporaryDirectory(prefix="draft_regression_") as temp:
        root = Path(temp)
        if not output.exists():
            result["pass"] = False
            return result
        with zipfile.ZipFile(output) as archive:
            names = archive.namelist()
            archive.extractall(root)
        required = ["draft.json", "README.txt", "timeline.fcpxml", "tracks.jsonl", "media/original.mp4", "media/mosaic_preview.mp4", "media/privacy_mask.mp4"]
        result["required_files"] = all(name in names for name in required)
        metadata = json.loads((root / "draft.json").read_text(encoding="utf-8"))
        result["metadata"] = metadata["source"]
        tracks = root / "tracks.jsonl"
        records = [json.loads(line) for line in tracks.read_text(encoding="utf-8").splitlines()]
        result["track_sync"] = [record.get("frame") for record in records] == list(range(len(records))) and len(records) == metadata["source"]["frames"]
        ET.fromstring((root / "timeline.fcpxml").read_text(encoding="utf-8"))
        original = root / metadata["assets"]["original"]
        preview = root / metadata["assets"]["mosaic_preview"]
        mask = root / metadata["assets"]["privacy_mask"]
        result["audio"] = {"source": _probe_audio(original), "preview": _probe_audio(preview), "mask": _probe_audio(mask)}
        result["original_video"] = _video_info(original)
        result["preview_video"] = _video_info(preview)
        result["mask_video"] = _video_info(mask)
        first_mask = cv2.VideoCapture(str(mask))
        ok, mask_frame = first_mask.read()
        first_mask.release()
        result["mask_nonzero"] = bool(ok and np.count_nonzero(mask_frame) > 0)
        corrected = root / "corrected_after_manual_edit.mp4"
        corrected_frames, changed = _manual_edit_changed(original, tracks, corrected, metadata["source"]["width"], metadata["source"]["height"])
        result["corrected_video"] = _video_info(corrected)
        result["corrected_frames"] = corrected_frames
        result["manual_edit_changed_pixels"] = changed
        result["audio"]["corrected"] = _probe_audio(corrected)
    source_has_audio = bool(result["audio"]["source"])
    result["audio_requirement"] = "preserved" if source_has_audio else "source_has_no_audio_stream"
    result["pass"] = bool(
        result["worker_finished"]
        and result.get("progress", {}).get("done")
        and result.get("required_files")
        and result.get("track_sync")
        and result.get("preview_video", {}).get("opened")
        and result.get("preview_video", {}).get("frames") == result.get("metadata", {}).get("frames")
        and result.get("mask_video", {}).get("opened")
        and result.get("mask_video", {}).get("frames") == result.get("metadata", {}).get("frames")
        and result.get("mask_nonzero")
        and result.get("manual_edit_changed_pixels")
        and result.get("corrected_frames") == result.get("metadata", {}).get("frames")
        and (not source_has_audio or (result["audio"]["preview"] and result["audio"]["corrected"]))
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-dir", default=".tmp/yolo-stream/videos")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--output-dir", default=".tmp/draft_regression")
    parser.add_argument("--report", default="face_mosaic_studio/docs/four-video-draft-validation.json")
    parser.add_argument("--audio-fixture", default="")
    args = parser.parse_args()
    video_dir = Path(args.video_dir)
    output_dir = Path(args.output_dir)
    report_path = Path(args.report)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    sources = [video_dir / name for name in SAMPLE_NAMES]
    if args.audio_fixture:
        sources.append(Path(args.audio_fixture))
    results = []
    for source in sources:
        results.append(run_case(source, output_dir / f"{source.stem}_draft.zip", args.frames))
    report = {"frames_per_case": args.frames, "cases": results, "pass": all(item.get("pass") for item in results)}
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
