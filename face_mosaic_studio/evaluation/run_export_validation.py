"""Validate MP4, AVI and MKV export containers.

The script trims a short prefix from an input video, exports it through the
same ``ExportWorker`` used by the desktop UI, then reopens every result with
OpenCV.  When ffprobe is available, the report also records the container and
codec reported by FFmpeg.
"""

from __future__ import annotations

import argparse
import json
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

from app import ExportProgress, ExportWorker
from processor import EffectMode, ProcessingConfig


def _trim_video(source: Path, target: Path, frame_limit: int) -> tuple[int, int, int, float]:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开源视频: {source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"无法创建测试片段: {target}")
    written = 0
    try:
        while frame_limit <= 0 or written < frame_limit:
            ok, frame = capture.read()
            if not ok:
                break
            writer.write(frame)
            written += 1
    finally:
        writer.release()
        capture.release()
    return written, width, height, float(fps)


def _ffprobe(path: Path) -> dict[str, object]:
    executable = shutil.which("ffprobe")
    if not executable:
        return {}
    command = [
        executable,
        "-v",
        "error",
        "-show_entries",
        "format=format_name,duration,size:stream=codec_name,codec_type,avg_frame_rate,nb_frames,width,height",
        "-of",
        "json",
        str(path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        return {"error": completed.stderr.strip()}
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError:
        return {"error": "ffprobe 返回了无法解析的 JSON"}


def _validate_one(source: Path, output: Path, config: ProcessingConfig) -> dict[str, object]:
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        output.unlink()
    except FileNotFoundError:
        pass
    progress_queue: queue.Queue[ExportProgress] = queue.Queue(maxsize=32)
    stop_event = threading.Event()
    worker = ExportWorker(str(source), str(output), progress_queue, stop_event, config)
    started = time.perf_counter()
    worker.start()
    worker.join(timeout=300.0)
    if worker.is_alive():
        stop_event.set()
        worker.join(timeout=10.0)
    progress: list[ExportProgress] = []
    while True:
        try:
            progress.append(progress_queue.get_nowait())
        except queue.Empty:
            break
    terminal = next((item for item in reversed(progress) if item.done or item.error), None)
    capture = cv2.VideoCapture(str(output))
    opened = capture.isOpened()
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else 0
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else 0
    fps = float(capture.get(cv2.CAP_PROP_FPS)) if opened else 0.0
    first_ok, _ = capture.read() if opened else (False, None)
    last_ok = bool(first_ok) if frame_count == 1 else False
    if opened and frame_count > 1:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_count - 1)
        last_ok, _ = capture.read()
    capture.release()
    return {
        "format": output.suffix.lower().lstrip("."),
        "path": str(output),
        "exists": output.exists(),
        "bytes": output.stat().st_size if output.exists() else 0,
        "worker_finished": not worker.is_alive(),
        "progress_done": bool(terminal and terminal.done),
        "error": terminal.error if terminal else "",
        "written": terminal.written if terminal else 0,
        "opened_by_opencv": opened,
        "frames": frame_count,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "first_frame_read": bool(first_ok),
        "last_frame_read": bool(last_ok),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "ffprobe": _ffprobe(output),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path(".tmp/yolo-stream/videos/crosswalk_red_car.mp4"))
    parser.add_argument("--frames", type=int, default=60, help="验证前 N 帧，设为 0 表示整个视频")
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/export_validation/outputs"))
    parser.add_argument("--report", type=Path, default=Path("face_mosaic_studio/docs/export-validation.json"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_clip = args.output_dir.parent / f".export_source_{args.frames or 'full'}frames.mp4"
    written, width, height, fps = _trim_video(args.input, source_clip, args.frames)
    config = ProcessingConfig(mode=EffectMode.FACE, detection_interval=1, high_recall=True)
    results = [_validate_one(source_clip, args.output_dir / f"{args.input.stem}_mosaic.{ext}", config) for ext in ("mp4", "avi", "mkv")]
    report = {
        "source": str(args.input),
        "source_clip": str(source_clip),
        "source_frames": written,
        "source_width": width,
        "source_height": height,
        "source_fps": round(fps, 3),
        "results": results,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if all(item["progress_done"] and item["opened_by_opencv"] and item["first_frame_read"] and item["last_frame_read"] for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
