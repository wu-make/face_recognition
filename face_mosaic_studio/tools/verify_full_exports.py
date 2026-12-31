"""Verify full-length export files with ffprobe, OpenCV and ffmpeg."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2


FFPROBE = Path(r"D:\program_wu\Miniconda3_wu\Library\bin\ffprobe.exe")
FFMPEG = Path(r"D:\program_wu\Miniconda3_wu\Library\bin\ffmpeg.exe")


def probe(path: Path, *extra: str) -> dict:
    command = [str(FFPROBE), "-v", "error", *extra, "-of", "json", str(path)]
    return json.loads(subprocess.check_output(command, text=True, encoding="utf-8"))


def ffmpeg_decode(path: Path) -> tuple[int, str]:
    command = [str(FFMPEG), "-v", "error", "-i", str(path), "-f", "null", "-"]
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return completed.returncode, completed.stderr.strip()


def stream_info(path: Path) -> dict:
    data = probe(path, "-show_streams", "-show_format")
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), {})
    return {
        "size_bytes": path.stat().st_size,
        "format": data.get("format", {}).get("format_name"),
        "duration": float(data.get("format", {}).get("duration") or 0),
        "video_codec": video.get("codec_name"),
        "video_frames": int(video.get("nb_frames") or 0),
        "video_duration": float(video.get("duration") or 0),
        "fps": video.get("avg_frame_rate"),
        "width": video.get("width"),
        "height": video.get("height"),
        "audio_codec": audio.get("codec_name"),
        "audio_duration": float(audio.get("duration") or 0),
        "audio_channels": audio.get("channels"),
    }


def frame_metrics(path: Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    count = 0
    black = 0
    means: list[float] = []
    first_mean = None
    last_mean = None
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean = float(gray.mean())
        if first_mean is None:
            first_mean = mean
        last_mean = mean
        means.append(mean)
        if mean < 2.0 or float((gray < 2).mean()) > 0.995:
            black += 1
        count += 1
    capture.release()
    return {
        "decoded_frames": count,
        "black_frames": black,
        "first_mean": round(first_mean or 0, 3),
        "last_mean": round(last_mean or 0, 3),
        "min_mean": round(min(means) if means else 0, 3),
        "max_mean": round(max(means) if means else 0, 3),
    }


def timestamp_metrics(path: Path) -> dict:
    data = probe(path, "-select_streams", "v:0", "-show_frames", "-show_entries", "frame=best_effort_timestamp_time")
    timestamps = [float(f["best_effort_timestamp_time"]) for f in data.get("frames", []) if f.get("best_effort_timestamp_time")]
    if len(timestamps) < 2:
        return {"timestamp_frames": len(timestamps), "irregular_steps": 0, "min_step": 0, "max_step": 0}
    steps = [b - a for a, b in zip(timestamps, timestamps[1:])]
    expected = sorted(steps)[len(steps) // 2]
    irregular = sum(abs(step - expected) > max(0.001, expected * 0.05) for step in steps)
    return {
        "timestamp_frames": len(timestamps),
        "irregular_steps": irregular,
        "min_step": round(min(steps), 6),
        "max_step": round(max(steps), 6),
        "median_step": round(expected, 6),
    }


def main() -> int:
    root = Path(sys.argv[1])
    pairs = {
        "double-arm": (Path(r"D:\Temp\face_sources_ascii\double-arm.mp4"), root / "double-arm.mp4"),
        "lap-display": (Path(r"D:\Temp\face_sources_ascii\lap-display.mp4"), root / "lap-display.mp4"),
        "lap-post": (Path(r"D:\Temp\face_sources_ascii\lap-post.mp4"), root / "lap-post.mp4"),
        "cleaning": (Path(r"D:\Temp\face_sources_ascii\cleaning.mp4"), root / "cleaning.mp4"),
    }
    report: dict = {"files": {}, "all_pass": True}
    for name, (source, output) in pairs.items():
        source_info = stream_info(source)
        output_info = stream_info(output)
        decoded = frame_metrics(output)
        timestamps = timestamp_metrics(output)
        ffmpeg_code, ffmpeg_error = ffmpeg_decode(output)
        audio_delta = abs(output_info["video_duration"] - output_info["audio_duration"])
        result = {
            "source": str(source),
            "output": str(output),
            "source_info": source_info,
            "output_info": output_info,
            "decoded": decoded,
            "timestamps": timestamps,
            "ffmpeg_decode_returncode": ffmpeg_code,
            "ffmpeg_decode_error": ffmpeg_error,
            "audio_video_duration_delta_seconds": round(audio_delta, 6),
            "checks": {
                "frame_count_matches_source": decoded["decoded_frames"] == source_info["video_frames"],
                "ffprobe_frame_count_matches_source": output_info["video_frames"] == source_info["video_frames"],
                "has_audio": bool(output_info["audio_codec"]),
                "audio_video_delta_under_100ms": audio_delta <= 0.1,
                "no_black_frames": decoded["black_frames"] == 0,
                "continuous_timestamps": timestamps["irregular_steps"] == 0,
                "ffmpeg_decode_ok": ffmpeg_code == 0 and not ffmpeg_error,
            },
        }
        result["checks"]["pass"] = all(result["checks"].values())
        report["files"][name] = result
        report["all_pass"] = report["all_pass"] and result["checks"]["pass"]
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
