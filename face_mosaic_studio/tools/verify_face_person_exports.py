"""Verify full EXE exports for face and person modes."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2

FFPROBE = Path(r"D:\program_wu\Miniconda3_wu\Library\bin\ffprobe.exe")
FFMPEG = Path(r"D:\program_wu\Miniconda3_wu\Library\bin\ffmpeg.exe")
SOURCES = {
    "double-arm": Path(r"D:\Temp\face_sources_ascii\double-arm.mp4"),
    "lap-display": Path(r"D:\Temp\face_sources_ascii\lap-display.mp4"),
    "lap-post": Path(r"D:\Temp\face_sources_ascii\lap-post.mp4"),
    "cleaning": Path(r"D:\Temp\face_sources_ascii\cleaning.mp4"),
}


def probe(path: Path, *extra: str) -> dict:
    command = [str(FFPROBE), "-v", "error", *extra, "-of", "json", str(path)]
    return json.loads(subprocess.check_output(command, text=True, encoding="utf-8"))


def stream_info(path: Path) -> dict:
    data = probe(path, "-show_streams", "-show_format")
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), {})
    return {
        "size_bytes": path.stat().st_size,
        "duration": float(data.get("format", {}).get("duration") or 0),
        "video_frames": int(video.get("nb_frames") or 0),
        "video_duration": float(video.get("duration") or 0),
        "fps": video.get("avg_frame_rate"),
        "video_codec": video.get("codec_name"),
        "audio_codec": audio.get("codec_name"),
        "audio_duration": float(audio.get("duration") or 0),
        "audio_channels": audio.get("channels"),
    }


def frame_metrics(path: Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    decoded = 0
    black = 0
    means: list[float] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean = float(gray.mean())
        means.append(mean)
        if mean < 2.0 or float((gray < 2).mean()) > 0.995:
            black += 1
        decoded += 1
    capture.release()
    return {
        "decoded_frames": decoded,
        "black_frames": black,
        "first_mean": round(means[0], 3) if means else 0,
        "last_mean": round(means[-1], 3) if means else 0,
        "min_mean": round(min(means), 3) if means else 0,
    }


def timestamp_metrics(path: Path) -> dict:
    data = probe(path, "-select_streams", "v:0", "-show_frames", "-show_entries", "frame=best_effort_timestamp_time")
    values = [float(item["best_effort_timestamp_time"]) for item in data.get("frames", []) if item.get("best_effort_timestamp_time")]
    if len(values) < 2:
        return {"timestamp_frames": len(values), "irregular_steps": 0}
    steps = [b - a for a, b in zip(values, values[1:])]
    median = sorted(steps)[len(steps) // 2]
    return {
        "timestamp_frames": len(values),
        "irregular_steps": sum(abs(step - median) > max(0.001, median * 0.05) for step in steps),
        "min_step": round(min(steps), 6),
        "max_step": round(max(steps), 6),
        "median_step": round(median, 6),
    }


def ffmpeg_ok(path: Path) -> tuple[bool, str]:
    command = [str(FFMPEG), "-v", "error", "-i", str(path), "-f", "null", "-"]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return result.returncode == 0 and not result.stderr.strip(), result.stderr.strip()


def main() -> int:
    root = Path(sys.argv[1])
    report: dict = {"modes": {}, "all_pass": True}
    for mode in ("face", "person"):
        report["modes"][mode] = {}
        for name, source in SOURCES.items():
            output = root / f"{mode}-{name}.mp4"
            source_info = stream_info(source)
            output_info = stream_info(output)
            decoded = frame_metrics(output)
            timestamps = timestamp_metrics(output)
            decode_pass, decode_error = ffmpeg_ok(output)
            av_delta = abs(output_info["video_duration"] - output_info["audio_duration"])
            checks = {
                "frame_count_matches_source": decoded["decoded_frames"] == source_info["video_frames"],
                "ffprobe_frame_count_matches_source": output_info["video_frames"] == source_info["video_frames"],
                "has_audio": bool(output_info["audio_codec"]),
                "audio_video_delta_under_100ms": av_delta <= 0.1,
                "no_black_frames": decoded["black_frames"] == 0,
                "continuous_timestamps": timestamps["irregular_steps"] == 0,
                "ffmpeg_decode_ok": decode_pass,
            }
            checks["pass"] = all(checks.values())
            report["modes"][mode][name] = {
                "source": str(source),
                "output": str(output),
                "source_info": source_info,
                "output_info": output_info,
                "decoded": decoded,
                "timestamps": timestamps,
                "audio_video_duration_delta_seconds": round(av_delta, 6),
                "ffmpeg_decode_error": decode_error,
                "checks": checks,
            }
            report["all_pass"] = report["all_pass"] and checks["pass"]
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
