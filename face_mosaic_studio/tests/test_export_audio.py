import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from face_mosaic_studio.app import ExportWorker
except ModuleNotFoundError:
    from app import ExportWorker


class ExportAudioTests(unittest.TestCase):
    def _run_mux(self, suffix: str):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "processed.mp4"
            source = root / "source.mp4"
            output = root / f"result{suffix}"
            video.write_bytes(b"video")
            source.write_bytes(b"source")

            def fake_run(command, **_kwargs):
                Path(command[-1]).write_bytes(b"muxed")
                return type("Completed", (), {"returncode": 0, "stderr": ""})()

            with patch.object(ExportWorker, "_ffmpeg_path", return_value="ffmpeg.exe"), patch(
                "face_mosaic_studio.app.subprocess.run", side_effect=fake_run
            ) as run:
                error = ExportWorker._mux_audio(str(video), str(source), str(output), 30.0, 30)

            self.assertEqual(error, "")
            self.assertTrue(output.exists())
            command = run.call_args.args[0]
            self.assertIn("-map", command)
            self.assertIn("1:a:0?", command)
            self.assertIn("-c:a", command)
            self.assertIn("copy", command)
            self.assertIn("-t", command)
            return command

    def test_mp4_and_mkv_keep_audio_stream_copy(self):
        for suffix in (".mp4", ".mkv"):
            command = self._run_mux(suffix)
            self.assertIn("-c:v", command)
            self.assertIn("copy", command)

    def test_avi_uses_fixed_rate_video_and_keeps_audio(self):
        command = self._run_mux(".avi")
        self.assertIn("mpeg4", command)
        self.assertIn("-r", command)


if __name__ == "__main__":
    unittest.main()
