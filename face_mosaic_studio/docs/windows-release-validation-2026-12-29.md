# Windows release validation

Test date 2026-12-29 UTC

## Package

The Windows package was rebuilt from the current source after commit `2b3c75ad2b861261120f436d7e884e557298d7de` with PyInstaller 6.22.3. The ZIP now contains the application, usage guide, the bundled `ffmpeg.exe` and its `FFmpeg-LICENSE.txt` notice, so audio muxing does not depend on a separate system installation.

- Package: `releases/FaceMosaicStudio-windows-x64.zip`
- ZIP SHA-256: `5e5cf15eb38bf981e1e5f329182c82a45bad5a7eea20208f17998357a1da3eff`
- Embedded EXE SHA-256: `68812cd1e3341c628a9b076e9109320bb5f4345067f870f015f91d0c2ff76539`
- Bundled ffmpeg SHA-256: `8fd767f92a627b88349b10c80b2f0e0d0f26028f2d01bfe0401c8e3518f4354e`
- ZIP size: 77,171,025 bytes

## Automated checks

| Check | Result | Details |
| --- | --- | --- |
| Python unit tests | pass | 27 passed, 0 failed |
| EXE headless preview | pass | Requested 0, 30, 60 and received all three in order |
| Bundled ffmpeg resolution | pass | EXE ran from an unpacked release folder and found adjacent ffmpeg.exe |
| MP4 export with audio | pass | 30 video frames plus AAC audio |
| AVI export with audio | pass | 30 video frames plus AAC audio |
| MKV export with audio | pass | 30 video frames plus AAC audio |
| Jianying native audit | pass | 9 projects recorded in `docs/jianying-native-ui-validation-2026-12-28.md` |

## Three-format export results

All three files were produced by the rebuilt EXE in eye mode from 30 frames of the same source video and checked with `ffprobe`.

| Format | File | Video | Audio | Duration | SHA-256 |
| --- | --- | --- | --- | --- | --- |
| MP4 | `D:/Temp/fms-final-audio-mp4-v2.mp4` | MPEG-4, 1280x720, 30 frames | AAC, 44.1 kHz, mono | 1.021655 s | `bc978cd522882b14b56ad8af078390605f6d7ac56446e179d2c90a375adfd307` |
| AVI | `D:/Temp/fms-final-audio-avi-v2.avi` | MPEG-4, 1280x720, 30 frames | AAC, 44.1 kHz, mono | 1.021678 s | `e625632e76e50982149d23aca10e49a9a05b81e7ddba5426b87fc6ef23834d92` |
| MKV | `D:/Temp/fms-final-audio-mkv-v2.mkv` | MPEG-4, 1280x720, 30 frames | AAC, 44.1 kHz, mono | 1.021000 s | `75617288909011a636f1d467bad83417489077a67c7610085f8c1e2857d29013` |

The AVI implementation fixes the frame rate during the ffmpeg pass. This avoids an AVI timestamp issue that could otherwise collapse an OpenCV MP4V stream to one visible frame.

## Source and scope

The source was `D:/护士+内窥镜系统论文和ppt/双臂活体视频.mp4`, a 39.54-second 1280x720 HEVC video with AAC mono audio. The sample files stay in `D:/Temp` because publication rights for the local source were not established.

The follow-up playback, black-frame, decoder and audio/video sync checks are recorded in [windows-playback-validation-2026-12-29.md](windows-playback-validation-2026-12-29.md).
