# Windows release validation

Test date 2026-12-29 UTC

## Package

The Windows package was rebuilt from commit `2b3c75ad2b861261120f436d7e884e557298d7de` with PyInstaller 6.22.3. The ZIP now contains the application, usage guide and a bundled `ffmpeg.exe`, so audio muxing does not depend on a separate system installation.

- Package: `releases/FaceMosaicStudio-windows-x64.zip`
- ZIP SHA-256: `0f674ea00d2683fb4aafcdacc43419fe6534589589acff80e6660bf5a34b59ff`
- Embedded EXE SHA-256: `bdb9ea722ca55d6d35b76cb0f14f4f55031dff8eca054e3ef46bac6772480489`
- Bundled ffmpeg SHA-256: `8fd767f92a627b88349b10c80b2f0e0d0f26028f2d01bfe0401c8e3518f4354e`
- ZIP size: 77,169,677 bytes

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
| MP4 | `D:/Temp/fms-final-audio-mp4.mp4` | MPEG-4, 1280x720, 30 frames | AAC, 44.1 kHz, mono | 1.021655 s | `bc978cd522882b14b56ad8af078390605f6d7ac56446e179d2c90a375adfd307` |
| AVI | `D:/Temp/fms-final-audio-avi.avi` | MPEG-4, 1280x720, 30 frames | AAC, 44.1 kHz, mono | 1.021678 s | `e625632e76e50982149d23aca10e49a9a05b81e7ddba5426b87fc6ef23834d92` |
| MKV | `D:/Temp/fms-final-audio-mkv.mkv` | MPEG-4, 1280x720, 30 frames | AAC, 44.1 kHz, mono | 1.021000 s | `bda71e75d05113d8798b9786139cad63c79513a2a00395fd6852377ee3cc6060` |

The AVI implementation fixes the frame rate during the ffmpeg pass. This avoids an AVI timestamp issue that could otherwise collapse an OpenCV MP4V stream to one visible frame.

## Source and scope

The source was `D:/护士+内窥镜系统论文和ppt/双臂活体视频.mp4`, a 39.54-second 1280x720 HEVC video with AAC mono audio. The sample files stay in `D:/Temp` because publication rights for the local source were not established.
