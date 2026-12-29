# Windows release validation

Test date 2026-12-29 UTC

## Package

The Windows package was rebuilt from commit `b223b98d51a2d0010db333105e35a8c6d433aa6e` with PyInstaller 6.22.3 on Windows 11.

- Package: `releases/FaceMosaicStudio-windows-x64.zip`
- ZIP SHA-256: `caafe4286d7f7256bf2ef1625ee9d52b31fe98e2771e8f8c4bb67bf4e6e11fae`
- Embedded EXE SHA-256: `7c1a12cd1617c208ae58bc690a576436ae9003af2e330ece555eb32f721057be`
- ZIP size: 77,049,790 bytes

## Automated checks

| Check | Result | Details |
| --- | --- | --- |
| Python unit tests | pass | 25 passed, 0 failed |
| EXE headless preview | pass | Requested frames 0, 30, 60 and received all three in order |
| EXE headless eye export | pass | 30 frames written to MP4 |
| EXE editable draft export | pass | 30 frames written, draft ZIP contents opened and listed |
| Jianying native audit | pass | 9 projects recorded in `docs/jianying-native-ui-validation-2026-12-28.md` |
| Jianying direct export media check | pass | 9 MP4 files contain H.264 video and AAC audio |

## Export samples

The newest EXE-generated eye-mode sample is available locally at [fms-exe-eye-sample-v2.mp4](D:/Temp/fms-exe-eye-sample-v2.mp4). It is 1 second, 1280x720, 30 fps, MPEG-4 video, 504,301 bytes, SHA-256 `2676efe8a14cba8b0bda9563a40e6ed430a8202c2a74c66b83aaf784324dbac7`. The source clip has no requirement for the OpenCV writer to carry audio, so this headless sample is video-only.

The editable eye-mode sample is [fms-exe-eye-draft-v2.zip](D:/Temp/fms-exe-eye-draft-v2.zip), 3,703,627 bytes, SHA-256 `a7f6a68049c6c0346c53ae23cbbeb92e56cc659c0366758120fdfa90f36a01f7`. Its archive was unpacked and checked for `draft.json`, `timeline.fcpxml`, `tracks.jsonl`, the original and preview videos, and editable overlay assets.

The source used for this smoke run was `D:/护士+内窥镜系统论文和ppt/双臂活体视频.mp4`, 39.54 seconds, 1280x720 HEVC video with AAC mono audio. The sample video and draft stay in `D:/Temp` because the publication rights for the local source were not established.

## CPU-only preview adjustment

The release smoke command now allows up to 30 seconds for a three-frame seek sequence. This accommodates cold CPU-only SCRFD/YuNet inference and prevents a false failure on machines without a GPU.
