# Timeline playback and sidebar validation

Test date 2026-12-29 UTC

## What was changed

- Seek packets are now preserved in order in a bounded queue. A fast slider drag no longer replaces every pending position with only the final one.
- The UI renders at most one packet per 15 ms tick. This keeps the canvas responsive and makes the processed image follow the slider path.
- Playback pacing uses the source video's frame interval and a wall-clock deadline. A 30 fps source at 2x therefore has a target of 60 fps. Inference time is not added a second time as an extra sleep.
- The speed row shows the calculated target fps after a video is loaded.
- Play, export video and export editable draft are in a fixed bottom action bar. The settings area above them scrolls independently, so the draft button is no longer clipped by a long sidebar.

## Automated checks

The repository test suite was run from the repository root.

- 28 tests passed
- 0 tests failed
- `test_seek_packets_keep_order_instead_of_replacing_latest` passed
- Packaged EXE headless preview requested frames `0, 30, 60` and received `0, 30, 60` in order

## Real UI smoke test

The rebuilt EXE loaded `D:/护士+内窥镜系统论文和ppt/双臂活体视频.mp4`, a 30 fps, 1185-frame real video. The left sidebar showed all three bottom action buttons without clipping. The speed control displayed these targets:

| Selected speed | Target shown |
| --- | ---: |
| 1x | 30.0 fps |
| 1.5x | 45.0 fps |
| 2x | 60.0 fps |

The combined timeline slider was dragged while the processed canvas was visible. The frame counter and canvas advanced with the drag request, and the preview remained on the selected processed frame after pausing. The queue regression test covers the ordering guarantee that prevents a fast drag from collapsing to its final packet.

## CPU limitation

The target fps is a playback-clock target. A CPU without GPU acceleration may not be able to run the detector at 60 processed frames per second on a large or crowded video. In that case the preview runs as fast as the detector can produce frames while keeping frame order and avoiding artificial extra delay. This is a throughput limit, not a change in the selected playback-speed semantics.

## Package checksums

- EXE SHA-256 `37fab7fa42a8bac2d326f55a7ae34b1c6e1077645ad0902dc7dcedb825a1af50`
- ZIP SHA-256 `0c91ef5d60c38b734b129ba52b4a003e52d9080709477c09461ecad5e017a525`
- ZIP size 77,173,265 bytes
- Bundled ffmpeg SHA-256 `8fd767f92a627b88349b10c80b2f0e0d0f26028f2d01bfe0401c8e3518f4354e`
