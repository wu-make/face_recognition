# Preview drag and playback-clock regression

Date 2027-01-02 UTC

## What changed

- A mouse drag now creates one seek session. Pointer positions share one generation and are kept in a short ordered FIFO, so intermediate processed frames can reach the canvas while the pointer is moving.
- Releasing the slider starts a new authoritative seek. It clears the remaining fast-preview work and runs the normal detector at the final position.
- Pressing Space during a drag or during playback increments the cancellation generation. A frame that was already being processed cannot repaint the canvas after the pause.
- The worker waits for the next source-frame deadline from a stable wall clock. At 30 FPS, 1x uses a 33.3 ms frame interval and 2x uses 16.7 ms. A slow CPU may skip frames that are already late instead of silently slowing the requested speed.

## Automated regression

`python -m unittest discover -s face_mosaic_studio/tests -v`

57 tests passed. The new tests cover one-generation drag sessions, ordered intermediate seek targets, authoritative release generation, pause invalidation, and source-FPS timing.

## EXE smoke checks

The rebuilt `dist/FaceMosaicStudio.exe` was run without opening the desktop UI.

- `双臂活体视频.mp4` face mode requested frames `0,30` and received `0,30` in order.
- MP4, AVI and MKV five-frame exports all decoded successfully. FFprobe found an MPEG-4 video stream at 30 FPS and an AAC audio stream in each file. No decoded sample was a full black frame.
- The new ZIP includes the rebuilt EXE, `ffmpeg.exe`, the license notice and the Chinese quick-start file.

## Scope and honest limits

These checks validate the fixed interaction path and short export containers. They do not prove perfect detection on every possible video or replace a full-length annotated accuracy evaluation. CPU-only export time still depends on resolution, detector interval and source duration. `docs/preview-drag-clock-regression-2027-01-02.json` contains the machine-readable details.
