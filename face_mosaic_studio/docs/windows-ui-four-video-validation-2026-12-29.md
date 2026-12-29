# Windows EXE four-video UI validation

Test date 2026-12-29 UTC

## Package under test

The EXE was rebuilt after fixing a Tk combobox edge case. Keyboard selection now updates both the internal playback speed and the visible target-FPS label.

- EXE SHA-256 `c5b0342262fad53a25bf25bc177983481c5bfdeea12af7038edef874348f2d0`
- ZIP SHA-256 `5330c706b276c07e92826952cabbe125efac2dd3dcae0ef5d45b0d84a327b0c2`
- ZIP size 77,173,646 bytes
- Release tag `v2026.12.29-ui-four-video`
- Repository package mirror: 78 parts in `releases/FaceMosaicStudio-windows-x64.zip.001` through `.078`
- Reassembly script: `reassemble_latest_package.ps1`

## Test method

The latest `FaceMosaicStudio.exe` was controlled with Windows UI automation. Each video was loaded through the real file picker. The preview was paused, the unified timeline was dragged through three separated positions, and a screenshot was taken after each move. The canvas crop changed at every position. The speed control was set to 1x and 2x for every video. The bottom action bar was checked in the same screenshots.

The drag response numbers include a 0.65 second mouse drag, an intentional 0.85 second settle window and screenshot capture. They are useful for detecting a frozen UI, not a hardware-independent FPS benchmark.

| Video | Frames | Drag canvas deltas | Drag cycles | 1x label | 2x label | Draft button |
| --- | ---: | --- | --- | --- | --- | --- |
| `crosswalk_red_car.mp4` | 600 | 67.028, 37.074, 38.430 | 1.99 s, 2.00 s, 1.99 s | 30.0 fps | 60.0 fps | visible |
| `pedestrians_summer_street.mp4` | 600 | 29.687, 24.711, 27.327 | 1.99 s, 1.99 s, 1.99 s | 30.0 fps | 60.0 fps | visible |
| `street_person_in_red.mp4` | 474 | 37.467, 52.189, 54.549 | 1.99 s, 2.00 s, 2.00 s | 30.0 fps | 60.0 fps | visible |
| `yoga_warrior_pose.mp4` | 374 | 32.653, 27.243, 17.154 | 1.99 s, 2.00 s, 2.00 s | 30.0 fps | 60.0 fps | visible |

## Findings

- All twelve drag samples changed the processed canvas. The preview did not collapse to the final slider position.
- The window remained responsive during all four loads and drag sequences.
- 1x and 2x labels were correct on all four videos after the combobox trace fix.
- The `导出可编辑草稿` button stayed fully visible in the fixed bottom action bar on all four videos.
- The CPU test is a responsiveness check. A CPU-only machine may still produce fewer processed frames per second than the selected target when detector inference is expensive.

Screenshots used for this audit are included below. The repository report is the JSON file beside this document.

![四段视频拖动结果](ui-four-video-drag-montage-2026-12-29.png)

![四段视频 1x 目标帧率](ui-four-video-speed1-montage-2026-12-29.png)

![四段视频 2x 目标帧率](ui-four-video-speed2-montage-2026-12-29.png)
