# Jianying v6 native UI validation

Date: 2027-01-01  
Project: `FMS_double_arm_live_20261228`  
Jianying: `12.1.0.15067`

## Direct UI operations

Each overlay was exercised in the native Jianying editor with a real timeline drag, transform-box resize, `Delete`, and `Ctrl+Z`.

| Clip | Move | Resize | Delete | Undo | Test scope |
|---|---|---|---|---|---|
| `face-1.mov` | Pass | Pass | Pass | Pass | Isolated draft `1月2日`, over `original.mp4` |
| `face-2.mov` | Pass | Pass | Pass | Pass | Original v6 project |
| `face-3.mov` | Pass | Pass | Pass | Pass | Original v6 project |
| `face-4.mov` | Pass | Pass | Pass | Pass | Original v6 project |
| `face-5.mov` | Pass | Pass | Pass | Pass | Original v6 project |

`face-1.mov` is now a verified native UI pass. It was placed on an overlay track in a separate blank Jianying draft titled `1月2日` because the original v6 draft did not expose that track in the visible timeline. The isolated test still used the same original base video and the same real `face-1.mov` asset. The move and resize evidence shows only the selected overlay changing, while the base video stays in place.

Compact evidence screenshots are stored under [`docs/assets/jianying-face1`](assets/jianying-face1).

## Native export checks

### Existing v6 sample

Jianying reported export success for [FMS_double_arm_live_20261228.mp4](D:/Temp/FMS_double_arm_live_20261228/FMS_double_arm_live_20261228.mp4).

- H.264 video, 1920×1080, 30 fps, 30 frames, 1.000 s
- AAC audio, 44.1 kHz, 1.021 s
- Full file decode passed with ffmpeg
- SHA-256 `F7F9F4D96D84BDB090FFAA9D160326C9F68F0151D4BEB58C1916CAA0E3617BE5`

### face-1 isolated draft

[face1_jianying_v6_export.mp4](D:/Temp/face1_jianying_v6_export.mp4) was exported directly from Jianying after the undo-restored face-1 clip was left on the timeline.

- H.264 video, 1920×1080, 30 fps, 35 frames, 1.166667 s
- AAC audio, stereo, 44.1 kHz, 1.183991 s
- Full file decode passed with ffmpeg
- All 35 decoded frames were checked with OpenCV. No frame was more than 98% near-black. Minimum mean luminance was 23.79.
- Video/audio duration delta was 0.017324 s, consistent with AAC encoder padding
- SHA-256 `1C1DF754E65DA9F083B19DE02F9277E40330B1A1435CD34F52FAF19971BF3974`

The short durations are intentional. `draft_info.json` declares a 1-second timeline, so the native source was backed up as `original.mp4.v6backup` and a 1-second H.264/AAC sample was used to avoid Jianying's black tail on direct export.

## Scope note

All five overlay blocks now have direct native UI evidence for move, resize, delete, and undo. The face-1 pass is in the isolated `1月2日` draft, while face-2 through face-5 remain validated in the original v6 project. The repository stores the report and compact evidence images, not the source videos or local export files.
