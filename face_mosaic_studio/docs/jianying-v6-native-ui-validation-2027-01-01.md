# Jianying v6 native UI validation

Date: 2027-01-01  
Project: `FMS_double_arm_live_20261228`  
Jianying: `12.1.0.15067`

## Direct UI operations

The following overlay clips were selected from the timeline and tested in the native Jianying editor. Each pass used the visible transform box, a small center drag, a small corner resize, `Delete`, and `Ctrl+Z`.

| Clip | Move | Resize | Delete | Undo |
|---|---|---|---|---|
| `face-2.mov` | Pass | Pass | Pass | Pass |
| `face-3.mov` | Pass | Pass | Pass | Pass |
| `face-4.mov` | Pass | Pass | Pass | Pass |
| `face-5.mov` | Pass | Pass | Pass | Pass |

`face-1.mov` is present in the project materials, but its track was outside the visible track viewport during this run. It is deliberately recorded as **not reached**, rather than being reported as passed.

## Native export

Jianying reported export success for [FMS_double_arm_live_20261228.mp4](D:/Temp/FMS_double_arm_live_20261228/FMS_double_arm_live_20261228.mp4).

- H.264 video, 1920×1080, 30 fps, 30 frames, 1.000 s
- AAC audio, 44.1 kHz, 1.021 s
- Full file decode passed with ffmpeg
- `blackdetect` reported no black interval
- SHA-256 `F7F9F4D96D84BDB090FFAA9D160326C9F68F0151D4BEB58C1916CAA0E3617BE5`

The short duration is intentional. `draft_info.json` declares a 1-second timeline, so the native source was backed up as `original.mp4.v6backup` and a 1-second H.264/AAC sample was used to avoid Jianying's black tail on direct export.

## Follow-up

The remaining native UI gap is a direct operation pass for `face-1.mov`. The report keeps that gap visible so future tests can target the correct track instead of treating a track-viewport limitation as a successful manipulation.
