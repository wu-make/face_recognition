# Jianying native UI validation

Test date 2026-12-28 UTC

The test used Jianying Pro 12.1.0.15067 and the projects under the local Jianying draft directory.

## Results

| Project | Patches tested | Drag | Scale | Delete | Undo | Export |
| --- | --- | --- | --- | --- | --- | --- |
| FMS_yoga_warrior_pose_20261228 | face-1, face-2 | pass | pass | pass | pass | MP4 pass |
| FMS_double_arm_live_20261228 | face-2, face-3, face-4, face-5 | pass | pass | pass | pass | MP4 pass |
| FMS_street_person_in_red_20261228 | face-9 | pass | pass | pass | pass | not run |
| FMS_street_dogs_bikes_20261228 | imported and previewed | smoke pass | pending | pending | pending | not run |
| FMS_pedestrians_summer_street_20261228 | imported and previewed | smoke pass | pending | pending | pending | not run |

The other generated projects were already present in the Jianying draft directory and remain covered by the package level validation reports. This native mouse audit fully exercised three projects and performed import smoke checks on two more projects.

## Editing procedure that passed

1. Lock the `original.mp4` track with the lock icon.
2. Select one overlay clip from the timeline.
3. Drag inside the selected overlay in the preview.
4. Change the scale with the right side scale slider.
5. Delete the selected clip.
6. Press Ctrl+Z and confirm the clip returns.

Each tested overlay stayed independent. Other overlays and the locked original track did not move.

## Export checks

The two direct Jianying MP4 exports are stored in `D:\Temp\jianying-solid-patch-ui-export-direct` during the audit. Both files opened successfully with ffprobe and contain 30 H.264 video frames at 1920 by 1080 plus AAC audio. Jianying adds about 21 ms of AAC encoder padding to this one second preview. That is visible in the stream metadata as 1.000 seconds of video and about 1.021 seconds of audio.

## Known interaction risk

A canvas corner handle can select the unlocked original video when an overlay overlaps it. Locking the original track before editing removes this risk. The report records this finding so future project generators can emit a locked base track by default.


## Additional audit notes

A second native pass reached `FMS_stretching_from_above_20261228` and exercised both visible overlays (`face-9.mov` and `face-8.mov`). Each overlay was selected from its own timeline row after locking `original.mp4`. Drag changed only the selected overlay position. The scale slider changed the selected scale and Ctrl+Z restored the prior scale. For `face-9`, delete and Ctrl+Z were also confirmed. The second overlay (`face-8`) had drag, scale and undo confirmed, but its delete action was blocked when Windows entered the lock screen. The final project was restored from the original draft backup before any release artifact was considered.

The remaining three projects are structurally present in the local Jianying draft store. The generated timelines contain 33 overlays for `FMS_busy_intersection_20261228`, 23 overlays for `FMS_crosswalk_red_car_20261228`, and 10 overlays for `FMS_stretching_from_above_20261228`. Native UI completion for the remaining projects still requires an unlocked desktop session.

