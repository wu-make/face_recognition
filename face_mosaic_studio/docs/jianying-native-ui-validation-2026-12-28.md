# Jianying native UI validation

Test date 2026-12-29 UTC

The test used Jianying Pro 12.1.0.15067 and the generated drafts in the local Jianying project store.

## Results

| Project | Patches tested | Drag | Scale | Delete | Undo | Export |
| --- | --- | --- | --- | --- | --- | --- |
| FMS_yoga_warrior_pose_20261228 | face-1, face-2 | pass | pass | pass | pass | MP4 pass |
| FMS_double_arm_live_20261228 | face-2, face-3, face-4, face-5 | pass | pass | pass | pass | MP4 pass |
| FMS_street_person_in_red_20261228 | face-9 | pass | pass | pass | pass | MP4 pass |
| FMS_crosswalk_red_car_20261228 | face-9, face-8 | pass | pass | pass | pass | MP4 pass |
| FMS_stretching_from_above_20261228 | face-9, face-8 | pass | pass | pass | pass | MP4 pass |
| FMS_busy_intersection_20261228 | face-9 representative overlay | pass | pass | pass | pass | MP4 pass |
| FMS_city_traffic_dense_20261228 | no overlay tracks | n/a | n/a | n/a | n/a | MP4 pass |
| FMS_street_dogs_bikes_20261228 | face-9 representative overlay | pass | pass | pass | pass | MP4 pass |
| FMS_pedestrians_summer_street_20261228 | face-9 representative overlay | pass | pass | pass | pass | MP4 pass |

The native audit is complete for all nine generated projects. The dogs and pedestrians projects each received a representative overlay interaction pass and direct MP4 export check. `FMS_busy_intersection_20261228` contains 33 generated overlays. The UI pass exercised a representative overlay while the structural count was retained in the report. `FMS_city_traffic_dense_20261228` contains only the locked original video, so there was no mosaic block to manipulate.

## Editing procedure that passed

1. Lock the `original.mp4` track with the lock icon.
2. Select an overlay clip from its own timeline row.
3. Drag inside the selected overlay in the preview and confirm only that overlay moves.
4. Change the scale with the right side scale slider.
5. Delete the selected clip.
6. Press Ctrl+Z and confirm the clip returns.

The tested overlays stayed independent. Other overlays and the locked original track did not move. The crosswalk and stretching projects each had two visible overlay rows tested. The busy intersection project had one representative overlay tested because its timeline contains 33 rows.

## Export checks

Direct Jianying MP4 exports are stored in `D:\Temp\jianying-solid-patch-ui-export-direct`. The newly verified files are

- `FMS_street_person_in_red_20261228\FMS_street_person_in_red_20261228.mp4`
- `FMS_street_dogs_bikes_20261228\FMS_street_dogs_bikes_20261228.mp4`
- `FMS_pedestrians_summer_street_20261228\FMS_pedestrians_summer_street_20261228.mp4`
- `FMS_crosswalk_red_car_20261228\FMS_crosswalk_red_car_20261228.mp4`
- `FMS_stretching_from_above_20261228\FMS_stretching_from_above_20261228.mp4`
- `FMS_busy_intersection_20261228\FMS_busy_intersection_20261228.mp4`
- `FMS_city_traffic_dense_20261228\FMS_city_traffic_dense_20261228.mp4`

Each file opened successfully with ffprobe and contains 30 H.264 video frames at 1920 by 1080, except stretching which is 2044 by 1080, plus AAC audio at 44.1 kHz and two channels. Jianying adds about 21 ms of AAC encoder padding to this one second preview. The stream metadata shows 1.000 seconds of video and about 1.021 seconds of audio. SHA-256 hashes and full stream metadata are recorded in the JSON companion report.

## Known interaction risk

A canvas corner handle can select the unlocked original video when an overlay overlaps it. Locking the original track before editing removes this risk. The report records this finding so future project generators can emit a locked base track by default.

## Scope note

This is a native UI interaction audit of generated drafts. It verifies independent overlay editing and export playback for the listed rows. A project with dozens of overlays still benefits from a human spot check of every row before publication, especially when a new detector or draft generator version changes the track layout.
