# Windows export playback validation

Test date 2026-12-29 UTC

The three samples were produced by the final EXE package and then played with `ffplay -autoexit -nodisp`. Each file was also decoded completely with ffmpeg using the video and audio streams. No decoder errors, early termination or playback failures occurred.

## Results

| Format | Frames | Video duration | Audio duration | Sync delta | Decode | ffplay |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| MP4 | 30 | 1.000000 s | 1.021655 s | 21.655 ms | pass | pass |
| AVI | 30 | 1.000000 s | 1.021678 s | 21.678 ms | pass | pass |
| MKV | 30 | 1.000000 s | 1.021000 s | 21.000 ms | pass | pass |

AAC encoder padding accounts for roughly 21 ms of audio beyond the one-second video clock. The largest measured delta is 21.678 ms, below the 50 ms review threshold.

## Black-frame check

The first, middle and final decoded video frames were sampled with OpenCV. Mean luma stayed around 116.6–117.3 and the proportion of near-black pixels stayed below 0.015% in every sample. This is consistent with normal dark details in the scene and does not indicate a black-screen tail or blank export.

| Format | Sample frames | Maximum near-black ratio |
| --- | --- | ---: |
| MP4 | 0, 15, 29 | 0.0149% |
| AVI | 0, 15, 29 | 0.0142% |
| MKV | 0, 15, 29 | 0.0149% |

## Stutter and frame continuity

The decoder consumed all 30 video frames for each format without an error. `ffplay` exited normally after reaching the end of each file. AVI was additionally checked for the fixed-rate behavior introduced in the export fix, and it retained 30 frames at 30 fps.

Matroska may omit `duration` and `nb_frames` stream metadata. Its frame count was therefore verified with `ffprobe -count_frames`, and the 1.000 s video clock was reconstructed from the final packet PTS and packet duration.
