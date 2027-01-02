# Face Mosaic Studio v7

This release contains the ordered timeline-drag preview fix and source-FPS playback-clock fix.

- Windows package ZIP SHA-256 `a86f00393b5674368ae22f71749e76cb08d70293cd54358ddbd095023189cddb`
- ZIP size `77481009` bytes
- Download parts `78`
- EXE SHA-256 `be709e3b63de8ef505fcbb88db12d0c0e76451b444dfe3affaa49ba394d928a8`
- Unit and compile checks passed in CI
- Regression report `docs/preview-drag-clock-regression-2027-01-02.md`

The ZIP contains the EXE, ffmpeg, the license notice and a quick-start file. The preview drag session keeps ordered intermediate frames, release performs an authoritative seek, and Space invalidates in-flight frames while paused.
