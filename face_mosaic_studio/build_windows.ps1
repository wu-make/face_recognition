$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Get-Command pyinstaller -ErrorAction SilentlyContinue)) {
    python -m pip install --upgrade pyinstaller
}

Remove-Item -LiteralPath "build", "dist" -Recurse -Force -ErrorAction SilentlyContinue
python -m PyInstaller --noconfirm --clean FaceMosaicStudio.spec
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed with exit code $LASTEXITCODE"
}

$bundle = Join-Path $PSScriptRoot "dist"
$executable = Join-Path $bundle "FaceMosaicStudio.exe"
if (-not (Test-Path $executable)) {
    throw "PyInstaller did not create FaceMosaicStudio.exe"
}

$ffmpegCommand = Get-Command ffmpeg -ErrorAction SilentlyContinue
if (-not $ffmpegCommand -or -not (Test-Path $ffmpegCommand.Source)) {
    throw "ffmpeg.exe is required so exported MP4, AVI and MKV files can retain source audio"
}
Copy-Item -LiteralPath $ffmpegCommand.Source -Destination (Join-Path $bundle "ffmpeg.exe") -Force
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "releases\FFmpeg-LICENSE.txt") -Destination (Join-Path $bundle "FFmpeg-LICENSE.txt") -Force

$readme = @(
    "Face Mosaic Studio",
    "",
    "Double-click FaceMosaicStudio.exe to start.",
    "Videos are processed locally and are not uploaded.",
    "Default backend is CPU and no GPU is required.",
    "Optional backends can be selected with FACE_MOSAIC_BACKEND=cuda or openvino.",
    "Low-confidence face candidates use CPU body-context verification by default.",
    "Set FACE_MOSAIC_VERIFY_LOW_FACES=0 on very slow CPUs to disable it.",
    "The preview uses a bounded frame cache and ordered seek packets so timeline dragging follows the processed frames.",
    "Playback speed is based on the source FPS. A 30 fps video at 2x targets 60 fps.",
    "The three action buttons stay fixed at the bottom of the sidebar while settings scroll.",
    "ffmpeg.exe is included so MP4, AVI and MKV exports retain the source audio.",
    "See FFmpeg-LICENSE.txt for the bundled third-party license notice.",
    "For background smoke tests: FaceMosaicStudio.exe --headless-preview INPUT --seek-frames 0,30,60.",
    "Headless export: FaceMosaicStudio.exe --headless-export INPUT OUTPUT --frames 60 --detection-interval 15."
) -join [Environment]::NewLine
Set-Content -LiteralPath (Join-Path $bundle "使用说明.txt") -Value $readme -Encoding UTF8

$zip = Join-Path $PSScriptRoot "dist\FaceMosaicStudio-windows-x64.zip"
Remove-Item -LiteralPath $zip -Force -ErrorAction SilentlyContinue
Compress-Archive -Path $executable, (Join-Path $bundle "ffmpeg.exe"), (Join-Path $bundle "FFmpeg-LICENSE.txt"), (Join-Path $bundle "使用说明.txt") -DestinationPath $zip -CompressionLevel Optimal
Write-Host "Created $zip"

