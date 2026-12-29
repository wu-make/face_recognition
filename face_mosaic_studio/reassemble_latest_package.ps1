param(
    [string]$PartsDirectory = (Join-Path $PSScriptRoot 'releases'),
    [string]$Output = (Join-Path $PSScriptRoot 'FaceMosaicStudio-windows-x64.zip')
)
$ErrorActionPreference = 'Stop'
$parts = Get-ChildItem -LiteralPath $PartsDirectory -Filter 'FaceMosaicStudio-windows-x64.zip.*' |
    Where-Object { $_.Name -match '\.zip\.\d{3}$' } |
    Sort-Object Name
if ($parts.Count -eq 0) { throw "No package parts found in $PartsDirectory" }
if (Test-Path -LiteralPath $Output) { Remove-Item -LiteralPath $Output -Force }
$outStream = [System.IO.File]::Open($Output, [System.IO.FileMode]::CreateNew)
try {
    foreach ($part in $parts) {
        $inStream = [System.IO.File]::OpenRead($part.FullName)
        try { $inStream.CopyTo($outStream) } finally { $inStream.Dispose() }
    }
} finally { $outStream.Dispose() }
$hash = (Get-FileHash -LiteralPath $Output -Algorithm SHA256).Hash.ToLowerInvariant()
$expected = '4812a0446bf18912542ed7a9ba8ce1e21f6b640cfee7eac48911bbb52e4a5f42'
if ($hash -ne $expected) { throw "SHA-256 mismatch. Expected $expected, got $hash" }
Write-Host "Reassembled $Output"
Write-Host "SHA-256 $hash"

