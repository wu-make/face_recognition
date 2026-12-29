param(
    [string]$PartsDirectory = $PSScriptRoot,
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
$expected = '5330c706b276c07e92826952cabbe125efac2dd3dcae0ef5d45b0d84a327b0c2'
if ($hash -ne $expected) { throw "SHA-256 mismatch. Expected $expected, got $hash" }
Write-Host "Reassembled $Output"
Write-Host "SHA-256 $hash"
