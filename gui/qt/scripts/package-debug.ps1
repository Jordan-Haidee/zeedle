param(
    [string]$QtBin = "F:\Qt\6.12.1\msvc2022_64\bin",
    [string]$OutputDirectory = "target\dist\debug"
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$exe = Join-Path $repo "target\debug\zeedle-qt.exe"
$windeployqt = Join-Path $QtBin "windeployqt.exe"
$output = Join-Path $repo $OutputDirectory

if (-not (Test-Path -LiteralPath $exe)) {
    throw "Debug executable not found: $exe. Build it first with cargo build."
}
if (-not (Test-Path -LiteralPath $windeployqt)) {
    throw "windeployqt not found: $windeployqt. Pass the Qt bin directory with -QtBin."
}

New-Item -ItemType Directory -Force -Path $output | Out-Null
Copy-Item -LiteralPath $exe -Destination $output -Force

& $windeployqt --no-translations --qmldir (Join-Path $repo "src\qml") (Join-Path $output "zeedle-qt.exe")
if ($LASTEXITCODE -ne 0) {
    throw "windeployqt failed with exit code $LASTEXITCODE"
}

Write-Output "Debug package created at: $output"
