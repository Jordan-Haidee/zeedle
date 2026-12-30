param(
    [string]$QtBin = "F:\Qt\6.12.1\msvc2022_64\bin",
    [string]$OutputDirectory = "target\dist\release-cpu"
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$exe = Join-Path $repo "target\x86_64-pc-windows-msvc\release\zeedle-qt.exe"
$windeployqt = Join-Path $QtBin "windeployqt.exe"
$output = Join-Path $repo $OutputDirectory

$env:PATH = "$QtBin;$env:PATH"
& cargo build --release --target x86_64-pc-windows-msvc
if ($LASTEXITCODE -ne 0) { throw "Release build failed with exit code $LASTEXITCODE" }
if (-not (Test-Path -LiteralPath $windeployqt)) { throw "windeployqt not found: $windeployqt" }

if (Test-Path -LiteralPath $output) {
    $resolvedOutput = (Resolve-Path -LiteralPath $output).Path
    $distRoot = (Resolve-Path (Join-Path $repo "target\dist")).Path
    if (-not $resolvedOutput.StartsWith($distRoot, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to clean output outside target\dist: $resolvedOutput"
    }
    Remove-Item -LiteralPath $resolvedOutput -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $output | Out-Null
Copy-Item -LiteralPath $exe -Destination $output -Force
& $windeployqt --no-translations --no-opengl-sw --no-system-d3d-compiler --no-system-dxc-compiler --skip-plugin-types "iconengines,networkinformation,qmltooling,tls" --exclude-plugins "qgif,qico,qjpeg" --qmldir (Join-Path $repo "src\qml") (Join-Path $output "zeedle-qt.exe")
if ($LASTEXITCODE -ne 0) { throw "windeployqt failed with exit code $LASTEXITCODE" }

$exeSize = (Get-Item (Join-Path $output "zeedle-qt.exe")).Length
$packageSize = (Get-ChildItem $output -Recurse -File | Measure-Object -Property Length -Sum).Sum
Write-Output ("Release exe: {0:N2} MiB" -f ($exeSize / 1MB))
Write-Output ("Package: {0:N2} MiB ({1})" -f ($packageSize / 1MB), $output)
