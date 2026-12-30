# Offscreen screenshot harness. Never opens a visible window.
param([int]$Seconds = 20)

$env:PATH += ";F:\Qt\6.12.1\msvc2022_64\bin"
$env:QT_QPA_PLATFORM = "offscreen"
$env:QT_QPA_FONTDIR = "C:\Windows\Fonts"
$shots = Join-Path $PSScriptRoot "..\target\shots"
New-Item -ItemType Directory -Force -Path $shots | Out-Null
$env:ZEEDLE_SHOT_DIR = $shots

$exe = Join-Path $PSScriptRoot "..\target\debug\zeedle-qt.exe"
$process = Start-Process -FilePath $exe -PassThru -WindowStyle Hidden -RedirectStandardError (Join-Path $shots "stderr.log") -RedirectStandardOutput (Join-Path $shots "stdout.log")
if (-not $process.WaitForExit($Seconds * 1000)) {
    Write-Output "TIMEOUT - stopping process"
    $process.Kill()
    $process.WaitForExit()
}
Write-Output "EXIT=$($process.ExitCode)"
Get-Content (Join-Path $shots "stderr.log") -Tail 60
Get-ChildItem $shots -Filter "*.png" | Select-Object Name, Length | Format-Table -AutoSize
