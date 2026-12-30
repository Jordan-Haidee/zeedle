# Offscreen mouse/keyboard interaction checks. Never opens a visible window.
param([int]$Seconds = 20)

$env:PATH += ";F:\Qt\6.12.1\msvc2022_64\bin"
$env:QT_QPA_PLATFORM = "offscreen"
$env:QT_QPA_FONTDIR = "C:\Windows\Fonts"
$out = Join-Path $PSScriptRoot "..\target"
New-Item -ItemType Directory -Force -Path $out | Out-Null
$report = Join-Path $out "interaction-report.txt"
Remove-Item $report -ErrorAction SilentlyContinue
$env:ZEEDLE_TEST = "1"
$env:ZEEDLE_TEST_LOG = $report

$exe = Join-Path $PSScriptRoot "..\target\debug\zeedle-qt.exe"
$process = Start-Process -FilePath $exe -PassThru -WindowStyle Hidden -RedirectStandardError (Join-Path $out "interaction-stderr.log") -RedirectStandardOutput (Join-Path $out "interaction-stdout.log")
if (-not $process.WaitForExit($Seconds * 1000)) {
    Write-Output "TIMEOUT - stopping process"
    $process.Kill()
    $process.WaitForExit()
}
Write-Output "EXIT=$($process.ExitCode)"
Write-Output "--- interaction report ---"
if (Test-Path $report) { Get-Content $report } else { Write-Output "MISSING REPORT" }
Write-Output "--- errors ---"
Get-Content (Join-Path $out "interaction-stderr.log") -Tail 25
