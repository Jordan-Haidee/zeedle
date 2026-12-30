# Offscreen backend smoke check: scan a generated WAV and verify rodio state.
param([int]$Seconds = 20)

$env:PATH += ";F:\Qt\6.12.1\msvc2022_64\bin"
$env:QT_QPA_PLATFORM = "offscreen"
$env:QT_QPA_FONTDIR = "C:\Windows\Fonts"
$out = Join-Path $PSScriptRoot "..\target"
$music = Join-Path $out "smoke-music"
node (Join-Path $PSScriptRoot "gen-wav.js") $music | Out-Null
$report = Join-Path $out "smoke-report.txt"
Remove-Item $report -ErrorAction SilentlyContinue
$env:ZEEDLE_SMOKE = "1"
$env:ZEEDLE_SMOKE_DIR = $music
$env:ZEEDLE_TEST_LOG = $report

$exe = Join-Path $PSScriptRoot "..\target\debug\zeedle-qt.exe"
$process = Start-Process -FilePath $exe -PassThru -WindowStyle Hidden -RedirectStandardError (Join-Path $out "smoke-stderr.log") -RedirectStandardOutput (Join-Path $out "smoke-stdout.log")
if (-not $process.WaitForExit($Seconds * 1000)) {
    Write-Output "TIMEOUT - stopping process"
    $process.Kill()
    $process.WaitForExit()
}
Write-Output "EXIT=$($process.ExitCode)"
Write-Output "--- smoke report ---"
if (Test-Path $report) { Get-Content $report } else { Write-Output "MISSING REPORT" }
Write-Output "--- errors ---"
Get-Content (Join-Path $out "smoke-stderr.log") -Tail 20
