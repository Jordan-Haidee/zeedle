param([ValidateSet("debug", "release")] [string]$Profile = "debug")
$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    $exe = "target/$Profile/zeedle-rune.exe"
    $output = "target/offscreen/$Profile"
    New-Item -ItemType Directory -Path $output -Force | Out-Null

    function Test-ZeedleScene {
        param($Scene, $Theme, $Size, $Scale, $Key, [switch]$Replay)
        $base = "$output/$Scene-$Theme-$Size-$Scale"
        $options = @("--settle")
        if ($Replay) {
            $base += "-replay"
            $options = @("--script", "scripts/replay.json", "--frames", "90")
        }
        & $exe --scene $Scene --theme $Theme --size $Size --scale $Scale --tree "$base.json" --snap "$base.png" @options | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "Rune failed for $base" }
        $tree = Get-Content -Raw -LiteralPath "$base.json" -Encoding utf8 | ConvertFrom-Json
        if (-not ($tree.elements.path -match "/$Key$")) { throw "Missing $Key in $base" }
        if ((Get-Item "$base.png").Length -lt 1024) { throw "Empty screenshot for $base" }
        if ($Scene -eq "gallery") {
            $count = @($tree.elements.path -match '/song-row-\d+$').Count
            if ($count -lt 10 -or $count -gt 45) { throw "Unexpected visible row count $count" }
        }
        if ($Replay) {
            $sidebar = $tree.elements | Where-Object path -Match '/sidebar$'
            $play = $tree.elements | Where-Object path -Match '/control-play-pause$'
            if ($sidebar.rect[2] -ne 200 -or $play.label -ne "暂停") { throw "Replay did not reach expanded Chinese playback" }
        }
    }

    Test-ZeedleScene gallery dark 900x510 1 control-play-pause
    Test-ZeedleScene gallery light 900x510 1 control-play-pause -Replay
    Test-ZeedleScene playing dark 900x510 1.2 spectrum
    Test-ZeedleScene search dark 850x500 1 song-search
    Test-ZeedleScene lines light 850x500 1 lyric-active
    Test-ZeedleScene settings dark 900x510 1 language-zh
    Test-ZeedleScene about light 900x510 1 screen-4
    Test-ZeedleScene editor dark 900x510 1 editor
    Test-ZeedleScene zh light 900x510 2 progress-seek
    if ($env:OS -eq "Windows_NT") {
        # Compare identical content on the same machine to avoid depending on a specific font revision.
        $reference = "$output/direct-write.png"
        & $exe --scene gallery --theme dark --size 900x510 --scale 1 --settle --font-smoothing direct-write --snap $reference | Out-Host
        if ($LASTEXITCODE -ne 0 -or (Get-FileHash $reference).Hash -ne (Get-FileHash "$output/gallery-dark-900x510-1.png").Hash) {
            throw "Windows title and gallery text differ from the DirectWrite reference"
        }
    }
    Write-Output "Offscreen checks passed in $output"
} finally {
    Pop-Location
}
