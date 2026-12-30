# Packages the Windows app, keeping its "Zeedle NSH" display name while naming
# the executable zeedle-nsh.exe. nsh names both from nsh.json `name`, so the
# runner is renamed and the generated Inno Setup script's references to it are
# rewritten before the installer is compiled again.
param(
  [string]$Entry = "App.tsx",
  [string]$Executable = "zeedle-nsh",
  [string]$Out = ".nsh/out"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
  nsh package $Entry --target windows
  if ($LASTEXITCODE -ne 0) { throw "nsh package failed" }

  $appName = (Get-Content nsh.json -Raw | ConvertFrom-Json).name
  $dir = Join-Path $Out $appName
  $oldExe = Join-Path $dir "$appName.exe"
  $newExe = Join-Path $dir "$Executable.exe"
  if (!(Test-Path -LiteralPath $oldExe)) { throw "Missing executable: $oldExe" }
  Move-Item -LiteralPath $oldExe -Destination $newExe -Force

  $iss = Join-Path $Out "$appName.iss"
  $script = (Get-Content -LiteralPath $iss -Raw).Replace("$appName.exe", "$Executable.exe")
  # An upgrade from the old executable name leaves the old file behind.
  $script = $script.Replace(
    "Type: filesandordirs; Name: `"{app}\nsh`"",
    "Type: filesandordirs; Name: `"{app}\nsh`"`nType: files; Name: `"{app}\$appName.exe`"")
  Set-Content -LiteralPath $iss -Value $script -NoNewline

  $iscc = (Get-Command ISCC.exe -ErrorAction Stop).Source
  & $iscc /Q "/O$Out" $iss
  if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed on $iss" }
} finally {
  Pop-Location
}
