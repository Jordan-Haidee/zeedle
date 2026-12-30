# Inputs come from package.py, which owns the fresh staging directory.
$ErrorActionPreference = "Stop"
$stage = $env:STAGE
$exe = Join-Path $stage $env:EXE
if (!(Test-Path -LiteralPath $exe -PathType Leaf)) { throw "Missing $exe" }
if ($env:GUI -eq "qt") {
    $deploy = Join-Path $env:QT_ROOT_DIR "bin\windeployqt.exe"
    & $deploy --release --no-translations --no-compiler-runtime --qmldir crates/gui/qt/src/qml $exe
    if ($LASTEXITCODE) { throw "windeployqt failed" }
    if (!(Test-Path "$stage\platforms\qwindows.dll")) { throw "Missing Qt Windows plugin" }
}

# Ship the CRT beside the executable, including on machines without Visual Studio.
$programs = [Environment]::GetFolderPath('ProgramFilesX86')
$vswhere = Join-Path $programs 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products '*' -property installationPath
$runtime = Get-ChildItem "$vs\VC\Redist\MSVC\*\$env:ARCH\Microsoft.VC*.CRT" -Directory |
    Sort-Object FullName -Descending | Select-Object -First 1
if (!$runtime) { throw "No MSVC $env:ARCH redistributable in $vs" }
Copy-Item "$($runtime.FullName)\*.dll" -Destination $stage -Force
foreach ($file in 'msvcp140.dll','vcruntime140.dll','vcruntime140_1.dll') {
    if (!(Test-Path "$stage\$file")) { throw "Missing $file" }
}
Copy-Item -LiteralPath $env:NOTICES -Destination "$stage\LICENSE.txt" -Force
$icon = switch ($env:GUI) {
    cpui { 'crates/gui/cpui/src/assets/icon.ico' }
    gpui { 'crates/gui/gpui/assets/icon.ico' }
    qt { 'crates/gui/qt/assets/zeedle.ico' }
    default { 'crates/gui/slint/ui/cover.ico' }
}
Copy-Item $icon "$stage\zeedle.ico"
$iscc = Join-Path $programs 'Inno Setup 6\ISCC.exe'
if (!(Test-Path $iscc)) { $iscc = (Get-Command ISCC.exe).Source }
$arch = if ($env:ARCH -eq 'arm64') { 'arm64' } else { 'x64compatible' }
& $iscc /Qp "/DGui=$env:GUI" "/DProduct=$env:TITLE" "/DVersion=$env:VERSION" "/DExeName=$env:EXE" `
    "/DAllowed=$arch" "/DPayload=$stage" "/O$(Split-Path $env:OUTPUT)" `
    "/F$([IO.Path]::GetFileNameWithoutExtension($env:OUTPUT))" "$PSScriptRoot\zeedle.iss"
if ($LASTEXITCODE) { throw "Inno Setup failed" }
