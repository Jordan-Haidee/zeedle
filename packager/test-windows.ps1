param([Parameter(Mandatory)][string]$Gui)
$ErrorActionPreference = 'Stop'
$installer = @(Get-ChildItem "target/dist/zeedle-$Gui-*-windows-*-setup.exe")
if ($installer.Count -ne 1) { throw "Expected one installer" }
$dir = Join-Path $env:RUNNER_TEMP "Install test $Gui"
$exe = if ($Gui -eq 'slint') { 'zeedle.exe' } else { "zeedle-$Gui.exe" }
$install = Start-Process $installer[0].FullName -WindowStyle Hidden -PassThru -Wait -ArgumentList @(
    '/VERYSILENT','/SUPPRESSMSGBOXES','/NORESTART',"/DIR=`"$dir`"","/LOG=`"$env:RUNNER_TEMP\setup.log`"")
if ($install.ExitCode) {
    Get-Content "$env:RUNNER_TEMP\setup.log" -Tail 35
    throw "Setup exited with $($install.ExitCode)"
}
try {
    $env:Path = "$env:SystemRoot\System32;$env:SystemRoot"
    $env:ZEEDLE_CONFIG_PATH = Join-Path $env:RUNNER_TEMP 'smoke-config.toml'
    foreach ($key in 'QT_PLUGIN_PATH','QML_IMPORT_PATH','QML2_IMPORT_PATH','QT_ROOT_DIR') {
        Remove-Item "Env:$key" -ErrorAction SilentlyContinue
    }
    & "$PSScriptRoot/window.ps1" -ExecutablePath (Join-Path $dir $exe)
    if ($Gui -eq 'nsh') {
        Push-Location crates/gui/nsh
        try {
            ./scripts/check-windows-window-constraints.ps1 -AppDirectory $dir
            ./scripts/check-windows-startup.ps1 -AppDirectory $dir
        } finally { Pop-Location }
    }
} finally {
    $uninstall = Start-Process (Join-Path $dir 'unins000.exe') -WindowStyle Hidden -PassThru -Wait -ArgumentList '/VERYSILENT','/NORESTART'
    if ($uninstall.ExitCode -or (Test-Path (Join-Path $dir $exe))) { throw "Uninstall failed" }
}
