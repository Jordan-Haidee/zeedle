param(
    [Parameter(Mandatory = $true)]
    [string]$ExecutablePath,
    [int]$TimeoutSeconds = 30
)

$ErrorActionPreference = 'Stop'
$exe = (Resolve-Path -LiteralPath $ExecutablePath).Path

Add-Type @'
using System;
using System.Runtime.InteropServices;

public static class ZeedleWindowProbe {
    public delegate bool EnumWindowsProc(IntPtr handle, IntPtr state);
    [StructLayout(LayoutKind.Sequential)]
    public struct Rect { public int Left, Top, Right, Bottom; }

    [DllImport("user32.dll")] static extern bool EnumWindows(EnumWindowsProc callback, IntPtr state);
    [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr handle, out uint processId);
    [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr handle);
    [DllImport("user32.dll")] static extern bool GetWindowRect(IntPtr handle, out Rect rect);

    public static IntPtr FindVisibleWindow(uint expectedProcessId) {
        IntPtr found = IntPtr.Zero;
        EnumWindows((handle, state) => {
            uint processId;
            GetWindowThreadProcessId(handle, out processId);
            if (processId != expectedProcessId || !IsWindowVisible(handle)) return true;
            Rect rect;
            if (GetWindowRect(handle, out rect)
                && rect.Right - rect.Left >= 800 && rect.Bottom - rect.Top >= 450) {
                found = handle;
                return false;
            }
            return true;
        }, IntPtr.Zero);
        return found;
    }

    public static Rect Bounds(IntPtr handle) {
        Rect rect;
        GetWindowRect(handle, out rect);
        return rect;
    }
}
'@

$process = Start-Process -FilePath $exe -WorkingDirectory $env:TEMP -PassThru
try {
    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    $window = [IntPtr]::Zero
    while ([DateTime]::UtcNow -lt $deadline) {
        $process.Refresh()
        if ($process.HasExited) { throw "Zeedle exited before showing a window (exit $($process.ExitCode))" }
        $window = [ZeedleWindowProbe]::FindVisibleWindow([uint32]$process.Id)
        if ($window -ne [IntPtr]::Zero) { break }
        Start-Sleep -Milliseconds 250
    }
    if ($window -eq [IntPtr]::Zero) { throw "No visible Zeedle window appeared within $TimeoutSeconds seconds" }
    $bounds = [ZeedleWindowProbe]::Bounds($window)
    $width = $bounds.Right - $bounds.Left
    $height = $bounds.Bottom - $bounds.Top
    if ($width -lt 850 -or $height -lt 500) { throw "Window is too small: ${width}x${height}" }
    Start-Sleep -Seconds 3
    if ($process.HasExited) { throw "App exited during startup" }
    Write-Output "PASS visible Zeedle window: ${width}x${height}"
}
finally {
    $process.Refresh()
    if (-not $process.HasExited) {
        Stop-Process -Id $process.Id -Force
        $process.WaitForExit()
    }
}
