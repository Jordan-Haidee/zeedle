param([string]$AppDirectory)
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public class StartupProbe {
  [StructLayout(LayoutKind.Sequential)] public struct Point { public int X, Y; }
  [StructLayout(LayoutKind.Sequential)] public struct MinMaxInfo { public Point Reserved, MaxSize, MaxPosition, MinTrackSize, MaxTrackSize; }
  [DllImport("user32.dll")] public static extern IntPtr SetThreadDpiAwarenessContext(IntPtr context);
  [DllImport("user32.dll")] public static extern uint GetDpiForWindow(IntPtr h);
  [DllImport("dwmapi.dll")] static extern int DwmGetWindowAttribute(IntPtr h, uint a, out int value, uint size);
  public static bool Presented(IntPtr h) { int cloak; Rect r; GetWindowRect(h,out r); DwmGetWindowAttribute(h,14,out cloak,4); return IsWindowVisible(h) && cloak == 0 && r.Right > -30000 && r.Bottom > -30000; }
  delegate bool Callback(IntPtr h, IntPtr p);
  [DllImport("user32.dll")] static extern bool EnumWindows(Callback cb, IntPtr p);
  [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr h, out uint id);
  [DllImport("user32.dll", CharSet=CharSet.Unicode)] static extern int GetClassName(IntPtr h, System.Text.StringBuilder name, int length);
  [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr h);
  [DllImport("user32.dll", EntryPoint="SendMessageW")] static extern IntPtr SendMessageRaw(IntPtr h, uint m, IntPtr w, IntPtr l);
  [DllImport("user32.dll", EntryPoint="GetClassLongPtrW")] static extern IntPtr GetClassLongPtr(IntPtr h, int index);
  [StructLayout(LayoutKind.Sequential)] public struct Rect { public int Left, Top, Right, Bottom; }
  [StructLayout(LayoutKind.Sequential)] public struct Info { public int Size; public Rect Monitor, Work; public uint Flags; }
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out Rect r);
  [DllImport("user32.dll")] public static extern bool GetClientRect(IntPtr h, out Rect r);
  [DllImport("user32.dll")] public static extern IntPtr MonitorFromWindow(IntPtr h, uint f);
  [DllImport("user32.dll")] public static extern bool GetMonitorInfo(IntPtr h, ref Info i);
  [DllImport("user32.dll")] public static extern bool PostMessage(IntPtr h, uint m, IntPtr w, IntPtr l);
  [DllImport("user32.dll", EntryPoint="SendMessageW")] static extern IntPtr SendMessageIcon(IntPtr h, uint m, UIntPtr w, IntPtr l);
  public static bool HasIcons(IntPtr h) {
    var large=SendMessageIcon(h,127,new UIntPtr(1),IntPtr.Zero);
    var small=SendMessageIcon(h,127,UIntPtr.Zero,IntPtr.Zero);
    // nsh's packaged Windows runner embeds its icon as the window class icon.
    var classLarge=GetClassLongPtr(h,-14); // GCLP_HICON
    var classSmall=GetClassLongPtr(h,-34); // GCLP_HICONSM
    return (large!=IntPtr.Zero || classLarge!=IntPtr.Zero) && (small!=IntPtr.Zero || classSmall!=IntPtr.Zero || classLarge!=IntPtr.Zero);
  }
  public static Point MinimumTrack(IntPtr h) {
    var info = new MinMaxInfo(); var size=Marshal.SizeOf<MinMaxInfo>(); var memory=Marshal.AllocHGlobal(size);
    try { Marshal.StructureToPtr(info,memory,false); SendMessageRaw(h,0x0024,IntPtr.Zero,memory); return Marshal.PtrToStructure<MinMaxInfo>(memory).MinTrackSize; }
    finally { Marshal.FreeHGlobal(memory); }
  }
  [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)] static extern IntPtr LoadLibraryEx(string file, IntPtr reserved, uint flags);
  [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)] static extern IntPtr FindResource(IntPtr module, IntPtr name, IntPtr type);
  [DllImport("kernel32.dll")] static extern bool FreeLibrary(IntPtr module);
  public static bool HasEmbeddedIcon(string exe) { var module=LoadLibraryEx(exe,IntPtr.Zero,2); if(module==IntPtr.Zero) return false; try { return FindResource(module,new IntPtr(1),new IntPtr(14))!=IntPtr.Zero; } finally { FreeLibrary(module); } }
  public static IntPtr Find(int id) {
    IntPtr found = IntPtr.Zero;
    EnumWindows(delegate(IntPtr h, IntPtr p) { uint pid; GetWindowThreadProcessId(h, out pid); var name = new System.Text.StringBuilder(128); GetClassName(h,name,128); if (pid == id && name.ToString() == "NshWindow") { found=h; return false; } return true; }, IntPtr.Zero);
    return found;
  }
}
'@
$appName = (Get-Content nsh.json -Raw | ConvertFrom-Json).name
# The package renames the runner to its executable name, so take it from the directory.
if (!$AppDirectory) { $AppDirectory = ".nsh/out/$appName" }
$executable = Get-ChildItem -LiteralPath $AppDirectory -Filter *.exe -File | Select-Object -First 1
if (!$executable) { throw "Missing packaged executable in $AppDirectory" }
$appPath = $executable.FullName
[void][StartupProbe]::SetThreadDpiAwarenessContext([IntPtr](-4))
$launched = [Diagnostics.Process]::Start($appPath)
$timer = [Diagnostics.Stopwatch]::StartNew()
$hidden = 0
$visible = $false
$handle = [IntPtr]::Zero
try {
  while ($timer.ElapsedMilliseconds -lt 15000) {
    $handle = [StartupProbe]::Find($launched.Id)
    if ($handle -ne [IntPtr]::Zero) {
      if ([StartupProbe]::Presented($handle)) { $visible = $true; break }
      $hidden++
    }
    Start-Sleep -Milliseconds 10
  }
  if (!$visible) { throw 'Packaged window never became visible' }
  $rect = New-Object StartupProbe+Rect
  $info = New-Object StartupProbe+Info
  $info.Size = [Runtime.InteropServices.Marshal]::SizeOf($info)
  [void][StartupProbe]::GetWindowRect($handle, [ref]$rect)
  [void][StartupProbe]::GetMonitorInfo([StartupProbe]::MonitorFromWindow($handle,2), [ref]$info)
  $dx = [Math]::Abs(($rect.Left+$rect.Right)-($info.Work.Left+$info.Work.Right))/2
  $dy = [Math]::Abs(($rect.Top+$rect.Bottom)-($info.Work.Top+$info.Work.Bottom))/2
  Start-Sleep -Milliseconds 150
  $hasIcons = [StartupProbe]::HasIcons($handle)
  $hasEmbeddedIcon = [StartupProbe]::HasEmbeddedIcon($appPath)
  $track = [StartupProbe]::MinimumTrack($handle)
  $dpi = [StartupProbe]::GetDpiForWindow($handle)
  $client = New-Object StartupProbe+Rect
  [void][StartupProbe]::GetClientRect($handle, [ref]$client)
  $frameWidth = ($rect.Right-$rect.Left)-($client.Right-$client.Left)
  $frameHeight = ($rect.Bottom-$rect.Top)-($client.Bottom-$client.Top)
  $minWidth = [Math]::Round(($track.X-$frameWidth) * 96.0 / $dpi)
  $minHeight = [Math]::Round(($track.Y-$frameHeight) * 96.0 / $dpi)
  [PSCustomObject]@{ HiddenSamples=$hidden; VisibleAfterMs=$timer.ElapsedMilliseconds; CenterErrorX=$dx; CenterErrorY=$dy; TaskbarIcons=$hasIcons; EmbeddedExeIcon=$hasEmbeddedIcon; MinimumTrackWidth=$minWidth; MinimumTrackHeight=$minHeight; Width=($rect.Right-$rect.Left); Height=($rect.Bottom-$rect.Top); Left=$rect.Left; Top=$rect.Top; WorkLeft=$info.Work.Left; WorkTop=$info.Work.Top; WorkRight=$info.Work.Right; WorkBottom=$info.Work.Bottom } | Format-List
  if ($hidden -eq 0 -or $dx -gt 4 -or $dy -gt 4 -or !$hasIcons -or !$hasEmbeddedIcon -or [Math]::Abs($minWidth-850) -gt 1 -or [Math]::Abs($minHeight-500) -gt 1) { throw 'Startup visibility, centering, icons, or minimum-size check failed' }
} finally {
  if ($handle -ne [IntPtr]::Zero) { [void][StartupProbe]::PostMessage($handle,16,[IntPtr]::Zero,[IntPtr]::Zero) }
  [void]$launched.WaitForExit(5000)
}
