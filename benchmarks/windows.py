"""Windows benchmark. Run on an unlocked desktop with the installed players closed."""
import argparse
import ctypes as c
from ctypes import wintypes as w
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import tomllib

import psutil
from PIL import ImageGrab
from pycaw.pycaw import AudioUtilities, IAudioMeterInformation

user = c.windll.user32
user.SetProcessDPIAware()
callback = c.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
clock = time.perf_counter
ICED = {"iced": "tiny-skia", "iced-tiny-skia": "tiny-skia", "iced-wgpu": "wgpu"}
GUIS = ["slint", "cpui", "iced", "gpui", "qt", "rune", "nsh", "egui"]


def window(pid):
    matches = []

    @callback
    def visit(hwnd, _):
        owner = w.DWORD()
        user.GetWindowThreadProcessId(hwnd, c.byref(owner))
        if owner.value == pid and user.IsWindowVisible(hwnd) and not user.IsIconic(hwnd):
            rect = w.RECT()
            user.GetClientRect(hwnd, c.byref(rect))
            cloaked = w.DWORD()
            c.windll.dwmapi.DwmGetWindowAttribute(hwnd, 14, c.byref(cloaked), 4)
            if not cloaked.value and rect.right >= 600 and rect.bottom >= 350:
                matches.append(hwnd)
        return True

    user.EnumWindows(visit, 0)
    return matches[0] if matches else None


def client(hwnd):
    origin, rect = w.POINT(), w.RECT()
    user.ClientToScreen(hwnd, c.byref(origin))
    user.GetClientRect(hwnd, c.byref(rect))
    return origin.x, origin.y, origin.x + rect.right, origin.y + rect.bottom


def fit(hwnd, activate=True):
    scale = user.GetDpiForWindow(hwnd) / 96
    x, y, r, b = client(hwnd)
    frame = w.RECT()
    user.GetWindowRect(hwnd, c.byref(frame))
    width = round(900 * scale) + frame.right - frame.left - (r - x)
    height = round(510 * scale) + frame.bottom - frame.top - (b - y)
    user.SetWindowPos(hwnd, 0, (user.GetSystemMetrics(0) - width) // 2,
                      (user.GetSystemMetrics(1) - height) // 2, width, height, 0 if activate else 0x14)
    if activate:
        user.SetForegroundWindow(hwnd)


def meters(process):
    ids = {p.pid for p in [process, *process.children(recursive=True)]}
    return [s._ctl.QueryInterface(IAudioMeterInformation)
            for s in AudioUtilities.GetAllSessions() if s.ProcessId in ids]


def sample(process):
    cpu = rss = 0
    children = process.children(recursive=True)
    for p in [process, *children]:
        with p.oneshot():
            t = p.cpu_times()
            cpu += t.user + t.system
            rss += p.memory_info().rss
    return cpu, rss / 2**20, len(children)


def measure(process, audio):
    start = clock()
    initial = sample(process)[0]
    memory, audible, child_counts = [], 0, set()
    for i in range(1, 81):
        time.sleep(max(0, start + i / 4 - clock()))
        cpu, mib, n = sample(process)
        memory.append(mib)
        child_counts.add(n)
        audible += int(any(m.GetPeakValue() > 0 for m in audio))
    elapsed = clock() - start
    if audible < 60 or len(child_counts) != 1 or elapsed > 20.25:
        raise RuntimeError((audible, child_counts, elapsed))
    return dict(seconds=round(elapsed, 4), cpu_pct=round(100 * (cpu-initial) / elapsed / psutil.cpu_count(), 3),
                working_set_mib=round(sum(memory)/len(memory), 2), audible=audible,
                children=child_counts.pop())


def trial(gui, args, folder, run):
    frontend = "iced" if gui in ICED else gui
    exe = args.root / ("zeedle-" + frontend) / ("zeedle.exe" if gui == "slint" else f"zeedle-{frontend}.exe")
    if any(p.info["name"] == exe.name for p in psutil.process_iter(["name"])):
        raise RuntimeError("Close existing " + exe.name)
    config = folder / "config.toml"
    config.write_text(f"""song_dir = "{args.track.parent.as_posix()}"
current_song_path = "{args.track.as_posix()}"
progress = 0.0
play_mode = "Random"
sort_key = "BySinger"
sort_ascending = false
lang = "zh"
light_ui = true
follow_system_theme = false
volume = 0.05
show_spectrum = true
current_page = 0
sidebar_expanded = false
gallery_viewport_y = 0.0
close_to_tray = false
check_for_updates = false
""", encoding="utf-8")
    env = dict(os.environ, ZEEDLE_CONFIG_PATH=str(config))
    startup = None
    if gui in ICED:
        env["ICED_BACKEND"] = ICED[gui]
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = 4  # SW_SHOWNOACTIVATE
    hwnd = None
    start = clock()
    proc = subprocess.Popen([str(exe)], cwd=exe.parent, env=env, startupinfo=startup)
    try:
        while not (hwnd := window(proc.pid)):
            if proc.poll() is not None or clock()-start > 20:
                raise RuntimeError("No window")
            time.sleep(0.005)
        ms = round(1000*(clock()-start), 1)
        process = psutil.Process(proc.pid)
        fit(hwnd, activate=gui not in ICED)
        time.sleep(3)
        x, y, r, b = client(hwnd)
        if run == 0:
            return dict(gui=gui, run=run, startup_ms=ms)
        for msg, data in [(256, 0x390001), (257, 0xc0390001)]:
            user.PostMessageW(hwnd, msg, 32, data)
            time.sleep(0.04)
        deadline = clock()+6
        while True:
            audio = meters(process)
            if any(m.GetPeakValue() > 0 for m in audio):
                break
            if clock() > deadline:
                raise RuntimeError("No audio signal")
            time.sleep(0.05)
        stats = measure(process, audio)
        if args.screens and gui not in ICED and user.GetAncestor(user.WindowFromPoint(w.POINT((x+r)//2, (y+b)//2)), 2) == hwnd:
            ImageGrab.grab(bbox=client(hwnd)).save(args.screens / f"{gui}-{run}.png")
        result = dict(gui=gui, run=run, startup_ms=ms, width=r-x, height=b-y,
                    dpi=user.GetDpiForWindow(hwnd), **stats)
    finally:
        if hwnd:
            user.PostMessageW(hwnd, 16, 0, 0)
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait()
    saved = tomllib.loads(config.read_text(encoding="utf-8"))
    result["saved_progress"] = round(saved["progress"], 2)
    result["same_file"] = Path(saved["current_song_path"]) == args.track
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("track", type=Path)
    parser.add_argument("--root", type=Path, default=Path("F:/"))
    parser.add_argument("--guis", nargs="+", choices=[*dict.fromkeys([*GUIS, *ICED])], default=GUIS)
    parser.add_argument("--runs", type=int, nargs="+", default=[0,1,2,3])
    parser.add_argument("--screens", type=Path, help="Desktop captures for non-Iced frontends only")
    args = parser.parse_args()
    args.track = args.track.resolve(strict=True)
    with tempfile.TemporaryDirectory() as temp:
        for run in args.runs:
            shift = (2 * max(0, run-1)) % len(args.guis)
            for gui in args.guis[shift:] + args.guis[:shift]:
                try:
                    result = trial(gui, args, Path(temp), run)
                    print(json.dumps(result), flush=True)
                except Exception as error:
                    print(json.dumps(dict(gui=gui, run=run, error=str(error))), flush=True)
                time.sleep(1)

