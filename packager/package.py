"""Build one native installer from the repository root. Requires Python 3.11+."""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "packager"
DIST = ROOT / "target/dist"
NAMES = dict(slint="Slint", cpui="CPUI", iced="Iced", gpui="GPUI", qt="Qt", rune="Rune", nsh="NSH", egui="egui")
VERSION = tomllib.loads((ROOT / "crates/gui/slint/Cargo.toml").read_text("utf-8"))["package"]["version"]
OS = {"Darwin": "macos", "Linux": "linux", "Windows": "windows"}[platform.system()]
ARCH = {"aarch64": "arm64", "arm64": "arm64", "amd64": "x64", "x86_64": "x64"}[
    platform.machine().lower()
]


def filename(gui, target):
    system, arch = target.split("-")
    if system == "linux":
        deb_arch = {"x64": "amd64", "arm64": "arm64"}[arch]
        return f"zeedle-{gui}_{VERSION}_{deb_arch}.deb"
    suffix = "-setup.exe" if system == "windows" else ".dmg"
    return f"zeedle-{gui}-{VERSION}-{target}{suffix}"


def versions(sync):
    """Keep env!(CARGO_PKG_VERSION), NSH appInfo and the lockfiles in sync."""
    if not re.fullmatch(r"\d+\.\d+\.\d+", VERSION):
        raise SystemExit(f"Expected a numeric Slint release version, found {VERSION}")
    changes = {}
    for folder in [ROOT, ROOT / "crates" / "gui" / "assets", *(ROOT / "crates" / "gui" / gui for gui in NAMES)]:
        manifest = folder / "Cargo.toml"
        text = manifest.read_text("utf-8")
        changes[manifest] = re.sub(r'(?m)^version = "[^"]+"$', f'version = "{VERSION}"', text, count=1)
        lock = folder / "Cargo.lock"
        if lock.exists():
            names = "|".join([*NAMES, "assets"])
            changes[lock] = re.sub(
                rf'(?m)^(name = "zeedle(?:-(?:{names}))?"\n)version = "[^"]+"$',
                rf'\g<1>version = "{VERSION}"', lock.read_text("utf-8"),
            )
    nsh = ROOT / "crates/gui/nsh/nsh.json"
    changes[nsh] = re.sub(r'"version": "[^"]+"', f'"version": "{VERSION}"', nsh.read_text("utf-8"), count=1)
    for path, updated in changes.items():
        if path.read_text("utf-8") != updated:
            if not sync:
                raise SystemExit(f"{path} is stale. Run python packager/package.py --sync-version")
            path.write_text(updated, encoding="utf-8", newline="\n")
            print("Updated", path.relative_to(ROOT))


def build(gui, stage, exe):
    frontend = ROOT / "crates" / "gui" / gui
    if gui == "nsh":
        # The Cargo binary is a development launcher. Ship NSH's native host and bundle.
        out = stage.parent / "native"
        args = ["nsh", "package", "App.tsx", "--target", OS, "--out", out,
                "--app-version", VERSION]
        if OS == "macos":
            args += ["--sign", "-"]
        subprocess.run(args, cwd=frontend, check=True)
        name = json.loads((frontend / "nsh.json").read_text("utf-8"))["name"]
        if OS == "macos":
            shutil.copytree(out / f"{name}.app", stage / f"{name}.app", symlinks=True)
        else:
            shutil.copytree(out / name, stage, dirs_exist_ok=True, symlinks=True)
            # The GTK host strips spaces, while the Windows host keeps them.
            original = stage / (name + ".exe" if OS == "windows" else name.replace(" ", ""))
            if original.is_file():
                original.rename(stage / exe)
    else:
        cwd = ROOT if gui == "slint" else frontend
        target = Path(os.environ.get("CARGO_TARGET_DIR", cwd / "target")).resolve()
        subprocess.run(["cargo", "build", "--release", "--locked", "--bin", Path(exe).stem,
                        "--target-dir", target], cwd=cwd, check=True)
        shutil.copy2(target / "release" / exe, stage / exe)
    if not (gui == "nsh" and OS == "macos") and not (stage / exe).is_file():
        raise SystemExit(f"Missing executable {exe} in {list(stage.iterdir())}")


def license_text(gui):
    frontend = ROOT / "crates" / "gui" / gui
    sections = [
        ("zeedle-core", ROOT / "crates" / "core" / "LICENSE"),
        (f"zeedle-{gui}", frontend / "LICENSE"),
    ]
    if gui == "slint":
        sections.append(("Combined Zeedle Slint application", ROOT / "LICENSE"))
    icons = ROOT / "crates" / "gui" / "assets" / "icons"
    if (icons / "LICENSE").is_file():
        sections.append(("Icons", icons / "LICENSE"))
    return "\n\n".join(f"{title}\n\n{path.read_text('utf-8').strip()}" for title, path in sections) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gui", nargs="?", choices=NAMES)
    parser.add_argument("--sync-version", action="store_true")
    parser.add_argument("--version", action="store_true")
    args = parser.parse_args()
    versions(args.sync_version)
    if args.version or args.sync_version:
        print(VERSION)
        return
    if not args.gui:
        parser.error("select a GUI")
    gui = args.gui
    title = "Zeedle " + NAMES[gui]
    exe = ("zeedle" if gui == "slint" else f"zeedle-{gui}") + (".exe" if OS == "windows" else "")
    suffix = {"windows": "exe", "linux": "deb", "macos": "dmg"}[OS]
    output = DIST / filename(gui, f"{OS}-{ARCH}")
    DIST.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DIST) as temp:
        stage = Path(temp) / "payload"
        stage.mkdir()
        build(gui, stage, exe)
        if OS in ("windows", "linux"):
            # A native runner may still invoke an emulated x64 toolchain.
            with (stage / exe).open("rb") as binary:
                if OS == "windows":
                    binary.seek(0x3C)
                    binary.seek(int.from_bytes(binary.read(4), "little") + 4)
                    expected = {"arm64": 0xAA64, "x64": 0x8664}
                else:
                    binary.seek(18)
                    expected = {"arm64": 183, "x64": 62}
                if int.from_bytes(binary.read(2), "little") != expected[ARCH]:
                    raise SystemExit(f"{exe} is not a native {ARCH} executable")
        notices = Path(temp) / "LICENSE.txt"
        notices.write_text(license_text(gui), encoding="utf-8")
        env = dict(os.environ, GUI=gui, TITLE=title, EXE=exe, VERSION=VERSION, NOTICES=str(notices),
                   ARCH=ARCH, STAGE=str(stage), OUTPUT=str(Path(temp) / output.name))
        if OS == "windows":
            cmd = ["pwsh", "-NoProfile", "-File", TOOLS / "pack-windows.ps1"]
        else:
            cmd = ["bash", TOOLS / f"pack-{suffix}.sh"]
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        Path(env["OUTPUT"]).replace(output)
    print("Built", output)


if __name__ == "__main__":
    main()
