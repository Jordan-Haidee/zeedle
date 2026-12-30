"""Plan native jobs and verify the exact set of release assets."""
import argparse
import json
import os

from package import DIST, NAMES, VERSION, versions

RUNNERS = {
    "windows-x64": "windows-latest",
    "linux-x64": "ubuntu-24.04",
    "macos-arm64": "macos-15",
    "windows-arm64": "windows-11-arm",
    "linux-arm64": "ubuntu-24.04-arm",
    "macos-x64": "macos-15-intel",
}
BASIC = ("windows-x64", "linux-x64", "macos-arm64")


def matrix(gui, target):
    return [
        dict(gui=name, target=platform, runner=runner)
        for name in NAMES
        for platform, runner in RUNNERS.items()
        if gui in ("all", name) and target in ("all", platform)
        and (platform in BASIC or name in ("slint", "cpui", "gpui"))
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gui", default="all")
    parser.add_argument("--target", default="all")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--allow-missing-macos", action="store_true")
    args = parser.parse_args()
    versions(False)
    if os.getenv("GITHUB_REF_TYPE") == "tag" and os.getenv("GITHUB_REF_NAME") not in (
        VERSION, "v" + VERSION
    ):
        raise SystemExit(f"Expected tag v{VERSION}")
    rows = matrix(args.gui, args.target)
    if not rows:
        raise SystemExit("Unsupported GUI/target combination")
    if args.verify:
        extensions = {"windows": "exe", "linux": "deb", "macos": "dmg"}
        expected = set()
        for row in rows:
            ext = extensions[row["target"].split("-")[0]]
            expected.add(f"zeedle-{row['gui']}-{VERSION}-{row['target']}.{ext}")
        found = {p.name for p in DIST.iterdir() if p.is_file() and p.stat().st_size}
        missing = expected - found
        if args.allow_missing_macos:
            missing = {name for name in missing if not name.endswith(".dmg")}
        if missing or found - expected:
            raise SystemExit(f"Missing: {missing}. Unexpected: {found - expected}")
    else:
        print("matrix=" + json.dumps({"include": rows}, separators=(",", ":")))
        print("version=" + VERSION)
