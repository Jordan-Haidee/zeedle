"""Isolate cancellation to one queued Mac, never the full release matrix."""
from datetime import datetime, timezone
import json
import os
import re
import subprocess
import sys
import time


def gh(*args):
    return subprocess.check_output(["gh", *args], text=True, timeout=60).strip()


def expired(job, now):
    return (job["status"] == "queued" and not job.get("runner_id")
            and (now - datetime.fromisoformat(job["created_at"])).total_seconds() >= 900)


def main(gui, target):
    url = gh("workflow", "run", "release.yml", "--ref", os.environ["GITHUB_REF_NAME"],
             "-f", f"gui={gui}", "-f", f"target={target}", "-f", "mac_worker=true")
    print(url, flush=True)
    run_id = re.search(r"/actions/runs/(\d+)", url)[1]
    api = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{run_id}"
    name = f"{gui} / {target}"
    started = False
    while True:
        time.sleep(15 if not started else 30)
        run = json.loads(gh("api", api))
        if run["head_sha"] != os.environ["GITHUB_SHA"]:
            raise SystemExit("Source revision changed before macOS dispatch")
        if run["status"] == "completed":
            if run["conclusion"] != "success":
                raise SystemExit(f"{name}: {run['conclusion']}")
            gh("run", "download", run_id, "--name", f"zeedle-{gui}-{target}",
               "--dir", "target/dist")
            return
        if started:
            continue
        jobs = json.loads(gh("api", api + "/jobs"))["jobs"]
        job = next((j for j in jobs if j["name"] == name), None)
        if not job:
            continue
        started = job["status"] in ("in_progress", "completed")
        if expired(job, datetime.now(timezone.utc)):
            # Recheck the individual job immediately before cancelling its run.
            latest = json.loads(gh("api", job["url"]))
            if not expired(latest, datetime.now(timezone.utc)):
                continue
            gh("run", "cancel", run_id)
            message = f"Skipped {name} after 15 minutes waiting for a macOS runner"
            print("::warning::" + message)
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
                print(message, file=summary)
            with open(os.environ["GITHUB_OUTPUT"], "a") as outputs:
                print("skipped=true", file=outputs)
            return


if __name__ == "__main__":
    main(*sys.argv[1:])

