"""Isolate cancellation to one queued Mac, never the full release matrix."""
from datetime import datetime, timezone
import json
import os
import re
import subprocess
import sys
import time


# Secondary rate limits (HTTP 403/429 "API rate limit exceeded for
# installation") are routine here: up to 16 monitors poll the API for up to
# two hours, and one failed poll used to crash the monitor job, orphan its
# queued worker, and fail the whole release. Retry transient failures with
# backoff instead; definitive errors (404, auth, bad input) still raise.
_RETRY_DELAYS = [30, 60, 90, 120, 180, 240, 300, 300, 300, 300, 300, 300]
_RETRYABLE = ("rate limit", "403", "429", "abuse detection", "try again",
              "connection reset", "unexpected eof", "tls handshake",
              "bad gateway", "service unavailable", "server error")


def gh(*args, idempotent=True):
    for attempt in range(len(_RETRY_DELAYS) + 1):
        try:
            done = subprocess.run(["gh", *args], text=True, timeout=60,
                                  capture_output=True, check=False)
        except subprocess.TimeoutExpired:
            if not idempotent or attempt == len(_RETRY_DELAYS):
                raise
            print(f"gh {' '.join(args)} timed out, retrying", flush=True)
        else:
            if done.returncode == 0:
                return done.stdout.strip()
            message = (done.stderr or "").strip()
            # A rejected dispatch (rate limit) created nothing, so retrying
            # it is safe; a timed-out POST could have created a worker, so
            # only the 403/429 path retries for non-idempotent calls.
            retryable = any(marker in message.lower() for marker in _RETRYABLE)
            dispatch_rejected = "rate limit" in message.lower() or \
                "403" in message or "429" in message
            if not retryable or attempt == len(_RETRY_DELAYS) or \
                    (not idempotent and not dispatch_rejected):
                if message:
                    print(message, file=sys.stderr, flush=True)
                raise subprocess.CalledProcessError(
                    done.returncode, ["gh", *args], output=done.stdout,
                    stderr=done.stderr)
            print(f"gh {' '.join(args)} failed: {message[:200]}", flush=True)
        delay = _RETRY_DELAYS[attempt]
        print(f"retrying in {delay}s", flush=True)
        time.sleep(delay)
    raise AssertionError("unreachable")


def expired(job, now):
    return (job["status"] == "queued" and not job.get("runner_id")
            and (now - datetime.fromisoformat(job["created_at"])).total_seconds() >= 900)


def main(gui, target):
    url = gh("workflow", "run", "release.yml", "--ref", os.environ["GITHUB_REF_NAME"],
             "-f", f"gui={gui}", "-f", f"target={target}", "-f", "mac_worker=true",
             idempotent=False)
    print(url, flush=True)
    run_id = re.search(r"/actions/runs/(\d+)", url)[1]
    api = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{run_id}"
    name = f"{gui} / {target}"
    started = False
    while True:
        # 30s/60s polling (was 15s/30s) halves the request rate of the 16
        # concurrent monitors, which is what tripped the secondary limit.
        time.sleep(30 if not started else 60)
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

