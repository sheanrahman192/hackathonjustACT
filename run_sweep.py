"""Launch the full ACT training sweep with one clearly-labeled Modal app per job.

    python run_sweep.py <user>/<dataset> [--task-steps N] [--mixed-steps N]

Each per-task run and the mixed run get their own Modal app named
act-<dataset>-<task-slug> / act-<dataset>-mixed, so the dashboard and the
printed modal.com URLs identify every run at a glance. The job->task->URL
manifest is printed, saved to sweep_<dataset>.json locally, and uploaded to the
so101-checkpoints Volume.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

MODAL = os.environ.get("MODAL_BIN", "modal")
HERE = os.path.dirname(os.path.abspath(__file__))
URL_RE = re.compile(r"https://modal\.com/apps/\S+")


def _slug(task: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", task.lower()).strip("-")[:40] or "task"


def _modal(args, app_name=None, detach=False):
    env = os.environ | {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    if app_name:
        env["ACT_APP_NAME"] = app_name
    cmd = [MODAL, "run"] + (["--detach"] if detach else []) + args
    if not detach:
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE, env=env)
        out = proc.stdout + proc.stderr
        if proc.returncode != 0:
            sys.exit(f"FAILED: {' '.join(cmd)}\n{out[-2000:]}")
        return out
    # `modal run --detach` streams logs until the job ENDS (hours) — it does not
    # return after launching. Read just far enough to capture the app URL, then
    # drop the local client; the detached app keeps running server-side.
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=HERE, env=env
    )
    url = "URL-not-found"
    for line in proc.stdout:
        m = URL_RE.search(line)
        if m:
            url = m.group(0)
            break
    proc.terminate()
    return url


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_id", help="HF dataset repo id, e.g. team/JAGS_v1")
    ap.add_argument("--task-steps", type=int, default=10_000)
    ap.add_argument("--mixed-steps", type=int, default=35_000)
    args = ap.parse_args()
    base = args.repo_id.split("/")[-1]
    short = _slug(base)[:20]

    print(f"[1/3] prepare: downloading {args.repo_id} into the Volume + splitting by task...")
    out = _modal(["act_train.py::prepare", "--repo-id", args.repo_id])
    match = re.search(r"GROUPS_JSON=(\{.*\})", out)
    if not match:
        sys.exit(f"prepare produced no GROUPS_JSON; output tail:\n{out[-2000:]}")
    groups = json.loads(match.group(1))
    print(f"      {len(groups)} tasks found: {[_slug(t) for t in groups]}")

    print(f"[2/3] launching {len(groups)} per-task jobs + 1 mixed job, each as its own Modal app...")
    jobs = {}
    for task, idxs in groups.items():
        slug = _slug(task)
        app_name = f"act-{short}-{slug}"[:60].rstrip("-")
        url = _modal(
            [
                "act_train.py::train_task",
                "--repo-id", args.repo_id,
                "--job", f"{base}_task_{slug}",
                "--episodes", ",".join(map(str, idxs)),
                "--steps", str(args.task_steps),
                "--task-label", task,
            ],
            app_name=app_name,
            detach=True,
        )
        jobs[app_name] = {
            "task": task,
            "kind": "per-task ACT (A100-80GB)",
            "episodes": idxs,
            "steps": args.task_steps,
            "checkpoints": f"/checkpoints/{base}_task_{slug}/checkpoints",
            "url": url,
        }
        print(f"      {app_name}: {url}")

    app_name = f"act-{short}-mixed"
    url = _modal(
        [
            "act_train.py::train_mixed",
            "--repo-id", args.repo_id,
            "--steps", str(args.mixed_steps),
        ],
        app_name=app_name,
        detach=True,
    )
    jobs[app_name] = {
        "task": f"ALL {len(groups)} tasks (visually conditioned)",
        "kind": "mixed ACT (H100)",
        "episodes": "all",
        "steps": args.mixed_steps,
        "checkpoints": f"/checkpoints/{base}_mixed/checkpoints",
        "url": url,
    }
    print(f"      {app_name}: {url}")

    print("[3/3] saving manifest...")
    manifest = {"dataset": args.repo_id, "jobs": jobs}
    local = os.path.join(HERE, f"sweep_{base}.json")
    with open(local, "w") as f:
        json.dump(manifest, f, indent=2)
    subprocess.run(
        [MODAL, "volume", "put", "so101-checkpoints", local, f"/{base}_sweep.json", "--force"],
        capture_output=True, text=True, cwd=HERE,
    )

    width = max(len(n) for n in jobs)
    print("\n" + "=" * 100)
    print(f"SWEEP LAUNCHED: {args.repo_id}")
    print("=" * 100)
    for name, info in jobs.items():
        print(f"{name:<{width}}  {info['kind']:<24} {info['url']}")
        print(f"{'':<{width}}  task: {info['task']!r}")
    print("=" * 100)
    print(f"manifest: {local} (also at so101-checkpoints:/{base}_sweep.json)")
    print(f"watch all: {MODAL} app list   |   logs: {MODAL} app logs <url-suffix app id>")


if __name__ == "__main__":
    main()
