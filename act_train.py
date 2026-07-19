"""Train an ACT policy on Modal from a LeRobot v3 dataset on the Hugging Face Hub.

The team's dataset (JaidevShriram/JAGS_v0_testing) is public on the Hub, so the
container downloads it directly — no local export or `modal volume put` needed.
The ``so101-dataset`` Volume is mounted as the HF cache so retrains skip the
download; checkpoints land in the ``so101-checkpoints`` Volume:

    modal run act_train.py::train --repo-id JaidevShriram/JAGS_v0_testing

    modal volume get so101-checkpoints JAGS_v0_testing/checkpoints/last/pretrained_model ./act_checkpoint
"""

import os

import modal

# run_sweep.py sets ACT_APP_NAME per job so each training run appears in the
# Modal dashboard as its own clearly-named app (act-<dataset>-<task-slug>)
# instead of an anonymous pile of "so101-act-train" entries.
app = modal.App(os.environ.get("ACT_APP_NAME", "so101-act-train"))

# lerobot==0.4.2 matches the kit's export env, so the checkpoint loads cleanly in
# `pixi run --environment export lerobot-record` later. Plain `pip install` of
# lerobot pulls a CUDA-enabled torch wheel on Modal's Linux images.
#
# GPU sizing, learned the hard way: this workload is bottlenecked by 720p mp4
# decode on CPU, not GPU compute, and Modal's 16GB /dev/shm cap (measured) limits
# workers x prefetch x batch-bytes. Big batches force FEWER workers under that
# cap and are therefore net slower — so batch 32 + many workers on ordinary GPUs
# beats Blackwell-class hardware here. (B300 is impossible anyway: lerobot 0.4.2
# pins torch<2.8, which predates sm_103 kernels.)
image = modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg").pip_install("lerobot==0.4.2")

dataset_vol = modal.Volume.from_name("so101-dataset", create_if_missing=True)
checkpoints_vol = modal.Volume.from_name("so101-checkpoints", create_if_missing=True)


def _slug(task: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "-", task.lower()).strip("-")[:40] or "task"


def _episodes_by_task(meta):
    """Map task label -> sorted list of episode indices, tolerating the different
    containers lerobot versions use for meta.episodes (dict / DataFrame / Dataset)."""
    eps = meta.episodes
    pairs = []
    try:
        import pandas as pd

        if isinstance(eps, pd.DataFrame):
            eps = eps.to_dict("records")
    except ImportError:
        pass
    if isinstance(eps, dict):
        pairs = [(int(v.get("episode_index", k)), list(v["tasks"])) for k, v in eps.items()]
    else:
        pairs = [(int(row.get("episode_index", i)), list(row["tasks"])) for i, row in enumerate(eps)]
    groups = {}
    for idx, tasks in pairs:
        groups.setdefault(tasks[0], []).append(idx)
    return {task: sorted(idxs) for task, idxs in groups.items()}


def _run_training(repo_id, job, steps, batch_size, save_freq, extra_args=()):
    import os
    import shutil
    import subprocess

    out = f"/checkpoints/{job}"
    # lerobot-train refuses an existing output_dir. Keep saved checkpoints from a
    # prior run in <job>_prev; a dir with none (aborted before first save) is wiped.
    if os.path.exists(out):
        if os.path.isdir(f"{out}/checkpoints") and os.listdir(f"{out}/checkpoints"):
            shutil.rmtree(f"{out}_prev", ignore_errors=True)
            os.rename(out, f"{out}_prev")
        else:
            shutil.rmtree(out)
        checkpoints_vol.commit()

    env = os.environ | {
        "HF_LEROBOT_HOME": "/dataset",  # cache the download in the Volume
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",  # curb fragmentation
    }
    # Modal caps /dev/shm at 16GB (measured) and dataloader batches flow through
    # it (workers x prefetch_factor x batch bytes); overflowing it SIGBUSes the
    # workers. The file_system strategy SIGBUSes too (mmap on Modal's FUSE
    # overlay), so instead keep the in-flight volume under the cap: lerobot
    # doesn't expose prefetch_factor, so patch DataLoader to prefetch 1 batch
    # per worker before handing over to lerobot-train's entry point.
    bootstrap = (
        "import sys; import torch.utils.data as tud; "
        "_init = tud.DataLoader.__init__; "
        "tud.DataLoader.__init__ = lambda self, *a, **kw: _init("
        "self, *a, **{**kw, 'prefetch_factor': 1 if kw.get('num_workers') else None}); "
        "from importlib.metadata import entry_points; "
        "ep = next(e for e in entry_points(group='console_scripts') if e.name == 'lerobot-train'); "
        "sys.argv = ['lerobot-train'] + sys.argv[1:]; ep.load()()"
    )
    command = [
        "python",
        "-c",
        bootstrap,
        f"--dataset.repo_id={repo_id}",
        "--policy.type=act",
        f"--output_dir={out}",
        f"--job_name=act_{job}",
        "--policy.device=cuda",
        "--policy.push_to_hub=false",
        f"--steps={steps}",
        f"--batch_size={batch_size}",
        f"--save_freq={save_freq}",
        "--wandb.enable=false",
        *extra_args,
    ]
    print("running:", " ".join(command))
    subprocess.run(command, check=True, env=env)
    dataset_vol.commit()
    checkpoints_vol.commit()


@app.function(
    image=image,
    gpu="L4",  # ACT needs ~2-6GB VRAM per lerobot's hardware guide
    timeout=60 * 60 * 8,  # measured ~0.84s/step on L4 -> 20k steps is ~4.7h
    volumes={"/dataset": dataset_vol, "/checkpoints": checkpoints_vol},
)
def train(
    repo_id: str,
    steps: int = 20_000,
    batch_size: int = 8,
    save_freq: int = 2_500,
) -> None:
    """
    repo_id: LeRobot v3 dataset on the HF Hub to train on (must be public).
    steps: Training steps.
    batch_size: Training batch size.
    save_freq: Checkpoint every N steps (lerobot's default only saves at the end).
    """
    _run_training(repo_id, repo_id.split("/")[-1], steps, batch_size, save_freq)


@app.function(
    image=image,
    gpu="H100",
    timeout=60 * 60 * 4,
    volumes={"/dataset": dataset_vol, "/checkpoints": checkpoints_vol},
)
def train_h100(
    repo_id: str,
    steps: int = 10_000,
    batch_size: int = 32,
    save_freq: int = 1_000,
    lr: float = 4e-5,
) -> None:
    """Same lerobot ACT recipe scaled to an H100: batch 8->32 (64 OOMs even on
    80GB — ACT's ResNet activations at 2x 1280x720 dominate), learning rate
    scaled linearly with batch (1e-5 * 4), half the steps of the L4 run while
    seeing 2x the samples (10k*32 = 320k ~= 15 epochs). Extra dataloader workers
    keep the GPU fed through video decode. Checkpoints land in
    /checkpoints/<job>_h100 so the L4 run's are untouched.
    """
    _run_training(
        repo_id,
        repo_id.split("/")[-1] + "_h100",
        steps,
        batch_size,
        save_freq,
        (
            f"--policy.optimizer_lr={lr}",
            f"--policy.optimizer_lr_backbone={lr}",
            "--num_workers=16",
        ),
    )


@app.function(
    image=image,
    gpu="A100-80GB",  # b32 ACT peaks ~46GB (L40S's 44GB OOMs); cheapest fit
    cpu=16,  # dataloader (720p mp4 decode) is the bottleneck, not the GPU
    memory=24576,
    timeout=60 * 60 * 4,
    volumes={"/dataset": dataset_vol, "/checkpoints": checkpoints_vol},
)
def train_task(
    repo_id: str,
    job: str,
    episodes: str = "",
    steps: int = 10_000,
    batch_size: int = 32,
    lr: float = 4e-5,
    save_freq: int = 2_000,
    task_label: str = "",
) -> str:
    """One per-task ACT: the batch-32 recipe that worked, restricted to the
    episode indices of a single task label (comma-separated, e.g. "0,3,7";
    a string so `modal run` can also pass it from the CLI)."""
    n_eps = len(episodes.split(",")) if episodes else "all"
    print("=" * 72)
    print(f"JOB [{job}] per-task ACT | task: {task_label!r} | {n_eps} episodes | "
          f"{steps} steps b{batch_size} lr{lr} | -> /checkpoints/{job}")
    print("=" * 72)
    extra = [
        f"--policy.optimizer_lr={lr}",
        f"--policy.optimizer_lr_backbone={lr}",
        "--num_workers=16",
    ]
    if episodes:
        extra.append(f"--dataset.episodes=[{episodes}]")
    _run_training(repo_id, job, steps, batch_size, save_freq, tuple(extra))
    return job


@app.function(
    image=image,
    gpu="H100",
    cpu=32,  # 20 decode workers + ffmpeg threads
    memory=32768,
    timeout=int(60 * 60 * 5.5),  # hard cap per training-time budget
    volumes={"/dataset": dataset_vol, "/checkpoints": checkpoints_vol},
)
def train_mixed(
    repo_id: str,
    job: str = "",
    steps: int = 35_000,
    batch_size: int = 32,
    lr: float = 4e-5,
    save_freq: int = 2_500,
) -> str:
    """Single ACT over all tasks at once (ACT takes no language input, so the
    task must be visually inferable — which is the point of this run).

    Batch 32 on purpose: under the 16GB shm cap it allows 20 workers
    (20 x 1 prefetch x 0.7GB = 14GB) — twice the decode throughput of batch 64
    with 10 workers, which is what actually sets the wall clock."""
    job = job or repo_id.split("/")[-1] + "_mixed"
    print("=" * 72)
    print(f"JOB [{job}] MIXED ACT (all tasks, visually conditioned) | "
          f"{steps} steps b{batch_size} lr{lr} | -> /checkpoints/{job}")
    print("=" * 72)
    _run_training(
        repo_id,
        job,
        steps,
        batch_size,
        save_freq,
        (
            f"--policy.optimizer_lr={lr}",
            f"--policy.optimizer_lr_backbone={lr}",
            "--num_workers=20",
        ),
    )
    return job


@app.function(
    image=image,
    cpu=8,
    memory=16384,
    timeout=60 * 60 * 7,
    volumes={"/dataset": dataset_vol, "/checkpoints": checkpoints_vol},
)
def train_multi(repo_id: str, task_steps: int = 10_000, mixed_steps: int = 35_000) -> None:
    """Orchestrate the full sweep: prefetch the dataset into the Volume once,
    split episodes by task label, then run one ACT per task (L40S each) plus one
    mixed-task ACT (H100) — all concurrently. Launch with:

        modal run --detach act_train.py::train_multi --repo-id <user>/<dataset>
    """
    import os

    os.environ["HF_LEROBOT_HOME"] = "/dataset"
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id, root=f"/dataset/{repo_id}")  # downloads if absent
    groups = _episodes_by_task(ds.meta)
    dataset_vol.commit()
    base = repo_id.split("/")[-1]

    manifest = {
        "dataset": repo_id,
        "frames": len(ds),
        "episodes": ds.meta.total_episodes,
        "jobs": {},
    }
    for task, idxs in groups.items():
        manifest["jobs"][f"{base}_task_{_slug(task)}"] = {
            "kind": "per-task ACT",
            "task": task,
            "episodes": idxs,
            "gpu": "A100-80GB",
            "steps": task_steps,
            "checkpoints": f"/checkpoints/{base}_task_{_slug(task)}/checkpoints",
        }
    manifest["jobs"][f"{base}_mixed"] = {
        "kind": "mixed ACT (all tasks, visually conditioned)",
        "task": "ALL " + str(len(groups)) + " tasks",
        "episodes": "all",
        "gpu": "H100",
        "steps": mixed_steps,
        "checkpoints": f"/checkpoints/{base}_mixed/checkpoints",
    }

    print("=" * 72)
    print(f"TRAINING SWEEP: {repo_id} — {len(ds)} frames / {ds.meta.total_episodes} episodes / {len(groups)} tasks")
    print("=" * 72)
    for name, info in manifest["jobs"].items():
        eps = info["episodes"]
        eps_label = f"{len(eps)} episodes {eps}" if isinstance(eps, list) else "all episodes"
        print(f"JOB [{name}]  ({info['kind']}, {info['gpu']}, {info['steps']} steps)")
        print(f"    task: {info['task']!r}")
        print(f"    data: {eps_label}")
        print(f"    ckpt: {info['checkpoints']}")
        if isinstance(eps, list) and len(eps) < 5:
            print("    WARNING: very few episodes; this per-task policy will be weak")
    print("=" * 72)

    import json

    with open(f"/checkpoints/{base}_sweep.json", "w") as f:
        json.dump(manifest, f, indent=2)
    checkpoints_vol.commit()

    handles = {
        f"{base}_task_{_slug(task)}": train_task.spawn(
            repo_id,
            f"{base}_task_{_slug(task)}",
            episodes=",".join(map(str, idxs)),
            steps=task_steps,
            task_label=task,
        )
        for task, idxs in groups.items()
    }
    handles[f"{base}_mixed"] = train_mixed.spawn(repo_id, steps=mixed_steps)

    failed = []
    for name, handle in handles.items():
        try:
            handle.get()
            print(f"DONE  [{name}]  task: {manifest['jobs'][name]['task']!r}  ckpt: {manifest['jobs'][name]['checkpoints']}")
        except Exception as exc:
            failed.append(name)
            print(f"FAILED [{name}]  task: {manifest['jobs'][name]['task']!r}  error: {exc}")
    if failed:
        raise RuntimeError(f"training jobs failed: {failed}")
    print("SWEEP COMPLETE — job->task map saved to /checkpoints/" + base + "_sweep.json")


@app.function(
    image=image,
    cpu=8,
    memory=16384,
    timeout=60 * 60,
    volumes={"/dataset": dataset_vol, "/checkpoints": checkpoints_vol},
)
def prepare(repo_id: str) -> None:
    """Download the full dataset into the Volume once (so parallel jobs don't
    race on the cache) and emit the task split as a parseable line for
    run_sweep.py."""
    import json
    import os

    os.environ["HF_LEROBOT_HOME"] = "/dataset"
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id, root=f"/dataset/{repo_id}")
    groups = _episodes_by_task(ds.meta)
    dataset_vol.commit()
    print(f"prepared {len(ds)} frames / {ds.meta.total_episodes} episodes / {len(groups)} tasks")
    print("GROUPS_JSON=" + json.dumps(groups))


@app.function(image=image, cpu=4, memory=8192, timeout=60 * 30, volumes={"/dataset": dataset_vol})
def plan(repo_id: str) -> None:
    """Dry run of the split: download only metadata and print the per-task plan."""
    import os

    os.environ["HF_LEROBOT_HOME"] = "/dataset"
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(repo_id, root=f"/dataset/{repo_id}")
    groups = _episodes_by_task(meta)
    print(f"{meta.total_episodes} episodes, {meta.total_frames} frames, {len(groups)} tasks")
    for task, idxs in groups.items():
        print(f"  {_slug(task)} ({len(idxs)} eps): {task!r}")


@app.function(
    image=image,
    gpu="L4",
    timeout=60 * 15,
    volumes={"/dataset": dataset_vol, "/checkpoints": checkpoints_vol},
)
def infer(
    repo_id: str = "JaidevShriram/JAGS_v0_testing",
    checkpoint: str = "last",
    frame: int = 0,
) -> None:
    """Smoke-test a trained checkpoint: load it, run one dataset frame through the
    policy, and print the predicted action next to the teleop ground truth.

    checkpoint: a step dir under <job>/checkpoints (e.g. "012500") or "last".
    """
    import os

    import torch

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_policy, make_pre_post_processors

    os.environ["HF_LEROBOT_HOME"] = "/dataset"
    job = repo_id.split("/")[-1]
    ckpt = f"/checkpoints/{job}/checkpoints/{checkpoint}/pretrained_model"

    cfg = PreTrainedConfig.from_pretrained(ckpt)
    cfg.pretrained_path = ckpt
    dataset = LeRobotDataset(repo_id, root=f"/dataset/{repo_id}")
    policy = make_policy(cfg, ds_meta=dataset.meta)
    preprocessor, postprocessor = make_pre_post_processors(cfg, pretrained_path=ckpt)
    policy.eval()

    sample = dataset[frame]
    batch = {
        k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else v)
        for k, v in sample.items()
    }
    batch["task"] = [sample.get("task", "")]
    with torch.no_grad():
        processed = preprocessor(batch)
        action = policy.select_action(processed)
        action = postprocessor(action)

    names = dataset.meta.features["action"]["names"]
    predicted = action.squeeze(0).cpu().tolist()
    truth = sample["action"].tolist()
    print(f"checkpoint: {ckpt}\nframe {frame} of {len(dataset)} ({sample.get('task', '')})")
    for name, p, t in zip(names, predicted, truth):
        print(f"  {name:>14}: predicted {p:9.4f}   teleop {t:9.4f}")


DEFAULT_TASK = "Pick up the red block and place it on the black rectangle"


# Which /checkpoints/<job> dir the endpoint serves is baked in at deploy time:
#   ACT_APP_NAME=act-serve-all-tasks ACT_CKPT_JOB=<ds>_mixed modal deploy act_train.py
# Each deploy under a different ACT_APP_NAME yields its own labeled
# https://<workspace>--<app-name>-actserver-predict.modal.run URL.
serve_image = image.pip_install("fastapi[standard]").env(
    {"ACT_CKPT_JOB": os.environ.get("ACT_CKPT_JOB", "")}
)


@app.cls(
    image=serve_image,
    gpu="L4",
    timeout=60 * 10,
    scaledown_window=300,
    volumes={"/dataset": dataset_vol, "/checkpoints": checkpoints_vol},
)
class ACTServer:
    """Serve the trained ACT policy over HTTP.

    POST JSON:
      {"state": [6 floats],                       # current joint positions, degrees
       "images": {"top": "<b64 jpg/png>", "side": "<b64 jpg/png>"},  # optional for smoke tests
       "task": "..."}                             # optional, defaults to the trained task
    Returns {"actions": [[6 floats], ...]} — the policy's full action chunk, to be
    executed in order at 30 fps before querying again.
    """

    repo_id: str = modal.parameter(default="JaidevShriram/JAGS_v0_testing")
    checkpoint: str = modal.parameter(default="last")

    @modal.enter()
    def load(self):
        import os

        import torch

        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
        from lerobot.policies.factory import make_policy, make_pre_post_processors

        os.environ["HF_LEROBOT_HOME"] = "/dataset"
        job = os.environ.get("ACT_CKPT_JOB") or self.repo_id.split("/")[-1]
        ckpt = f"/checkpoints/{job}/checkpoints/{self.checkpoint}/pretrained_model"

        cfg = PreTrainedConfig.from_pretrained(ckpt)
        cfg.pretrained_path = ckpt
        meta = LeRobotDatasetMetadata(self.repo_id, root=f"/dataset/{self.repo_id}")
        self.policy = make_policy(cfg, ds_meta=meta)
        self.preprocessor, self.postprocessor = make_pre_post_processors(cfg, pretrained_path=ckpt)
        self.policy.eval()
        self.torch = torch
        self.camera_keys = [k for k in meta.features if k.startswith("observation.images.")]
        # video feature shape is (height, width, channels)
        self.hw = {k: tuple(meta.features[k]["shape"][:2]) for k in self.camera_keys}
        print(f"loaded {ckpt}; cameras {self.camera_keys}")

    @modal.fastapi_endpoint(method="POST", docs=True)
    def predict(self, payload: dict) -> dict:
        import base64
        import io

        import numpy as np
        from PIL import Image as PILImage

        torch = self.torch
        state = torch.tensor(payload["state"], dtype=torch.float32)
        batch = {"observation.state": state.unsqueeze(0), "task": [payload.get("task", DEFAULT_TASK)]}
        for key in self.camera_keys:
            h, w = self.hw[key]
            b64 = payload.get("images", {}).get(key.rsplit(".", 1)[-1])
            if b64:
                img = PILImage.open(io.BytesIO(base64.b64decode(b64))).convert("RGB").resize((w, h))
                tensor = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
            else:  # smoke tests: black frame
                tensor = torch.zeros(3, h, w)
            batch[key] = tensor.unsqueeze(0)

        with torch.no_grad():
            processed = self.preprocessor(batch)
            chunk = self.policy.predict_action_chunk(processed)
            chunk = self.postprocessor(chunk)
        actions = chunk.squeeze(0).cpu().tolist()
        return {"actions": actions, "checkpoint": self.checkpoint}
