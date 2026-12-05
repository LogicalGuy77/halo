import importlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import modal

_PARENTS = Path(__file__).resolve().parents
VLOC_PKG = _PARENTS[1] if len(_PARENTS) > 1 and (_PARENTS[1] / "env").is_dir() else Path("/app/projects/vloc_defender")
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
DATASET_REPO = "WhiteCircleHalo/vloc-defender-phase2"
VOLUME_NAME = "halo-runs"

app = modal.App("inkling-vloc-phase2-screen")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")

vllm_image = (
    modal.Image.from_registry("vllm/vllm-openai:inkling-2-mini")
    .entrypoint([])
    .apt_install("bubblewrap", "ripgrep", "tree", "unzip")
    .run_commands(
        f"python3 -m pip install --no-cache-dir requests tqdm huggingface_hub 'modal=={modal.__version__}'",
        "ln -sf $(which python3) /usr/local/bin/python",
    )
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "FLASHINFER_WORKSPACE_BASE": "/mnt/halo/cache/flashinfer",
            "TRITON_CACHE_DIR": "/mnt/halo/cache/triton",
            "VLLM_CACHE_ROOT": "/mnt/halo/cache/vllm",
            "PYTHONPATH": "/app",
        }
    )
    .add_local_dir(str(VLOC_PKG), remote_path="/app/projects/vloc_defender")
)


def _ensure_phase2_dataset(dataset_repo: str = DATASET_REPO) -> Path:
    hf_hub_download = importlib.import_module("huggingface_hub").hf_hub_download

    for sub in ("hf", "cache/flashinfer", "cache/triton", "cache/vllm", "tmp"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    train_dir = Path("/mnt/halo/phase2_train")
    train_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None

    for fname in ("manifest.csv", "interleaved_tasks.jsonl"):
        local_p = hf_hub_download(
            dataset_repo,
            f"phase2_train/{fname}",
            repo_type="dataset",
            token=token,
            cache_dir="/mnt/halo/hf/datasets",
        )
        (train_dir / fname).write_bytes(Path(local_p).read_bytes())

    zips_dir = train_dir / "zips"
    if not zips_dir.is_dir() or not any(zips_dir.iterdir()):
        tar_local = hf_hub_download(
            dataset_repo,
            "phase2_train/zips_bundle.tar",
            repo_type="dataset",
            token=token,
            cache_dir="/mnt/halo/hf/datasets",
        )
        with tarfile.open(tar_local, "r") as tf:
            tf.extractall(path=train_dir)
        volume.commit()

    return train_dir


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 3600)
def run_goldilocks_screen(
    model_path: str = BASE_MODEL,
    dataset_repo: str = DATASET_REPO,
    task_offset: int = 0,
    n_tasks: int = 400,
    n_tries: int = 8,
    max_chars: int = 1200,
    max_total_tokens: int = 12288,
    workers: int = 16,
    seed: int = 42,
) -> dict:
    train_dir = _ensure_phase2_dataset(dataset_repo)
    shard_tag = f"off{task_offset}_n{n_tasks}"
    out_dir = Path(f"/mnt/halo/phase2_screen_{shard_tag}")
    out_dir.mkdir(parents=True, exist_ok=True)

    modal_probe = importlib.import_module("projects.vloc_defender.scripts.modal_probe")

    proc = modal_probe._start_vllm(model_path, use_dspark=True, log_path="/tmp/vllm_screen.log")
    try:
        modal_probe._wait_for_vllm(proc, timeout_s=720, log_path="/tmp/vllm_screen.log")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "projects.vloc_defender.data_pipeline.difficulty_screen",
                "--tasks-jsonl",
                str(train_dir / "interleaved_tasks.jsonl"),
                "--zips-dir",
                str(train_dir / "zips"),
                "--output-dir",
                str(out_dir),
                "--api-base",
                "http://127.0.0.1:8000/v1",
                "--model",
                model_path,
                "--task-offset",
                str(task_offset),
                "--n-tasks",
                str(n_tasks),
                "--n-tries",
                str(n_tries),
                "--max-chars",
                str(max_chars),
                "--max-total-tokens",
                str(max_total_tokens),
                "--workers",
                str(workers),
                "--seed",
                str(seed),
            ],
            check=True,
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()

    volume.commit()
    files_payload = {}
    for fname in (
        "goldilocks_rl_tasks.jsonl",
        "hard_0_of_8_tasks.jsonl",
        "onpolicy_sft_trajectories.jsonl",
        "screen_summary.jsonl",
    ):
        fp = out_dir / fname
        if fp.is_file():
            files_payload[fname] = fp.read_text(encoding="utf-8")
    return {"remote_out_dir": str(out_dir), "files": files_payload}


@app.local_entrypoint()
def main(
    model_path: str = BASE_MODEL,
    dataset_repo: str = DATASET_REPO,
    task_offset: int = 0,
    n_tasks: int = 400,
    n_tries: int = 8,
    workers: int = 16,
    seed: int = 42,
    local_out_dir: str = "",
) -> None:
    res = run_goldilocks_screen.remote(
        model_path=model_path,
        dataset_repo=dataset_repo,
        task_offset=task_offset,
        n_tasks=n_tasks,
        n_tries=n_tries,
        workers=workers,
        seed=seed,
    )
    default_base = Path(os.environ.get("VLOC_SCRATCH_DIR") or (Path.home() / ".cache" / "vloc_defender"))
    out = Path(local_out_dir) if local_out_dir else (default_base / "phase2_screen")
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for fname, content in res["files"].items():
        (out / fname).write_text(content, encoding="utf-8")
        counts[fname] = sum(1 for ln in content.splitlines() if ln.strip())
    sys.stdout.write(
        str(
            json.dumps(
                {"remote_out_dir": res["remote_out_dir"], "local_out_dir": str(out), "line_counts": counts}, indent=2
            )
        )
        + "\n"
    )
