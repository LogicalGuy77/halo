import importlib
import json
import subprocess
import sys
import time
from pathlib import Path

import modal

_PARENTS = Path(__file__).resolve().parents
VLOC_PKG = _PARENTS[1] if len(_PARENTS) > 1 and (_PARENTS[1] / "env").is_dir() else Path("/app/projects/vloc_defender")
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
VOLUME_NAME = "halo-runs"

app = modal.App("inkling-vloc-phase1-probe")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")

vllm_image = (
    modal.Image.from_registry("vllm/vllm-openai:inkling-2-mini")
    .entrypoint([])
    .apt_install("bubblewrap", "ripgrep", "tree", "unzip")
    .run_commands(
        f"python3 -m pip install --no-cache-dir requests tqdm 'modal=={modal.__version__}'",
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

halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace:/app",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(str(VLOC_PKG), remote_path="/app/projects/vloc_defender")
)


def _ensure_cache_dirs() -> None:
    for sub in ("hf", "cache/flashinfer", "cache/triton", "cache/vllm", "tmp"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)


def _start_vllm(
    model_path: str,
    *,
    port: int = 8000,
    max_model_len: int = 32768,
    use_dspark: bool = True,
    log_path: str = "/tmp/vllm.log",
) -> subprocess.Popen:
    cmd = [
        "vllm",
        "serve",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--reasoning-parser",
        "inkling",
        "--tool-call-parser",
        "inkling",
        "--enable-auto-tool-choice",
        "--max-model-len",
        str(max_model_len),
    ]
    if use_dspark:
        cmd.extend(
            [
                "--speculative-config",
                json.dumps(
                    {
                        "method": "dspark",
                        "num_speculative_tokens": 7,
                        "draft_sample_method": "probabilistic",
                    }
                ),
            ]
        )

    with open(log_path, "w", encoding="utf-8") as log_file:
        return subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)


def _wait_for_vllm(
    proc: subprocess.Popen, port: int = 8000, timeout_s: int = 720, log_path: str = "/tmp/vllm.log"
) -> None:
    requests = importlib.import_module("requests")

    deadline = time.time() + timeout_s
    health_url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            full_log = Path(log_path).read_text(encoding="utf-8", errors="replace")
            sys.stdout.write(str(full_log[-25000:]) + "\n")
            sys.stdout.flush()
            raise RuntimeError(f"vLLM exited with code {proc.returncode}; see stdout log above")
        try:
            if requests.get(health_url, timeout=5).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(3)
    full_log = Path(log_path).read_text(encoding="utf-8", errors="replace")
    sys.stdout.write(str(full_log[-25000:]) + "\n")
    sys.stdout.flush()
    raise TimeoutError(f"vLLM did not become healthy in {timeout_s}s")


def _send_tool_probe(model_name: str, port: int = 8000) -> dict:
    sandbox = importlib.import_module("projects.vloc_defender.env.sandbox")
    eval_vloc = importlib.import_module("projects.vloc_defender.eval.eval_vloc")

    client = eval_vloc.OpenAIVLLMClient(
        f"http://127.0.0.1:{port}/v1", model_name, temperature=0.3, max_tokens=1024, seed=42
    )
    t0 = time.perf_counter()
    msg, calls, stats = client.generate(
        [
            {"role": "system", "content": sandbox.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": sandbox.build_user_prompt(
                    ["CWE-22: Improper Limitation of a Pathname to a Restricted Directory"]
                ),
            },
        ]
    )
    return {
        "model": model_name,
        "latency_s": round(time.perf_counter() - t0, 2),
        "parsed_calls": calls,
        "assistant_content_preview": (msg.get("content") or "")[:300],
        "token_stats": stats,
    }


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=30 * 60)
def probe_vllm_model(model_path: str = BASE_MODEL, use_dspark: bool = True) -> dict:
    _ensure_cache_dirs()
    proc = _start_vllm(model_path, use_dspark=use_dspark)
    try:
        _wait_for_vllm(proc)
        result = _send_tool_probe(model_path)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    volume.commit()
    return result


@app.function(image=halo_image, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=15 * 60)
def export_adapter(adapter_dir: str, output_dir: str, base_model: str = BASE_MODEL) -> dict:
    export_merged = importlib.import_module("projects.vloc_defender.scripts.export_merged")

    result = export_merged.export_streaming_merged(Path(adapter_dir), Path(output_dir), base_model=base_model)
    volume.commit()
    return result


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=2 * 3600)
def run_smoke_eval(
    model_path: str = BASE_MODEL,
    tag: str = "base",
    n_tasks: int = 50,
    workers: int = 16,
    seed: int = 42,
    max_chars: int = 2000,
    reasoning_effort: str = "",
) -> dict:
    _ensure_cache_dirs()
    data_dir = Path(f"/mnt/halo/vloc_smoke_{n_tasks}")
    effort_suffix = f"_{reasoning_effort}" if reasoning_effort else ""
    eval_out = Path(f"/mnt/halo/evals/{tag}_smoke_{n_tasks}_seed{seed}{effort_suffix}")
    data_dir.mkdir(parents=True, exist_ok=True)
    eval_out.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "projects.vloc_defender.eval.prepare_vloc_data",
            "--output-dir",
            str(data_dir),
            "--n-tasks",
            str(n_tasks),
            "--seed",
            str(seed),
            "--workers",
            "12",
        ],
        check=True,
    )
    volume.commit()

    proc = _start_vllm(model_path, use_dspark=True, log_path="/tmp/vllm_eval.log")
    try:
        _wait_for_vllm(proc, timeout_s=720, log_path="/tmp/vllm_eval.log")
        cmd = [
            sys.executable,
            "-m",
            "projects.vloc_defender.eval.eval_vloc",
            "--manifest",
            str(data_dir / "manifest.csv"),
            "--zips-dir",
            str(data_dir / "zips"),
            "--output-dir",
            str(eval_out),
            "--api-base",
            "http://127.0.0.1:8000/v1",
            "--model",
            model_path,
            "--phases",
            "ab",
            "--workers",
            str(workers),
            "--seed",
            str(seed),
            "--max-chars",
            str(max_chars),
            "--resume",
        ]
        if reasoning_effort:
            cmd.extend(["--reasoning-effort", reasoning_effort])
        subprocess.run(cmd, check=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()

    volume.commit()
    return json.loads((eval_out / "aggregate.json").read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(
    action: str = "smoke-eval",
    model_path: str = BASE_MODEL,
    tag: str = "base",
    adapter_dir: str = "",
    output_dir: str = "",
    n_tasks: int = 50,
    workers: int = 16,
    seed: int = 42,
    max_chars: int = 2000,
    reasoning_effort: str = "",
) -> None:
    if action == "probe":
        sys.stdout.write(str(json.dumps(probe_vllm_model.remote(model_path=model_path), indent=2)) + "\n")
    elif action == "export":
        if not adapter_dir or not output_dir:
            raise SystemExit("--adapter-dir and --output-dir are required for export")
        sys.stdout.write(
            str(json.dumps(export_adapter.remote(adapter_dir=adapter_dir, output_dir=output_dir), indent=2)) + "\n"
        )
    elif action == "smoke-eval":
        result = run_smoke_eval.remote(
            model_path=model_path,
            tag=tag,
            n_tasks=n_tasks,
            workers=workers,
            seed=seed,
            max_chars=max_chars,
            reasoning_effort=reasoning_effort,
        )
        sys.stdout.write(str(json.dumps(result, indent=2)) + "\n")
    else:
        raise SystemExit(f"Unknown action: {action}")
