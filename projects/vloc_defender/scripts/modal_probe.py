import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[3]
VLOC_PKG = REPO_ROOT / "projects" / "vloc_defender"
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
VOLUME_NAME = "halo-runs"

app = modal.App("inkling-vloc-phase1-probe")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")

vllm_image = (
    modal.Image.from_registry("vllm/vllm-openai:inkling-2-mini")
    .entrypoint([])
    .apt_install("bubblewrap", "ripgrep", "tree", "unzip")
    .pip_install("requests", "tqdm", f"modal=={modal.__version__}")
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "PYTHONPATH": "/app",
        }
    )
    .add_local_dir(str(VLOC_PKG), remote_path="/app/projects/vloc_defender")
)

halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
)


def _start_vllm(
    model_path: str,
    *,
    port: int = 8000,
    max_model_len: int = 32768,
    use_dspark: bool = True,
    lora_path: str | None = None,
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
    if lora_path:
        cmd.extend(["--enable-lora", "--max-lora-rank", "32", "--lora-modules", f"vloc-lora={lora_path}"])

    env = os.environ.copy()
    if lora_path:
        env["INKLING_MULTIMEM_AR"] = "0"

    log_file = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)
    return proc


def _wait_for_vllm(proc: subprocess.Popen, port: int = 8000, timeout_s: int = 600, log_path: str = "/tmp/vllm.log") -> None:
    import requests

    deadline = time.time() + timeout_s
    health_url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = Path(log_path).read_text(encoding="utf-8", errors="replace")[-4000:]
            raise RuntimeError(f"vLLM exited with code {proc.returncode}:\n{tail}")
        try:
            if requests.get(health_url, timeout=5).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(3)
    tail = Path(log_path).read_text(encoding="utf-8", errors="replace")[-4000:]
    raise TimeoutError(f"vLLM did not become healthy in {timeout_s}s:\n{tail}")


def _send_tool_probe(model_name: str, port: int = 8000) -> dict:
    from projects.vloc_defender.env.sandbox import SYSTEM_PROMPT, TOOLS_SCHEMA, build_user_prompt
    from projects.vloc_defender.eval.eval_vloc import OpenAIVLLMClient

    client = OpenAIVLLMClient(f"http://127.0.0.1:{port}/v1", model_name, temperature=0.3, max_tokens=1024, seed=42)
    t0 = time.perf_counter()
    msg, calls, stats = client.generate(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(["CWE-22: Improper Limitation of a Pathname to a Restricted Directory"])},
        ]
    )
    return {
        "model": model_name,
        "latency_s": round(time.perf_counter() - t0, 2),
        "parsed_calls": calls,
        "assistant_content_preview": (msg.get("content") or "")[:300],
        "token_stats": stats,
    }


@app.function(image=vllm_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=30 * 60)
def probe_vllm_base() -> dict:
    Path("/mnt/halo/hf").mkdir(parents=True, exist_ok=True)
    proc = _start_vllm(BASE_MODEL, use_dspark=True)
    try:
        _wait_for_vllm(proc)
        result = _send_tool_probe(BASE_MODEL)
    finally:
        proc.terminate()
        proc.wait(timeout=30)
    volume.commit()
    return result


@app.function(image=halo_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=45 * 60)
def probe_halo_sft_merge() -> dict:
    import whitehalo as wh

    for sub in ("hf", "hf/datasets", "tmp", "probe"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    probe_dir = Path("/mnt/halo/probe")
    sft_out = probe_dir / "sft_dummy"
    merged_out = probe_dir / "merged_bf16"
    sample_data = probe_dir / "dummy_sft.jsonl"

    rows = [
        {
            "messages": [
                {"role": "user", "content": "List the files in /workspace/repo."},
                {"role": "assistant", "content": "I will run ls in /workspace/repo to inspect the top-level layout."},
            ]
        }
        for _ in range(8)
    ]
    sample_data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    os.chdir("/workspace")
    cfg = wh.InlineConfig(
        model_name_or_path=BASE_MODEL,
        output_dir=sft_out,
        dataset=(str(sample_data),),
        extra=(
            wh.ConfigEntry(key="pad_token", value="<|endoftext|>"),
            wh.ConfigEntry(key="moe_balancing", value="none"),
            wh.ConfigEntry(key="conversation_field", value="messages"),
            wh.ConfigEntry(key="assistant_message_template", value="<|message_model|>"),
            wh.ConfigEntry(key="use_peft", value=True),
            wh.ConfigEntry(key="lora_r", value=16),
            wh.ConfigEntry(key="lora_alpha", value=32),
            wh.ConfigEntry(key="lora_dropout", value=0.0),
            wh.ConfigEntry(
                key="lora_target_modules",
                value=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
            ),
            wh.ConfigEntry(key="packing", value=True),
            wh.ConfigEntry(key="max_length", value=2048),
            wh.ConfigEntry(key="per_device_train_batch_size", value=1),
            wh.ConfigEntry(key="gradient_accumulation_steps", value=2),
            wh.ConfigEntry(key="gradient_checkpointing_kwargs", value={"use_reentrant": True}),
            wh.ConfigEntry(key="learning_rate", value=1.0e-4),
            wh.ConfigEntry(key="max_steps", value=2),
            wh.ConfigEntry(key="save_strategy", value="steps"),
            wh.ConfigEntry(key="save_steps", value=2),
            wh.ConfigEntry(key="save_only_model", value=True),
            wh.ConfigEntry(key="eval_strategy", value="no"),
            wh.ConfigEntry(key="logging_steps", value=1),
            wh.ConfigEntry(key="report_to", value="none"),
        ),
    )

    t0 = time.perf_counter()
    sft_res = wh.sft(cfg)
    sft_s = round(time.perf_counter() - t0, 2)
    if sft_res.returncode != 0:
        raise RuntimeError(f"Halo dummy SFT failed with code {sft_res.returncode}")

    adapter_dir = sft_out / "checkpoint-2"
    if merged_out.exists():
        import shutil

        shutil.rmtree(merged_out)

    t1 = time.perf_counter()
    subprocess.run(
        [
            sys.executable,
            "/workspace/scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(adapter_dir),
            "--output_dir",
            str(merged_out),
            "--dtype",
            "bfloat16",
        ],
        check=True,
    )
    merge_s = round(time.perf_counter() - t1, 2)
    volume.commit()
    return {
        "sft_s": sft_s,
        "merge_s": merge_s,
        "adapter_files": sorted(p.name for p in adapter_dir.iterdir()),
        "merged_files": sorted(p.name for p in merged_out.iterdir())[:20],
    }


@app.function(image=vllm_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=30 * 60)
def probe_vllm_merged() -> dict:
    merged_dir = "/mnt/halo/probe/merged_bf16"
    results: dict = {}
    for use_dspark in (False, True):
        key = "merged_dspark" if use_dspark else "merged_nodspark"
        proc = _start_vllm(merged_dir, use_dspark=use_dspark, log_path=f"/tmp/vllm_{key}.log")
        try:
            _wait_for_vllm(proc, timeout_s=420, log_path=f"/tmp/vllm_{key}.log")
            results[key] = _send_tool_probe(merged_dir)
        except Exception as exc:
            results[key] = {"error": str(exc)[-1500:]}
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
    return results


@app.function(image=vllm_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=2 * 3600)
def run_base_smoke_eval(n_tasks: int = 50, workers: int = 16, seed: int = 42, max_chars: int = 2000) -> dict:
    data_dir = Path(f"/mnt/halo/vloc_smoke_{n_tasks}")
    eval_out = Path(f"/mnt/halo/evals/base_smoke_{n_tasks}_seed{seed}")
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

    proc = _start_vllm(BASE_MODEL, use_dspark=True, log_path="/tmp/vllm_eval.log")
    try:
        _wait_for_vllm(proc, timeout_s=600, log_path="/tmp/vllm_eval.log")
        subprocess.run(
            [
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
                BASE_MODEL,
                "--phases",
                "ab",
                "--workers",
                str(workers),
                "--seed",
                str(seed),
                "--max-chars",
                str(max_chars),
                "--resume",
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
    return json.loads((eval_out / "aggregate.json").read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(action: str = "probe-base", n_tasks: int = 50, workers: int = 16, seed: int = 42, max_chars: int = 2000) -> None:
    if action == "probe-base":
        print(json.dumps(probe_vllm_base.remote(), indent=2))
    elif action == "probe-sft-merge":
        print(json.dumps(probe_halo_sft_merge.remote(), indent=2))
    elif action == "probe-merged-vllm":
        print(json.dumps(probe_vllm_merged.remote(), indent=2))
    elif action == "smoke-eval":
        print(json.dumps(run_base_smoke_eval.remote(n_tasks=n_tasks, workers=workers, seed=seed, max_chars=max_chars), indent=2))
    else:
        raise SystemExit(f"Unknown action: {action}")
