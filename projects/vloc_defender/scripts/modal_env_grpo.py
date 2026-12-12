import importlib
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import modal

_PARENTS = Path(__file__).resolve().parents
REPO_ROOT = _PARENTS[3] if len(_PARENTS) > 3 and (_PARENTS[3] / "halo").is_dir() else Path("/app")
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
LOCAL_MODEL_DIR = "/mnt/halo/models/Inkling-2-Mini"
DATASET_REPO = "WhiteCircleHalo/vloc-defender-phase2"

app = modal.App("inkling-vloc-env-grpo")
data_vol = modal.Volume.from_name("halo-phase4", create_if_missing=True, version=2)
adapter_vol = modal.Volume.from_name("halo-env-adapters", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")

vllm_server_image = (
    modal.Image.from_registry("vllm/vllm-openai:inkling-2-mini")
    .entrypoint([])
    .run_commands(
        f"python3 -m pip install --no-cache-dir requests huggingface_hub 'modal=={modal.__version__}'",
        "ln -sf $(which python3) /usr/local/bin/python",
    )
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True",
            "FLASHINFER_WORKSPACE_BASE": "/mnt/halo/cache/flashinfer",
            "TRITON_CACHE_DIR": "/mnt/halo/cache/triton",
            "VLLM_CACHE_ROOT": "/mnt/halo/cache/vllm",
        }
    )
)

halo_trainer_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .apt_install("bubblewrap", "ripgrep", "tree", "unzip")
    .run_commands(
        f"python3 -m pip install --no-cache-dir requests 'modal=={modal.__version__}'",
    )
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONPATH": "/app",
        }
    )
    .add_local_dir(str(REPO_ROOT / "halo"), remote_path="/app/halo")
    .add_local_dir(str(REPO_ROOT / "scripts"), remote_path="/app/scripts")
    .add_local_dir(str(REPO_ROOT / "projects/vloc_defender"), remote_path="/app/projects/vloc_defender")
)


def _token() -> str | None:
    return os.environ.get("HF_TOKEN") or None


def _ensure_local_base_model() -> str:
    dst = Path(LOCAL_MODEL_DIR)
    if (dst / "config.json").is_file() and any(dst.glob("*.safetensors")):
        return str(dst)
    hf = importlib.import_module("huggingface_hub")
    dst.mkdir(parents=True, exist_ok=True)
    hf.snapshot_download(BASE_MODEL, local_dir=str(dst), token=_token())
    data_vol.commit()
    return str(dst)


def _start_proxy(
    listen_port: int,
    upstream_base: str,
    *,
    commit_before_load: bool = False,
    reload_before_load: bool = False,
) -> ThreadingHTTPServer:
    requests = importlib.import_module("requests")
    upstream = upstream_base.rstrip("/")

    class _ProxyHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _forward(self, method: str) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length > 0 else None
            if self.path.startswith("/v1/load_lora_adapter"):
                if commit_before_load:
                    adapter_vol.commit()
                if reload_before_load:
                    adapter_vol.reload()
            headers = {
                k: v
                for k, v in self.headers.items()
                if k.lower() not in ("host", "content-length", "transfer-encoding", "connection")
            }
            resp = requests.request(
                method,
                f"{upstream}{self.path}",
                headers=headers,
                data=body,
                timeout=600,
            )
            self.send_response(resp.status_code)
            for k, v in resp.headers.items():
                if k.lower() in ("content-type", "cache-control"):
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(resp.content)))
            self.end_headers()
            self.wfile.write(resp.content)

        def do_GET(self) -> None:
            self._forward("GET")

        def do_POST(self) -> None:
            self._forward("POST")

        def do_DELETE(self) -> None:
            self._forward("DELETE")

    server = ThreadingHTTPServer(("0.0.0.0", listen_port), _ProxyHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


@app.cls(
    image=vllm_server_image,
    gpu="B200",
    volumes={"/mnt/halo": data_vol, "/mnt/adapters": adapter_vol},
    secrets=[hf_secret],
    timeout=6 * 3600,
    scaledown_window=3600,
    max_containers=1,
)
@modal.concurrent(max_inputs=64)
class VllmLoRAServer:
    @modal.enter()
    def start(self) -> None:
        requests = importlib.import_module("requests")
        model_dir = _ensure_local_base_model()
        log_path = Path("/tmp/vllm_env_server.log")
        cmd = [
            "vllm",
            "serve",
            model_dir,
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--quantization",
            "inkling2",
            "--reasoning-parser",
            "inkling",
            "--tool-call-parser",
            "inkling",
            "--enable-auto-tool-choice",
            "--return-tokens-as-token-ids",
            "--logprobs-mode",
            "processed_logprobs",
            "--max-model-len",
            "32768",
            "--enable-lora",
            "--max-loras",
            "2",
            "--max-cpu-loras",
            "4",
            "--max-lora-rank",
            "32",
            "--lora-target-modules",
            "qkvr",
            "wo_ud",
        ]
        with open(log_path, "w", encoding="utf-8") as fh:
            self._proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
        deadline = time.time() + 1800
        while time.time() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(log_path.read_text(encoding="utf-8", errors="replace")[-12000:])
            try:
                if requests.get("http://127.0.0.1:8000/health", timeout=5).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(5)
        else:
            raise TimeoutError("vLLM LoRA server did not become healthy")
        self._proxy = _start_proxy(8001, "http://127.0.0.1:8000", reload_before_load=True)

    @modal.exit()
    def stop(self) -> None:
        if getattr(self, "_proxy", None) is not None:
            self._proxy.shutdown()
        if getattr(self, "_proc", None) is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self._proc.kill()

    @modal.web_server(8001, startup_timeout=1800)
    def serve(self) -> None:
        return


def _ensure_train_split(dataset_repo: str) -> Path:
    hf = importlib.import_module("huggingface_hub")
    dst = Path("/mnt/halo/splits/phase2_train")
    manifest = dst / "manifest.csv"
    zips_dir = dst / "zips"
    if manifest.is_file() and zips_dir.is_dir() and any(zips_dir.iterdir()):
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    m_local = hf.hf_hub_download(dataset_repo, "phase2_train/manifest.csv", repo_type="dataset", token=_token())
    shutil.copy2(m_local, manifest)
    t_local = hf.hf_hub_download(dataset_repo, "phase2_train/zips_bundle.tar", repo_type="dataset", token=_token())
    with tarfile.open(t_local, "r") as tf:
        tf.extractall(dst)
    data_vol.commit()
    return dst


def _build_env_grpo_dataset(train_dir: Path, dataset_repo: str, out_path: Path, *, seed: int = 42) -> int:
    hf = importlib.import_module("huggingface_hub")
    build_branches = importlib.import_module("projects.vloc_defender.data_pipeline.build_grpo_branches")
    sandbox_mod = importlib.import_module("projects.vloc_defender.env.sandbox")

    excl_dir = Path("/tmp/env_grpo_excl")
    excl_dir.mkdir(parents=True, exist_ok=True)
    excl_paths: list[Path] = []
    for split in ("phase2_dev", "fresh_2026_eval"):
        local = hf.hf_hub_download(dataset_repo, f"{split}/manifest.csv", repo_type="dataset", token=_token())
        dst = excl_dir / f"{split}.csv"
        shutil.copy2(local, dst)
        excl_paths.append(dst)

    pairs = build_branches.load_disjoint_train_pairs(
        train_dir / "manifest.csv", train_dir / "zips", excl_paths, seed=seed
    )
    rows: list[dict[str, Any]] = []
    rng = random.Random(seed)
    for p in pairs:
        prompt = sandbox_mod.build_user_prompt(p["cwe_descriptions"])
        for phase in ("a", "b"):
            rows.append(
                {
                    "prompt": prompt,
                    "answer": json.dumps(
                        {"alpha_id": p["alpha_id"], "phase": phase, "gt_files": p["ground_truth_files"]},
                        separators=(",", ":"),
                    ),
                }
            )
    rng.shuffle(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return len(rows)


@app.function(
    image=halo_trainer_image,
    gpu="B200",
    volumes={"/mnt/halo": data_vol, "/mnt/adapters": adapter_vol},
    secrets=[hf_secret],
    timeout=6 * 3600,
)
def run_env_grpo_trainer(
    server_url: str,
    run_name: str,
    repo_id: str,
    *,
    dataset_repo: str = DATASET_REPO,
    max_steps: int = 80,
    lr: float = 3e-5,
    beta: float = 0.02,
    save_steps: int = 20,
    skip_upload: bool = False,
) -> dict[str, Any]:
    yaml = importlib.import_module("yaml")
    requests = importlib.import_module("requests")
    hf = importlib.import_module("huggingface_hub")

    model_dir = _ensure_local_base_model()
    train_dir = _ensure_train_split(dataset_repo)
    ds_path = Path("/mnt/halo/env_grpo/train.jsonl")
    n_rows = _build_env_grpo_dataset(train_dir, dataset_repo, ds_path)
    sys.stdout.write(f"ENV_GRPO_DATASET: {n_rows} rows written to {ds_path}\n")
    sys.stdout.flush()

    proxy = _start_proxy(8000, server_url, commit_before_load=True)
    deadline = time.time() + 1800
    while time.time() < deadline:
        try:
            if requests.get("http://127.0.0.1:8000/health", timeout=15).status_code == 200:
                break
        except Exception:
            pass
        time.sleep(5)
    else:
        proxy.shutdown()
        raise TimeoutError(f"vLLM server at {server_url} did not respond healthy via local proxy")

    run_root = Path("/mnt/halo/env_grpo_runs") / run_name
    ckpt_dir = run_root / "ckpt"
    merged_dir = run_root / "merged_vllm"
    run_root.mkdir(parents=True, exist_ok=True)

    base_cfg = Path("/app/projects/vloc_defender/configs/env_grpo_inkling2_mini_base.yaml")
    cfg = yaml.safe_load(base_cfg.read_text(encoding="utf-8"))
    cfg["model_name_or_path"] = model_dir
    cfg["dataset"] = [str(ds_path)]
    cfg["output_dir"] = str(ckpt_dir)
    cfg["max_steps"] = int(max_steps)
    cfg["learning_rate"] = float(lr)
    cfg["beta"] = float(beta)
    cfg["save_steps"] = int(save_steps)
    cfg_path = run_root / "effective_env_grpo.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    log_path = run_root / "train.log"
    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "--standalone",
        "/app/projects/vloc_defender/scripts/train_env_grpo.py",
        str(cfg_path),
    ]
    try:
        with open(log_path, "w", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(
                cmd, cwd="/app", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                log_fh.write(line)
            exit_code = proc.wait()
        if exit_code != 0:
            raise RuntimeError(f"Environmental GRPO failed with exit code {exit_code}")
    finally:
        proxy.shutdown()

    saved = sorted(
        (p for p in ckpt_dir.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[1]) if p.name.split("-")[1].isdigit() else 0,
    )
    adapter_src = ckpt_dir if (ckpt_dir / "adapter_model.safetensors").is_file() else (saved[-1] if saved else None)
    if adapter_src is None:
        raise RuntimeError(f"No adapter_model.safetensors found in {ckpt_dir}")

    export_merged = importlib.import_module("projects.vloc_defender.scripts.export_merged")
    merge_report = export_merged.export_streaming_merged(
        adapter_src, merged_dir, base_model=model_dir, halo_root=Path("/app")
    )
    sys.stdout.write("STREAMING_MERGE: " + json.dumps(merge_report) + "\n")
    sys.stdout.flush()

    meta_dir = merged_dir / "train_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    for fp in (log_path, cfg_path):
        shutil.copy2(fp, meta_dir / fp.name)
    (meta_dir / "merge_report.json").write_text(json.dumps(merge_report, indent=2), encoding="utf-8")

    ckpts_dst = merged_dir / "checkpoints"
    for ck in saved:
        dst_ck = ckpts_dst / ck.name
        dst_ck.mkdir(parents=True, exist_ok=True)
        for fname in ("adapter_model.safetensors", "adapter_config.json"):
            src_f = ck / fname
            if src_f.is_file():
                shutil.copy2(src_f, dst_ck / fname)

    data_vol.commit()
    if skip_upload:
        sys.stdout.write(f"SKIP_UPLOAD: merged checkpoint saved locally at {merged_dir}\n")
        return {"run_name": run_name, "repo_id": None, "merge_report": merge_report}

    api = hf.HfApi(token=_token())
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(merged_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload streaming-merged {run_name}",
    )
    sys.stdout.write(f"UPLOADED_MODEL: {repo_id}\n")
    return {"run_name": run_name, "repo_id": repo_id, "merge_report": merge_report}


@app.local_entrypoint()
def main(
    run_name: str = "envgrpo_base_r32_smoke3",
    repo_id: str = "WhiteCircleHalo/inkling2-mini-vloc-envgrpo-v1",
    max_steps: int = 3,
    lr: float = 3e-5,
    beta: float = 0.02,
    save_steps: int = 20,
    skip_upload: bool = False,
) -> None:
    server_url = VllmLoRAServer().serve.get_web_url()
    if not server_url:
        raise RuntimeError("VllmLoRAServer web URL was not assigned")
    sys.stdout.write(f"VLLM_LORA_SERVER_URL: {server_url}\n")
    sys.stdout.flush()
    res = run_env_grpo_trainer.remote(
        server_url,
        run_name,
        repo_id,
        max_steps=max_steps,
        lr=lr,
        beta=beta,
        save_steps=save_steps,
        skip_upload=skip_upload,
    )
    sys.stdout.write(json.dumps(res, indent=2) + "\n")
