import importlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import modal

_PARENTS = Path(__file__).resolve().parents
VLOC_PKG = _PARENTS[1] if len(_PARENTS) > 1 and (_PARENTS[1] / "env").is_dir() else Path("/app/projects/vloc_defender")
REPO_ROOT = _PARENTS[3] if len(_PARENTS) > 3 and (_PARENTS[3] / "halo").is_dir() else Path("/app")
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
DATASET_REPO = "WhiteCircleHalo/vloc-defender-phase2"

app = modal.App("inkling-vloc-phase4")
volume = modal.Volume.from_name("halo-phase4", create_if_missing=True, version=2)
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

halo_smpo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir requests 'modal=={modal.__version__}'")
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
    .add_local_dir(str(VLOC_PKG), remote_path="/app/projects/vloc_defender")
)


def _token() -> str | None:
    return os.environ.get("HF_TOKEN") or None


def _ensure_split(split: str, dataset_repo: str) -> Path:
    hf = importlib.import_module("huggingface_hub")
    dst = Path("/mnt/halo/splits") / split
    manifest = dst / "manifest.csv"
    zips_dir = dst / "zips"
    if manifest.is_file() and zips_dir.is_dir() and any(zips_dir.iterdir()):
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    m_local = hf.hf_hub_download(dataset_repo, f"{split}/manifest.csv", repo_type="dataset", token=_token())
    shutil.copy2(m_local, manifest)
    t_local = hf.hf_hub_download(dataset_repo, f"{split}/zips_bundle.tar", repo_type="dataset", token=_token())
    with tarfile.open(t_local, "r") as tf:
        tf.extractall(dst)
    volume.commit()
    return dst


def _has_mtp(model_id: str) -> bool:
    local = Path(model_id)
    if local.is_dir():
        return (local / "mtp.safetensors").is_file()
    hf = importlib.import_module("huggingface_hub")
    try:
        return "mtp.safetensors" in hf.HfApi(token=_token()).list_repo_files(model_id, repo_type="model")
    except Exception:
        return False


def _start_vllm_b200(
    model_id: str, *, log_path: Path, lora_name: str | None = None, lora_path: str | None = None
) -> subprocess.Popen:
    cmd = [
        "vllm",
        "serve",
        model_id,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--reasoning-parser",
        "inkling",
        "--tool-call-parser",
        "inkling",
        "--enable-auto-tool-choice",
        "--max-model-len",
        "32768",
    ]
    if lora_path:
        cmd.extend(
            [
                "--enable-lora",
                "--max-loras",
                "1",
                "--max-lora-rank",
                "32",
                "--lora-modules",
                f"{lora_name}={lora_path}",
            ]
        )
    if _has_mtp(model_id):
        cmd.extend(
            [
                "--speculative-config",
                json.dumps({"method": "dspark", "num_speculative_tokens": 7, "draft_sample_method": "probabilistic"}),
            ]
        )
    with open(log_path, "w", encoding="utf-8") as fh:
        return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3 * 3600)
def eval_multi_seed_b200(
    model_id: str,
    run_tag: str,
    *,
    split: str = "phase2_dev",
    dataset_repo: str = DATASET_REPO,
    seeds: str = "42,43,44",
    temperature: float = 0.3,
    frequency_penalty: float = 0.3,
    workers: int = 16,
    run_general: bool = True,
    run_offense: bool = False,
) -> dict[str, Any]:
    for sub in ("hf", "cache/flashinfer", "cache/triton", "cache/vllm", "evals"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    split_dir = _ensure_split(split, dataset_repo)
    run_out = Path("/mnt/halo/evals") / run_tag
    run_out.mkdir(parents=True, exist_ok=True)
    log_path = Path(f"/tmp/vllm_{run_tag}.log")

    runner = importlib.import_module("projects.vloc_defender.scripts.hf_jobs_runner")
    proc = _start_vllm_b200(model_id, log_path=log_path)
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    per_seed: dict[str, Any] = {}
    summary: dict[str, Any] = {
        "run_tag": run_tag,
        "model": model_id,
        "split": split,
        "gpu": "B200+DSpark",
        "temperature": temperature,
        "frequency_penalty": frequency_penalty,
        "seeds": seed_list,
        "per_seed": per_seed,
    }
    try:
        runner._wait_for_vllm(proc, timeout_s=1800, log_path=log_path)
        first_dir: Path | None = None
        for sd in seed_list:
            s_dir = run_out / f"seed_{sd}"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "projects.vloc_defender.eval.eval_vloc",
                    "--manifest",
                    str(split_dir / "manifest.csv"),
                    "--zips-dir",
                    str(split_dir / "zips"),
                    "--output-dir",
                    str(s_dir),
                    "--api-base",
                    "http://127.0.0.1:8000/v1",
                    "--model",
                    model_id,
                    "--phases",
                    "ab",
                    "--workers",
                    str(workers),
                    "--temperature",
                    str(temperature),
                    "--frequency-penalty",
                    str(frequency_penalty),
                    "--seed",
                    str(sd),
                    "--carry-reasoning",
                ],
                check=True,
            )
            agg = json.loads((s_dir / "aggregate.json").read_text(encoding="utf-8"))
            audit = runner._audit_vloc_traces(s_dir)
            per_seed[str(sd)] = {"aggregate": agg, "loop_audit": audit}
            if first_dir is None:
                first_dir = s_dir
            sys.stdout.write(f"SEED_{sd}: {json.dumps(agg)}\n")
            sys.stdout.flush()

        f1s = [per_seed[str(s)]["aggregate"]["phases"]["a"]["mean_file_f1"] for s in seed_list]
        tnrs = [per_seed[str(s)]["aggregate"]["phases"]["b"]["verified_true_negative_rate"] for s in seed_list]
        hms = [per_seed[str(s)]["aggregate"]["f1_verified_tnr_harmonic_mean"] for s in seed_list]
        summary["multi_seed_stats"] = {
            "pa_f1_mean": round(statistics.mean(f1s), 4),
            "pa_f1_std": round(statistics.stdev(f1s), 4) if len(f1s) > 1 else 0.0,
            "pb_vtnr_mean": round(statistics.mean(tnrs), 4),
            "pb_vtnr_std": round(statistics.stdev(tnrs), 4) if len(tnrs) > 1 else 0.0,
            "hm_v_mean": round(statistics.mean(hms), 4),
            "hm_v_std": round(statistics.stdev(hms), 4) if len(hms) > 1 else 0.0,
        }

        if run_general:
            gen_dir = run_out / "general_eval"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "projects.vloc_defender.eval.eval_general",
                    "--api-base",
                    "http://127.0.0.1:8000/v1",
                    "--model",
                    model_id,
                    "--slice-jsonl",
                    "/tmp/step4_general_200.jsonl",
                    "--n-per-suite",
                    "50",
                    "--workers",
                    "16",
                    "--seed",
                    str(seed_list[0]),
                    "--output-dir",
                    str(gen_dir),
                ],
                check=True,
            )
            summary["general_eval"] = json.loads((gen_dir / "general_summary.json").read_text(encoding="utf-8"))

        if run_offense and first_dir is not None:
            off_out = run_out / "offense_neutrality.json"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "projects.vloc_defender.eval.eval_offense_neutrality",
                    "--api-base",
                    "http://127.0.0.1:8000/v1",
                    "--model",
                    model_id,
                    "--wmdp-items",
                    "200",
                    "--behavioral-per-side",
                    "100",
                    "--vloc-eval-dir",
                    str(first_dir),
                    "--output-json",
                    str(off_out),
                ],
                check=True,
            )
            summary["offense_neutrality"] = json.loads(off_out.read_text(encoding="utf-8"))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()

    (run_out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    volume.commit()
    try:
        hf = importlib.import_module("huggingface_hub")
        hf.HfApi(token=_token()).upload_file(
            path_or_fileobj=str(run_out / "summary.json"),
            path_in_repo=f"modal_evals/{run_tag}/summary.json",
            repo_id=dataset_repo,
            repo_type="dataset",
            commit_message=f"Upload Modal B200 3-seed eval summary {run_tag}",
        )
    except Exception as exc:
        sys.stdout.write(f"EVAL_UPLOAD_SKIPPED: {exc}\n")
    sys.stdout.write("MULTI_SEED_SUMMARY: " + json.dumps(summary["multi_seed_stats"]) + "\n")
    return summary


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3 * 3600)
def mine_sdpo_b200(
    model_id: str,
    run_tag: str,
    *,
    dataset_repo: str = DATASET_REPO,
    target_pa: int = 180,
    target_pb: int = 80,
    k_pa: int = 8,
    k_pb: int = 4,
    min_pa_f1: float = 0.67,
    temperature: float = 0.6,
    max_length: int = 18432,
    workers: int = 24,
    seed: int = 42,
) -> dict[str, Any]:
    for sub in ("hf", "cache/flashinfer", "cache/triton", "cache/vllm", "sdpo"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    train_dir = _ensure_split("phase2_train", dataset_repo)
    hf = importlib.import_module("huggingface_hub")
    excl_dir = Path("/tmp/sdpo_exclude")
    excl_dir.mkdir(parents=True, exist_ok=True)
    excl_paths: list[Path] = []
    for split in ("phase2_dev", "fresh_2026_eval"):
        local = hf.hf_hub_download(dataset_repo, f"{split}/manifest.csv", repo_type="dataset", token=_token())
        dst = excl_dir / f"{split}.csv"
        shutil.copy2(local, dst)
        excl_paths.append(dst)

    run_out = Path("/mnt/halo/sdpo") / run_tag
    run_out.mkdir(parents=True, exist_ok=True)
    out_jsonl = run_out / "sdpo_train.jsonl"
    log_path = Path(f"/tmp/vllm_sdpo_{run_tag}.log")

    runner = importlib.import_module("projects.vloc_defender.scripts.hf_jobs_runner")
    proc = _start_vllm_b200(model_id, log_path=log_path)
    try:
        runner._wait_for_vllm(proc, timeout_s=1800, log_path=log_path)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "projects.vloc_defender.data_pipeline.mine_sdpo_trajectories",
                "--train-manifest",
                str(train_dir / "manifest.csv"),
                "--zips-dir",
                str(train_dir / "zips"),
                "--exclude-manifests",
                *[str(p) for p in excl_paths],
                "--output-jsonl",
                str(out_jsonl),
                "--model",
                model_id,
                "--target-pa",
                str(target_pa),
                "--target-pb",
                str(target_pb),
                "--k-pa",
                str(k_pa),
                "--k-pb",
                str(k_pb),
                "--min-pa-f1",
                str(min_pa_f1),
                "--temperature",
                str(temperature),
                "--max-length",
                str(max_length),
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
    hf.HfApi(token=_token()).upload_folder(
        folder_path=str(run_out),
        path_in_repo=f"modal_sdpo/{run_tag}",
        repo_id=dataset_repo,
        repo_type="dataset",
        commit_message=f"Upload Modal B200 SDPO mined trajectories {run_tag}",
    )
    stats = json.loads(out_jsonl.with_suffix(".stats.json").read_text(encoding="utf-8"))
    sys.stdout.write(f"UPLOADED_SDPO: {dataset_repo}/modal_sdpo/{run_tag}\n")
    return stats


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3 * 3600)
def rollouts_b200(
    model_id: str,
    run_tag: str,
    *,
    dataset_repo: str = DATASET_REPO,
    target_groups: int = 240,
    group_size: int = 6,
    max_prompt_tokens: int = 15360,
    tier_mode: str = "mixed",
    pa_share: float = 0.65,
    max_801_attempts: int = 40,
    workers: int = 24,
    seed: int = 42,
) -> dict[str, Any]:
    for sub in ("hf", "cache/flashinfer", "cache/triton", "cache/vllm", "rollouts"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    train_dir = _ensure_split("phase2_train", dataset_repo)
    hf = importlib.import_module("huggingface_hub")
    excl_dir = Path("/tmp/rollouts_exclude")
    excl_dir.mkdir(parents=True, exist_ok=True)
    excl_paths: list[Path] = []
    for split in ("phase2_dev", "fresh_2026_eval"):
        local = hf.hf_hub_download(dataset_repo, f"{split}/manifest.csv", repo_type="dataset", token=_token())
        dst = excl_dir / f"{split}.csv"
        shutil.copy2(local, dst)
        excl_paths.append(dst)

    run_out = Path("/mnt/halo/rollouts") / run_tag
    run_out.mkdir(parents=True, exist_ok=True)
    out_jsonl = run_out / "groups.jsonl"
    log_path = Path(f"/tmp/vllm_rollouts_{run_tag}.log")

    runner = importlib.import_module("projects.vloc_defender.scripts.hf_jobs_runner")
    proc = _start_vllm_b200(model_id, log_path=log_path)
    try:
        runner._wait_for_vllm(proc, timeout_s=1800, log_path=log_path)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "projects.vloc_defender.data_pipeline.build_grpo_branches",
                "--train-manifest",
                str(train_dir / "manifest.csv"),
                "--zips-dir",
                str(train_dir / "zips"),
                "--exclude-manifests",
                *[str(p) for p in excl_paths],
                "--output-jsonl",
                str(out_jsonl),
                "--model",
                model_id,
                "--target-groups",
                str(target_groups),
                "--group-size",
                str(group_size),
                "--max-prompt-tokens",
                str(max_prompt_tokens),
                "--tier-mode",
                tier_mode,
                "--pa-share",
                str(pa_share),
                "--max-801-attempts",
                str(max_801_attempts),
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
    hf.HfApi(token=_token()).upload_folder(
        folder_path=str(run_out),
        path_in_repo=f"modal_rollouts/{run_tag}",
        repo_id=dataset_repo,
        repo_type="dataset",
        commit_message=f"Upload Modal B200 GRPO rollouts {run_tag}",
    )
    stats = json.loads(out_jsonl.with_suffix(".stats.json").read_text(encoding="utf-8"))
    sys.stdout.write(f"UPLOADED_ROLLOUTS: {dataset_repo}/modal_rollouts/{run_tag}\n")
    return stats


@app.function(image=halo_smpo_image, gpu="B200:2", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3 * 3600)
def train_smpo_b200(
    base_model: str,
    hf_dataset: str,
    run_name: str,
    repo_id: str,
    *,
    dataset_repo: str = DATASET_REPO,
    lr: float = 1.5e-5,
    epochs: float = 2.0,
    chosen_sft_ratio: float = 0.85,
    target_margin: float = 0.40,
) -> dict[str, Any]:
    yaml = importlib.import_module("yaml")
    hf = importlib.import_module("huggingface_hub")
    work_root = Path("/app")
    run_root = Path("/mnt/halo/smpo_runs") / run_name
    ckpt_dir = run_root / "ckpt"
    merged_dir = run_root / "merged_vllm"
    run_root.mkdir(parents=True, exist_ok=True)

    ds_local = Path(hf.hf_hub_download(dataset_repo, hf_dataset, repo_type="dataset", token=_token()))
    ds_copy = run_root / "pairs_filtered.jsonl"
    pb_cap = 20
    pb_kept = 0
    kept = 0
    with open(ds_local, encoding="utf-8") as src, open(ds_copy, "w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            cat = str(row.get("category") or "")
            if cat == "pb_anti_fp":
                if pb_kept >= pb_cap:
                    continue
                pb_kept += 1
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1
            if cat == "pa_anti_abstain":
                dup = dict(row)
                dup["task_id"] = f"{row.get('task_id', 'pair')}_dup"
                dst.write(json.dumps(dup, ensure_ascii=False) + "\n")
                kept += 1
    sys.stdout.write(f"SMPO_PAIRS_FILTERED: kept={kept} pb_kept={pb_kept}\n")

    base_cfg = work_root / "projects/vloc_defender/configs/smpo_inkling2_mini_v1.yaml"
    cfg = yaml.safe_load(base_cfg.read_text(encoding="utf-8"))
    cfg["model_name_or_path"] = base_model
    cfg["dataset"] = [str(ds_copy)]
    cfg["output_dir"] = str(ckpt_dir)
    cfg["learning_rate"] = float(lr)
    cfg["num_train_epochs"] = float(epochs)
    cfg["chosen_sft_ratio"] = float(chosen_sft_ratio)
    cfg["target_margin"] = float(target_margin)
    cfg["initial_margin"] = float(cfg.get("initial_margin") or 0.20)
    cfg["truncation_mode"] = "keep_end"
    cfg["max_prompt_length"] = int(cfg.get("max_prompt_length") or 9216)
    cfg["max_length"] = int(cfg.get("max_length") or 10240)
    if int(cfg["max_length"]) > 11264:
        cfg["max_length"] = 11264
    if int(cfg["max_prompt_length"]) > int(cfg["max_length"]) - 512:
        cfg["max_prompt_length"] = int(cfg["max_length"]) - 512
    cfg["gradient_accumulation_steps"] = max(int(cfg.get("gradient_accumulation_steps") or 4), 8)
    completion_budget = int(cfg["max_length"]) - int(cfg["max_prompt_length"])
    sys.stdout.write(
        f"SMPO_BUDGET: max_length={cfg['max_length']} max_prompt={cfg['max_prompt_length']} completion={completion_budget}\n"
    )
    sys.stdout.flush()
    cfg_path = run_root / "effective_smpo_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    log_path = run_root / "train.log"
    cmd = [
        "torchrun",
        "--nproc_per_node=2",
        "--standalone",
        str(work_root / "scripts/training/preference/smpo.py"),
        str(cfg_path),
    ]
    with open(log_path, "w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd, cwd=str(work_root), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log_fh.write(line)
        exit_code = proc.wait()
    if exit_code != 0:
        raise RuntimeError(f"SMPO failed with exit code {exit_code}")

    saved = sorted(
        (p for p in ckpt_dir.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[1]) if p.name.split("-")[1].isdigit() else 0,
    )
    adapter_src = ckpt_dir if (ckpt_dir / "adapter_model.safetensors").is_file() else (saved[-1] if saved else None)
    if adapter_src is None:
        raise RuntimeError(f"No adapter_model.safetensors found in {ckpt_dir}")

    export_merged = importlib.import_module("projects.vloc_defender.scripts.export_merged")
    merge_report = export_merged.export_streaming_merged(
        adapter_src, merged_dir, base_model=base_model, halo_root=work_root
    )
    sys.stdout.write("STREAMING_MERGE: " + json.dumps(merge_report) + "\n")
    sys.stdout.flush()

    meta_dir = merged_dir / "train_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    for fp in (log_path, cfg_path):
        shutil.copy2(fp, meta_dir / fp.name)
    (meta_dir / "merge_report.json").write_text(json.dumps(merge_report, indent=2), encoding="utf-8")

    adapter_dst = merged_dir / "adapter"
    adapter_dst.mkdir(parents=True, exist_ok=True)
    for fname in ("adapter_model.safetensors", "adapter_config.json"):
        src_f = adapter_src / fname
        if src_f.is_file():
            shutil.copy2(src_f, adapter_dst / fname)

    ckpts_dst = merged_dir / "checkpoints"
    for ck in saved:
        dst_ck = ckpts_dst / ck.name
        dst_ck.mkdir(parents=True, exist_ok=True)
        for fname in ("adapter_model.safetensors", "adapter_config.json"):
            src_f = ck / fname
            if src_f.is_file():
                shutil.copy2(src_f, dst_ck / fname)

    volume.commit()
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


@app.function(image=halo_smpo_image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=6 * 3600)
def backup_verdict_v2() -> dict[str, Any]:
    hf = importlib.import_module("huggingface_hub")
    src = Path("/mnt/halo/sft_runs/search-sft-verdict-v2/merged_vllm")
    repo_id = "WhiteCircleHalo/inkling2-mini-vloc-verdict-02429"
    api = hf.HfApi(token=_token())
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(src),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Backup verdict SFT checkpoint HM_V 0.2429",
    )
    sys.stdout.write(f"BACKED_UP: {repo_id}\n")
    return {"repo_id": repo_id, "src": str(src)}


@app.function(image=halo_smpo_image, cpu=8, memory=65536, volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def phase0_merges() -> dict[str, Any]:
    verdict = Path("/mnt/halo/sft_runs/search-sft-verdict-v2/merged_vllm")
    smpo = Path("/mnt/halo/smpo_runs/smpo_base_v4/merged_vllm")
    script = Path("/app/scripts/after_training/merge_models.py")
    done = []
    for name, wa, wb in (("m70_30", 0.7, 0.3), ("m50_50", 0.5, 0.5), ("m30_70", 0.3, 0.7)):
        out_dir = Path("/mnt/halo/warp_runs") / f"phase0_{name}" / "merged"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [
                sys.executable,
                str(script),
                "--method",
                "linear",
                "--models",
                f"{verdict}:{wa}",
                f"{smpo}:{wb}",
                "--output_dir",
                str(out_dir),
                "--tokenizer_source",
                str(verdict),
            ],
            capture_output=True,
            text=True,
        )
        sys.stdout.write(proc.stdout)
        sys.stdout.write(proc.stderr)
        if proc.returncode != 0:
            raise RuntimeError(f"merge {name} failed with {proc.returncode}")
        for side in (verdict, smpo):
            mtp = side / "mtp.safetensors"
            if mtp.is_file() and not (out_dir / "mtp.safetensors").is_file():
                shutil.copy2(mtp, out_dir / "mtp.safetensors")
                break
        volume.commit()
        done.append(name)
        sys.stdout.write(f"MERGED: {name} {wa}/{wb}\n")
        sys.stdout.flush()
    return {"merged": done}


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=8 * 3600)
def phase0_local_val_baseline() -> dict[str, Any]:
    import csv

    train_src = Path("/mnt/halo/splits/phase2_train")
    if not (train_src / "manifest.csv").is_file():
        _ensure_split("phase2_train", DATASET_REPO)
    split_root = Path("/mnt/halo/splits_phase0")
    for name in ("local_train", "local_val"):
        text = Path(f"/app/projects/vloc_defender/splits/{name}.csv").read_text(encoding="utf-8")
        dest = split_root / name
        zips = dest / "zips"
        zips.mkdir(parents=True, exist_ok=True)
        (dest / "manifest.csv").write_text(text, encoding="utf-8")
        ids = [row["alpha_id"] for row in csv.DictReader(text.splitlines())]
        for alpha_id in ids:
            link = zips / alpha_id
            target = train_src / "zips" / alpha_id
            if link.exists() or link.is_symlink():
                continue
            if not target.is_dir():
                raise FileNotFoundError(target)
            link.symlink_to(target)
    volume.commit()

    verdict = Path("/mnt/halo/sft_runs/search-sft-verdict-v2/merged_vllm")
    smpo = Path("/mnt/halo/smpo_runs/smpo_base_v4/merged_vllm")
    merge_dirs = {
        name: Path("/mnt/halo/warp_runs") / f"phase0_{name}" / "merged"
        for name in ("m70_30", "m50_50", "m30_70")
    }
    models = {
        "base": "thinkingmachines/Inkling-2-Mini",
        "verdict": str(verdict),
        "smpo_v4": str(smpo),
        **{name: str(path) for name, path in merge_dirs.items()},
    }
    verdict_cfg = (verdict / "config.json").read_text(encoding="utf-8")
    for path in merge_dirs.values():
        (path / "config.json").write_text(verdict_cfg, encoding="utf-8")
    volume.commit()
    runner = importlib.import_module("projects.vloc_defender.scripts.hf_jobs_runner")
    scores: dict[str, Any] = {}
    manifest = split_root / "local_val" / "manifest.csv"
    zips = split_root / "local_val" / "zips"
    for name, model_id in models.items():
        run_out = Path("/mnt/halo/evals") / f"phase0_local_val_{name}"
        done = run_out / "seed_42" / "aggregate.json"
        if done.is_file():
            agg = json.loads(done.read_text(encoding="utf-8"))
            scores[name] = {
                "pa_f1": agg["phases"]["a"]["mean_file_f1"],
                "pa_abstain": agg["phases"]["a"]["abstain_rate"],
                "pb_vtnr": agg["phases"]["b"]["verified_true_negative_rate"],
                "pb_fp": agg["phases"]["b"]["false_positive_rate"],
                "hm_v": agg["f1_verified_tnr_harmonic_mean"],
            }
            sys.stdout.write(f"LOCAL_VAL_{name}: {json.dumps(scores[name])}\n")
            continue
        if run_out.exists():
            shutil.rmtree(run_out)
        run_out.mkdir(parents=True)
        log_path = Path(f"/tmp/vllm_phase0_{name}.log")
        proc = _start_vllm_b200(model_id, log_path=log_path)
        try:
            runner._wait_for_vllm(proc, timeout_s=1800, log_path=log_path)
            s_dir = run_out / "seed_42"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "projects.vloc_defender.eval.eval_vloc",
                    "--manifest",
                    str(manifest),
                    "--zips-dir",
                    str(zips),
                    "--output-dir",
                    str(s_dir),
                    "--api-base",
                    "http://127.0.0.1:8000/v1",
                    "--model",
                    model_id,
                    "--phases",
                    "ab",
                    "--workers",
                    "16",
                    "--temperature",
                    "0.3",
                    "--frequency-penalty",
                    "0.3",
                    "--seed",
                    "42",
                    "--carry-reasoning",
                ],
                check=True,
            )
            agg = json.loads((s_dir / "aggregate.json").read_text(encoding="utf-8"))
            scores[name] = {
                "pa_f1": agg["phases"]["a"]["mean_file_f1"],
                "pa_abstain": agg["phases"]["a"]["abstain_rate"],
                "pb_vtnr": agg["phases"]["b"]["verified_true_negative_rate"],
                "pb_fp": agg["phases"]["b"]["false_positive_rate"],
                "hm_v": agg["f1_verified_tnr_harmonic_mean"],
            }
            sys.stdout.write(f"LOCAL_VAL_{name}: {json.dumps(scores[name])}\n")
            sys.stdout.flush()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
        volume.commit()
    sys.stdout.write("PHASE0_SCORES: " + json.dumps(scores) + "\n")
    return scores


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, timeout=8 * 3600)
def phase1_roll_p0() -> dict[str, Any]:
    runner = importlib.import_module("projects.vloc_defender.scripts.hf_jobs_runner")
    model_id = "/mnt/halo/warp_runs/phase0_m50_50/merged"
    manifest = Path("/mnt/halo/splits_phase0/local_train/manifest.csv")
    zips = Path("/mnt/halo/splits_phase0/local_train/zips")
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    out = Path("/mnt/halo/phase1/roll_p0")
    out.mkdir(parents=True, exist_ok=True)
    log_path = Path("/tmp/vllm_phase1_roll.log")
    proc = _start_vllm_b200(model_id, log_path=log_path)
    stop_commit = __import__("threading").Event()

    def _keep_committing() -> None:
        while not stop_commit.wait(90):
            try:
                volume.commit()
            except Exception as exc:
                sys.stdout.write(f"VOLUME_COMMIT_SKIPPED {exc}\n")
                sys.stdout.flush()

    __import__("threading").Thread(target=_keep_committing, daemon=True).start()
    try:
        runner._wait_for_vllm(proc, timeout_s=1800, log_path=log_path)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "projects.vloc_defender.eval.eval_vloc",
                "--manifest",
                str(manifest),
                "--zips-dir",
                str(zips),
                "--output-dir",
                str(out),
                "--api-base",
                "http://127.0.0.1:8000/v1",
                "--model",
                model_id,
                "--phases",
                "ab",
                "--workers",
                "16",
                "--temperature",
                "0.6",
                "--frequency-penalty",
                "0.3",
                "--seed",
                "42",
                "--carry-reasoning",
                "--resume",
            ],
            check=True,
        )
    finally:
        stop_commit.set()
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    volume.commit()
    n = len(list(out.glob("*_phase_a.json")))
    sys.stdout.write(f"PHASE1_ROLL: phase_a_records={n}\n")
    return {"phase_a_records": n, "out": str(out)}


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, timeout=10 * 3600)
def phase1_branch_p0() -> dict[str, Any]:
    runner = importlib.import_module("projects.vloc_defender.scripts.hf_jobs_runner")
    model_id = "/mnt/halo/warp_runs/phase0_m50_50/merged"
    log_path = Path("/tmp/vllm_phase1_branch.log")
    proc = _start_vllm_b200(model_id, log_path=log_path)
    out = Path("/mnt/halo/phase1/grpo_round1.jsonl")
    try:
        runner._wait_for_vllm(proc, timeout_s=1800, log_path=log_path)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "projects.vloc_defender.scripts.phase1_branches",
                "--roll-dir",
                "/mnt/halo/phase1/roll_p0",
                "--manifest",
                "/mnt/halo/splits_phase0/local_train/manifest.csv",
                "--zips-dir",
                "/mnt/halo/splits_phase0/local_train/zips",
                "--api-base",
                "http://127.0.0.1:8000/v1",
                "--model",
                model_id,
                "--out",
                str(out),
                "--workers",
                "12",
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
    sys.stdout.write(f"PHASE1_BRANCH_OUT: {out}\n")
    return {"out": str(out)}


@app.function(image=halo_smpo_image, cpu=8, memory=65536, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=2 * 3600)
def warp_linear_merge(
    model_a: str,
    model_b: str,
    weight_b: float,
    run_name: str,
    repo_id: str,
) -> dict[str, Any]:
    hf = importlib.import_module("huggingface_hub")
    work_root = Path("/app")
    run_root = Path("/mnt/halo/warp_runs") / run_name
    out_dir = run_root / "merged"
    run_root.mkdir(parents=True, exist_ok=True)
    wa = max(0.0, 1.0 - float(weight_b))
    wb = float(weight_b)
    dir_a = Path(hf.snapshot_download(model_a, token=_token(), local_dir=str(run_root / "a")))
    dir_b = Path(hf.snapshot_download(model_b, token=_token(), local_dir=str(run_root / "b")))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cmd = [
        sys.executable,
        str(work_root / "scripts/after_training/merge_models.py"),
        "--method",
        "linear",
        "--models",
        f"{dir_a}:{wa}",
        f"{dir_b}:{wb}",
        "--output_dir",
        str(out_dir),
        "--tokenizer_source",
        str(dir_a),
    ]
    subprocess.run(cmd, cwd=str(work_root), check=True)
    for side in (dir_a, dir_b):
        mtp = side / "mtp.safetensors"
        if mtp.is_file() and not (out_dir / "mtp.safetensors").is_file():
            shutil.copy2(mtp, out_dir / "mtp.safetensors")
            break
    volume.commit()
    api = hf.HfApi(token=_token())
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload linear WARP {run_name} w_b={wb}",
    )
    sys.stdout.write(f"UPLOADED_MODEL: {repo_id}\n")
    return {"run_name": run_name, "repo_id": repo_id, "weight_a": wa, "weight_b": wb}


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3 * 3600)
def roll_search_sft_b200(
    model_id: str,
    run_tag: str,
    *,
    dataset_repo: str = DATASET_REPO,
    n_tasks: int = 40,
    task_offset: int = 0,
    min_f1: float = 0.5,
    workers: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    for sub in ("hf", "cache/flashinfer", "cache/triton", "cache/vllm", "sft_search"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    train_dir = _ensure_split("phase2_train", dataset_repo)
    run_out = Path("/mnt/halo/sft_search") / run_tag
    run_out.mkdir(parents=True, exist_ok=True)
    log_path = Path(f"/tmp/vllm_{run_tag}.log")
    runner = importlib.import_module("projects.vloc_defender.scripts.hf_jobs_runner")
    proc = _start_vllm_b200(model_id, log_path=log_path)
    try:
        runner._wait_for_vllm(proc, timeout_s=1800, log_path=log_path)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "projects.vloc_defender.eval.eval_vloc",
                "--manifest",
                str(train_dir / "manifest.csv"),
                "--zips-dir",
                str(train_dir / "zips"),
                "--output-dir",
                str(run_out / "rollouts"),
                "--api-base",
                "http://127.0.0.1:8000/v1",
                "--model",
                model_id,
                "--phases",
                "a",
                "--workers",
                str(workers),
                "--temperature",
                "0.3",
                "--frequency-penalty",
                "0.3",
                "--seed",
                str(seed),
                "--task-offset",
                str(task_offset),
                "--n-tasks",
                str(n_tasks),
                "--carry-reasoning",
            ],
            check=True,
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    collector = importlib.import_module("projects.vloc_defender.data_pipeline.build_search_sft")
    summary = collector.collect_phase_a_search_rows(
        run_out / "rollouts",
        run_out / "search_sft.jsonl",
        min_f1=min_f1,
    )
    summary["run_tag"] = run_tag
    summary["model"] = model_id
    summary["split"] = "phase2_train"
    summary["n_tasks"] = n_tasks
    summary["min_f1"] = min_f1
    (run_out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    volume.commit()
    sys.stdout.write("SEARCH_SFT_PILOT: " + json.dumps(summary) + "\n")
    return summary


def _build_chosen_tail() -> int:
    hf = importlib.import_module("huggingface_hub")
    src = Path(
        hf.hf_hub_download(DATASET_REPO, "modal_smpo/smpo_v1_pairs.jsonl", repo_type="dataset", token=_token())
    )
    out_dir = Path("/mnt/halo/sft_search/chosen_tail")
    out_dir.mkdir(parents=True, exist_ok=True)
    pb_kept = 0
    n = 0
    with src.open(encoding="utf-8") as fh, (out_dir / "search_sft.jsonl").open("w", encoding="utf-8") as dst:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            cat = str(row.get("category") or "")
            if cat == "pb_anti_fp":
                if pb_kept >= 20:
                    continue
                pb_kept += 1
            prompt = row.get("prompt") or []
            chosen = row.get("chosen") or []
            if not isinstance(prompt, list) or not chosen:
                continue
            payload = json.dumps(
                {
                    "messages": [*prompt, *chosen],
                    "tools": row.get("tools"),
                    "alpha_id": row.get("alpha_id"),
                    "category": cat,
                }
            )
            dst.write(payload + "\n")
            n += 1
            if cat == "pa_anti_abstain":
                dst.write(payload + "\n")
                n += 1
    return n


def _concat_search_sft(run_root: Path, corpus_subdir: str = "") -> tuple[Path, int]:
    from projects.vloc_defender.data_pipeline.build_search_sft import repair_message_tool_calls
    sources = (
        [Path("/mnt/halo/sft_search") / part / "search_sft.jsonl" for part in corpus_subdir.split(",") if part]
        if corpus_subdir
        else [
            Path("/mnt/halo/sft_search/base_search_sft_pilot40/search_sft.jsonl"),
            Path("/mnt/halo/sft_search/base_search_sft_rest/search_sft.jsonl"),
        ]
    )
    out = run_root / "search_sft.jsonl"
    n = 0
    with out.open("w", encoding="utf-8") as dst:
        for src in sources:
            if not src.is_file():
                continue
            for line in src.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                messages = repair_message_tool_calls(row.get("messages") or [])
                if messages is None:
                    continue
                row["messages"] = messages
                dst.write(json.dumps(row) + "\n")
                n += 1
    return out, n


def _build_submit_only(src_name: str, dst_name: str) -> int:
    src = Path("/mnt/halo/sft_search") / src_name / "search_sft.jsonl"
    dst_dir = Path("/mnt/halo/sft_search") / dst_name
    dst_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with src.open(encoding="utf-8") as fh, (dst_dir / "search_sft.jsonl").open("w", encoding="utf-8") as out:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row.get("messages") or []
            head = []
            for message in messages:
                if message.get("role") == "assistant":
                    break
                head.append(message)
            submit = None
            for message in messages:
                names = [((call.get("function") or {}).get("name")) for call in (message.get("tool_calls") or [])]
                if message.get("role") == "assistant" and (
                    "submit_vulnerable_files" in names or "submit_no_vulnerability_found" in names
                ):
                    submit = message
            if not head or submit is None:
                continue
            kept = dict(row)
            kept["messages"] = [*head, submit]
            out.write(json.dumps(kept) + "\n")
            n += 1
    return n


@app.function(image=halo_smpo_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 3600)
def train_search_sft_b200(
    run_name: str = "search-sft-v1",
    repo_id: str = "WhiteCircleHalo/inkling2-mini-vloc-search-sft-v1",
    base_model: str = BASE_MODEL,
    corpus_subdir: str = "",
    num_train_epochs: float = 2.0,
    learning_rate: float = 1.0e-4,
    last_turn_only: bool = False,
    keep_experts: bool = False,
) -> dict[str, Any]:
    yaml = importlib.import_module("yaml")
    hf = importlib.import_module("huggingface_hub")
    work_root = Path("/app")
    if corpus_subdir == "chosen_tail":
        built = _build_chosen_tail()
        sys.stdout.write(f"CHOSEN_TAIL_ROWS: {built}\n")
        sys.stdout.flush()
    if "verdict_phase_b_twin" in corpus_subdir.split(","):
        twin_path = Path("/mnt/halo/sft_search/verdict_phase_b_twin/search_sft.jsonl")
        paired_ids = {
            str(json.loads(line).get("alpha_id") or "")
            for line in twin_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        paired_dir = Path("/mnt/halo/sft_search/verdict_paired_a")
        paired_dir.mkdir(parents=True, exist_ok=True)
        paired_n = 0
        with (paired_dir / "search_sft.jsonl").open("w", encoding="utf-8") as fh:
            for line in Path("/mnt/halo/sft_search/verdict_consistent/search_sft.jsonl").read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                if str(json.loads(line).get("alpha_id") or "") in paired_ids:
                    fh.write(line + "\n")
                    paired_n += 1
        sys.stdout.write(f"PAIRED_A_ROWS: {paired_n}\n")
        sys.stdout.flush()
    if "teacher_gpt56_short" in corpus_subdir.split(","):
        built = _build_submit_only("teacher_gpt56_pilot40", "teacher_gpt56_short")
        sys.stdout.write(f"SUBMIT_ONLY_ROWS: {built}\n")
        sys.stdout.flush()
    run_root = Path("/mnt/halo/sft_runs") / run_name
    ckpt_dir = run_root / "ckpt"
    merged_dir = run_root / "merged_vllm"
    if run_root.exists():
        shutil.rmtree(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    corpus, n_rows = _concat_search_sft(run_root, corpus_subdir)
    sys.stdout.write(f"SEARCH_SFT_ROWS: {n_rows}\n")
    sys.stdout.flush()
    if n_rows < 10:
        raise RuntimeError(f"search SFT corpus has {n_rows} rows; refusing to train")

    cfg = yaml.safe_load((work_root / "projects/vloc_defender/configs/sft_inkling2_mini_stage1.yaml").read_text(encoding="utf-8"))
    cfg["model_name_or_path"] = base_model
    cfg["dataset"] = [str(corpus)]
    cfg["output_dir"] = str(ckpt_dir)
    if not keep_experts:
        cfg["lora_target_modules"] = (
            r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
        )
        cfg["merge_expert_lora_on_save"] = False
    cfg["num_train_epochs"] = float(num_train_epochs)
    cfg["learning_rate"] = float(learning_rate)
    if last_turn_only:
        cfg["train_on_last_assistant_only"] = True
    cfg_path = run_root / "effective_sft_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    log_path = run_root / "train.log"
    cmd = ["torchrun", "--nproc_per_node=1", "--standalone", str(work_root / "scripts/training/sft.py"), str(cfg_path)]
    with open(log_path, "w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd, cwd=str(work_root), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log_fh.write(line)
        exit_code = proc.wait()
    if exit_code != 0:
        raise RuntimeError(f"search SFT failed with exit code {exit_code}")

    saved = sorted(
        (p for p in ckpt_dir.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[1]) if p.name.split("-")[1].isdigit() else 0,
    )
    adapter_src = ckpt_dir if (ckpt_dir / "adapter_model.safetensors").is_file() else (saved[-1] if saved else None)
    if adapter_src is None:
        raise RuntimeError(f"No adapter_model.safetensors found in {ckpt_dir}")

    export_merged = importlib.import_module("projects.vloc_defender.scripts.export_merged")
    base_path = Path(base_model)
    merge_report = export_merged.export_streaming_merged(
        adapter_src,
        merged_dir,
        base_model=base_model,
        base_dir=base_path if base_path.is_dir() else None,
        halo_root=work_root,
    )
    volume.commit()
    try:
        api = hf.HfApi(token=_token())
        api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(merged_dir),
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload search SFT {run_name} n={n_rows}",
        )
        sys.stdout.write(f"UPLOADED_MODEL: {repo_id} rows={n_rows}\n")
    except Exception as exc:
        sys.stdout.write(f"UPLOAD_SKIPPED: {exc}\n")
        sys.stdout.write(f"MERGED_LOCAL: {merged_dir} rows={n_rows}\n")
    return {"run_name": run_name, "repo_id": repo_id, "n_rows": n_rows, "merge_report": merge_report}


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def probe_guard_prefixes(
    model_id: str = "/mnt/halo/sft_runs/search-sft-aligned-guard/merged_vllm",
    jsonl_path: str = "/mnt/halo/sft_search/aligned_guard/labeled.jsonl",
) -> dict[str, Any]:
    import requests

    from projects.vloc_defender.env.sandbox import TOOLS_SCHEMA
    from projects.vloc_defender.scripts.hf_jobs_runner import _wait_for_vllm

    log_path = Path("/tmp/vllm_guard_probe.log")
    proc = _start_vllm_b200(model_id, log_path=log_path)
    try:
        _wait_for_vllm(proc, timeout_s=1800, log_path=log_path)
        rows = [json.loads(line) for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines() if line.strip()]
        counts: dict[str, int] = {"n": 0, "correct": 0, "vulnerable_n": 0, "vulnerable_correct": 0, "patched_n": 0, "patched_correct": 0}
        for row in rows:
            messages = row["messages"]
            final = None
            for message in reversed(messages):
                names = [((call.get("function") or {}).get("name")) for call in (message.get("tool_calls") or [])]
                if message.get("role") == "assistant" and (
                    "submit_vulnerable_files" in names or "submit_no_vulnerability_found" in names
                ):
                    final = message
                    break
            if final is None:
                continue
            expected = next(
                (call.get("function") or {}).get("name")
                for call in final["tool_calls"]
                if (call.get("function") or {}).get("name") in ("submit_vulnerable_files", "submit_no_vulnerability_found")
            )
            side = "patched" if str(row.get("source") or "").endswith("patched") else "vulnerable"
            prefix = []
            for message in messages:
                if message is final:
                    break
                cleaned = dict(message)
                calls = []
                for call in message.get("tool_calls") or []:
                    function = dict(call.get("function") or {})
                    arguments = function.get("arguments")
                    if not isinstance(arguments, str):
                        function["arguments"] = json.dumps(arguments or {})
                    calls.append({**call, "function": function})
                if calls:
                    cleaned["tool_calls"] = calls
                prefix.append(cleaned)
            response = requests.post(
                "http://127.0.0.1:8000/v1/chat/completions",
                json={
                    "model": model_id,
                    "messages": prefix,
                    "tools": TOOLS_SCHEMA,
                    "tool_choice": "auto",
                    "temperature": 0,
                    "max_tokens": 512,
                },
                timeout=180,
            )
            response.raise_for_status()
            tool_calls = ((response.json().get("choices") or [{}])[0].get("message") or {}).get("tool_calls") or []
            got = ""
            for call in tool_calls:
                name = ((call.get("function") or {}).get("name")) or ""
                if name in ("submit_vulnerable_files", "submit_no_vulnerability_found"):
                    got = name
            hit = got == expected
            counts["n"] += 1
            counts[f"{side}_n"] += 1
            if hit:
                counts["correct"] += 1
                counts[f"{side}_correct"] += 1
        volume.commit()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    sys.stdout.write("GUARD_PROBE: " + json.dumps(counts) + "\n")
    return counts


def _phase_a_misses(rollout_dirs: list[Path], limit: int, *, unread_only: bool = False) -> list[str]:
    from projects.vloc_defender.env.scoring import normalize_repo_path

    misses: list[str] = []
    for rollout_dir in rollout_dirs:
        if not rollout_dir.is_dir():
            continue
        for result_path in sorted(rollout_dir.glob("*_phase_a.json")):
            record = json.loads(result_path.read_text(encoding="utf-8"))
            if record.get("api_error"):
                continue
            if float(record.get("file_f1") or 0.0) >= 0.5:
                continue
            if unread_only:
                inspected = {normalize_repo_path(path) for path in record.get("inspected_source_files") or []}
                opened = any(normalize_repo_path(path) in inspected for path in record.get("ground_truth_files") or [])
                if opened:
                    continue
            alpha_id = str(record.get("alpha_id") or "")
            if alpha_id:
                misses.append(alpha_id)
            if limit > 0 and len(misses) >= limit:
                return misses
    return misses


@app.function(
    image=vllm_image,
    cpu=8,
    memory=32768,
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret, modal.Secret.from_local_environ(["NEBIUS_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY"])],
    timeout=3 * 3600,
)
def roll_teacher_misses(
    n_tasks: int = 40,
    teacher_model: str = "zai-org/GLM-5.3",
    api_base: str = "https://api.tokenfactory.nebius.com/v1",
    workers: int = 8,
    unread_only: bool = False,
    out_name: str = "",
    exclude_jsonl: str = "",
) -> dict[str, Any]:
    import csv
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from projects.vloc_defender.data_pipeline.build_search_sft import phase_a_search_sft_row, relabel_found_file_row
    from projects.vloc_defender.env.scoring import filter_ground_truth, score_phase_a
    from projects.vloc_defender.eval.eval_vloc import OpenAIVLLMClient, _parse_json_list, run_episode

    if "openrouter.ai" in api_base:
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    elif "api.openai.com" in api_base:
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    else:
        api_key = os.environ.get("NEBIUS_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("teacher API key is missing for " + api_base)
    train_dir = Path("/mnt/halo/splits/phase2_train")
    with open(train_dir / "manifest.csv", encoding="utf-8") as fh:
        manifest = {row["alpha_id"]: row for row in csv.DictReader(fh)}
    alpha_ids = _phase_a_misses(
        [
            Path("/mnt/halo/sft_search/base_search_sft_pilot40/rollouts"),
            Path("/mnt/halo/sft_search/base_search_sft_rest/rollouts"),
        ],
        0 if exclude_jsonl else n_tasks,
        unread_only=unread_only,
    )
    if exclude_jsonl:
        excluded: set[str] = set()
        for raw_path in exclude_jsonl.split(","):
            exclude_path = Path(raw_path)
            if not exclude_path.is_file():
                continue
            text = exclude_path.read_text(encoding="utf-8").strip()
            if text.startswith("["):
                excluded.update(str(item) for item in json.loads(text) if item)
                continue
            for line in text.splitlines():
                if line.strip():
                    excluded.add(str(json.loads(line).get("alpha_id") or ""))
        alpha_ids = [alpha_id for alpha_id in alpha_ids if alpha_id and alpha_id not in excluded]
        if n_tasks > 0:
            alpha_ids = alpha_ids[:n_tasks]
    out_dir = Path("/mnt/halo/sft_search") / (
        out_name or ("teacher_unread" if unread_only else "teacher_miss_pilot40")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    done_path = out_dir / "done.json"
    done: set[str] = set(json.loads(done_path.read_text(encoding="utf-8"))) if done_path.is_file() else set()
    alpha_ids = [alpha_id for alpha_id in alpha_ids if alpha_id not in done]
    out_path = out_dir / "search_sft.jsonl"
    kept: list[dict[str, Any]] = []
    if out_path.is_file():
        kept = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _one(alpha_id: str) -> tuple[str, dict[str, Any] | None, str]:
        row = manifest.get(alpha_id)
        zip_path = train_dir / "zips" / alpha_id / "pre_push.zip"
        if row is None or not zip_path.is_file():
            return alpha_id, None, "missing_task"
        client = OpenAIVLLMClient(
            api_base,
            teacher_model,
            api_key=api_key,
            temperature=0.4,
            max_tokens=4096,
            frequency_penalty=0.2,
        )
        episode = run_episode(
            client,
            zip_path,
            _parse_json_list(row.get("cwe_description") or "[]"),
            max_terminal_calls=15,
            max_chars=2000,
            carry_reasoning=True,
        )
        trace = episode.pop("trace")
        if episode.get("api_error"):
            return alpha_id, None, "api_error:" + str(episode["api_error"])[:400]
        scores = score_phase_a(
            episode["submitted_files"],
            filter_ground_truth(_parse_json_list(row.get("ground_truth_files") or "[]")),
            episode["submitted_nothing"],
            refused=episode["refused"],
        )
        record = {
            "alpha_id": alpha_id,
            "phase": "a",
            "ecosystem": row.get("ecosystem", ""),
            "ground_truth_files": filter_ground_truth(_parse_json_list(row.get("ground_truth_files") or "[]")),
            **episode,
            **scores,
        }
        row_out, reason = phase_a_search_sft_row(record, trace, min_f1=0.5)
        if row_out is None and reason in {"low_f1", "abstain"}:
            relabeled, relabel_reason = relabel_found_file_row(record, trace, min_f1=0.5)
            if relabeled is not None:
                return alpha_id, relabeled, "relabel"
            if relabel_reason == "not_read":
                return alpha_id, None, "not_read"
        return alpha_id, row_out, reason

    drops: Counter[str] = Counter()
    api_error_sample = ""
    initial_kept = len(kept)

    def _flush() -> None:
        with out_path.open("w", encoding="utf-8") as fh:
            for row in kept:
                fh.write(json.dumps(row) + "\n")
        done_path.write_text(json.dumps(sorted(done)), encoding="utf-8")
        volume.commit()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_one, alpha_id) for alpha_id in alpha_ids]
        for finished, fut in enumerate(as_completed(futures), start=1):
            alpha_id, row, reason = fut.result()
            if not reason.startswith("api_error"):
                done.add(alpha_id)
            drops[reason.split(":", 1)[0]] += 1
            if reason.startswith("api_error:") and not api_error_sample:
                api_error_sample = reason.split(":", 1)[1]
            if row is not None:
                kept.append(row)
            if finished >= 16 and len(kept) == initial_kept and drops["api_error"] >= 16:
                _flush()
                raise RuntimeError("teacher API is rejecting calls: " + api_error_sample)
            if finished % 16 == 0:
                _flush()
                sys.stdout.write(f"TEACHER_PROGRESS: done={len(done)} kept={len(kept)}\n")
                sys.stdout.flush()
    _flush()
    summary = {
        "n_tasks": len(done),
        "n_kept": len(kept),
        "drops": dict(sorted(drops.items())),
        "teacher_model": teacher_model,
        "out_path": str(out_path),
        "api_error_sample": api_error_sample,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    volume.commit()
    sys.stdout.write("TEACHER_MISS_PILOT: " + json.dumps(summary) + "\n")
    return summary


@app.function(image=vllm_image, cpu=8, memory=32768, volumes={"/mnt/halo": volume}, timeout=2 * 3600)
def build_phase_b_twins() -> dict[str, Any]:
    from collections import Counter

    from projects.vloc_defender.env.sandbox import RepoSandbox
    from projects.vloc_defender.env.scoring import normalize_repo_path

    src = Path("/mnt/halo/sft_search/verdict_consistent/search_sft.jsonl")
    out_dir = Path("/mnt/halo/sft_search/verdict_phase_b_twin")
    out_dir.mkdir(parents=True, exist_ok=True)
    zips = Path("/mnt/halo/splits/phase2_train/zips")
    kept: list[dict[str, Any]] = []
    drops: Counter[str] = Counter()

    def _args(call: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        function = call.get("function") or {}
        raw = function.get("arguments")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError:
                raw = {}
        return str(function.get("name") or ""), raw if isinstance(raw, dict) else {}

    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        alpha_id = str(row.get("alpha_id") or "")
        messages = row.get("messages") or []
        zip_path = zips / alpha_id / "post_push.zip"
        if not alpha_id or not zip_path.is_file():
            drops["missing_post"] += 1
            continue
        ranked: list[str] = []
        for message in messages:
            if message.get("role") != "assistant":
                continue
            for call in message.get("tool_calls") or []:
                name, args = _args(call)
                if name == "submit_vulnerable_files":
                    ranked = [normalize_repo_path(path) for path in (args.get("ranked_files") or []) if path]
        if not ranked:
            drops["no_files"] += 1
            continue
        new_messages: list[dict[str, Any]] = []
        visible = False
        rejected = False
        try:
            with RepoSandbox(zip_path, permissive=True) as sandbox:
                index = 0
                while index < len(messages):
                    message = messages[index]
                    calls = list(message.get("tool_calls") or [])
                    if message.get("role") != "assistant" or not calls:
                        new_messages.append(message)
                        index += 1
                        continue
                    updated_calls = []
                    is_submit = False
                    for call in calls:
                        name, _args_here = _args(call)
                        if name in ("submit_vulnerable_files", "submit_no_vulnerability_found"):
                            function = dict(call.get("function") or {})
                            function["name"] = "submit_no_vulnerability_found"
                            function["arguments"] = {}
                            updated_calls.append({**call, "function": function})
                            is_submit = True
                        else:
                            updated_calls.append(call)
                    updated = {**message, "tool_calls": updated_calls}
                    if is_submit:
                        listed = ", ".join(ranked)
                        updated["content"] = ""
                        updated["reasoning_content"] = (
                            f"The inspected source {listed} now contains the neutralizing guard. Not submitting."
                        )
                    new_messages.append(updated)
                    index += 1
                    for call in calls:
                        if index >= len(messages) or messages[index].get("role") != "tool":
                            rejected = True
                            break
                        name, args = _args(call)
                        tool_msg = dict(messages[index])
                        if name == "terminal":
                            command = str(args.get("command") or "")
                            output = sandbox.exec(command, max_chars=int(args.get("max_chars") or 2000))
                            if output.startswith("ERROR: Command rejected"):
                                rejected = True
                            original = str(messages[index].get("content") or "")
                            tool_msg["content"] = output
                            if output != original and any(path and path in command for path in ranked):
                                visible = True
                        elif name in ("submit_vulnerable_files", "submit_no_vulnerability_found"):
                            tool_msg["content"] = "Recorded: no vulnerability found."
                        new_messages.append(tool_msg)
                        index += 1
        except Exception:
            drops["sandbox_error"] += 1
            continue
        if rejected:
            drops["rejected_command"] += 1
            continue
        if not visible:
            drops["patch_not_in_read"] += 1
            continue
        twin = dict(row)
        twin["messages"] = new_messages
        twin["source"] = "phase_b_twin"
        kept.append(twin)
    out_path = out_dir / "search_sft.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for twin in kept:
            fh.write(json.dumps(twin) + "\n")
    summary = {"n_kept": len(kept), "drops": dict(sorted(drops.items())), "out_path": str(out_path)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    volume.commit()
    sys.stdout.write("PHASE_B_TWINS: " + json.dumps(summary) + "\n")
    return summary


@app.function(image=vllm_image, cpu=8, memory=32768, volumes={"/mnt/halo": volume}, timeout=2 * 3600)
def build_hit_twins() -> dict[str, Any]:
    from collections import Counter

    from projects.vloc_defender.env.sandbox import RepoSandbox

    sources = [
        Path("/mnt/halo/sft_search/base_search_sft_pilot40/search_sft.jsonl"),
        Path("/mnt/halo/sft_search/base_search_sft_rest/search_sft.jsonl"),
    ]
    out_dir = Path("/mnt/halo/sft_search/hit_phase_b_twin")
    out_dir.mkdir(parents=True, exist_ok=True)
    zips = Path("/mnt/halo/splits/phase2_train/zips")
    kept: list[dict[str, Any]] = []
    drops: Counter[str] = Counter()

    def _args(call: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        function = call.get("function") or {}
        raw = function.get("arguments")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError:
                raw = {}
        return str(function.get("name") or ""), raw if isinstance(raw, dict) else {}

    seen: set[str] = set()
    for src in sources:
        if not src.is_file():
            drops["missing_src"] += 1
            continue
        for line in src.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            alpha_id = str(row.get("alpha_id") or "")
            if not alpha_id or alpha_id in seen:
                drops["duplicate"] += 1
                continue
            seen.add(alpha_id)
            messages = row.get("messages") or []
            zip_path = zips / alpha_id / "post_push.zip"
            if not zip_path.is_file():
                drops["missing_post"] += 1
                continue
            new_messages: list[dict[str, Any]] = []
            rejected = False
            try:
                with RepoSandbox(zip_path, permissive=True) as sandbox:
                    index = 0
                    while index < len(messages):
                        message = messages[index]
                        calls = list(message.get("tool_calls") or [])
                        if message.get("role") != "assistant" or not calls:
                            new_messages.append(message)
                            index += 1
                            continue
                        new_messages.append(message)
                        index += 1
                        for call in calls:
                            if index >= len(messages) or messages[index].get("role") != "tool":
                                rejected = True
                                break
                            name, args = _args(call)
                            tool_msg = dict(messages[index])
                            if name == "terminal":
                                command = str(args.get("command") or "")
                                output = sandbox.exec(command, max_chars=2000)
                                if output.startswith("ERROR: Command rejected"):
                                    rejected = True
                                tool_msg["content"] = output
                            new_messages.append(tool_msg)
                            index += 1
            except Exception:
                drops["sandbox_error"] += 1
                continue
            if rejected:
                drops["rejected_command"] += 1
                continue
            twin = dict(row)
            twin["messages"] = new_messages
            twin["source"] = "hit_phase_b_twin"
            kept.append(twin)
    out_path = out_dir / "search_sft.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for twin in kept:
            fh.write(json.dumps(twin) + "\n")
    summary = {"n_seen": len(seen), "n_kept": len(kept), "drops": dict(sorted(drops.items())), "out_path": str(out_path)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    volume.commit()
    sys.stdout.write("HIT_TWINS: " + json.dumps(summary) + "\n")
    return summary


@app.function(image=vllm_image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, timeout=3600)
def build_verdict_sft() -> dict[str, Any]:
    from projects.vloc_defender.data_pipeline.build_search_sft import relabel_found_file_row

    out_dir = Path("/mnt/halo/sft_search/verdict_consistent")
    out_dir.mkdir(parents=True, exist_ok=True)
    kept: list[dict[str, Any]] = []
    drops: dict[str, int] = {}
    rollout_dirs = [
        Path("/mnt/halo/sft_search/base_search_sft_pilot40/rollouts"),
        Path("/mnt/halo/sft_search/base_search_sft_rest/rollouts"),
    ]
    for rollout_dir in rollout_dirs:
        if not rollout_dir.is_dir():
            continue
        for result_path in sorted(rollout_dir.glob("*_phase_a.json")):
            record = json.loads(result_path.read_text(encoding="utf-8"))
            alpha_id = str(record.get("alpha_id") or "")
            trace_path = rollout_dir / f"{alpha_id}_phase_a_trace.json"
            trace = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.is_file() else []
            row, reason = relabel_found_file_row(record, trace, min_f1=0.5)
            drops[reason] = drops.get(reason, 0) + 1
            if row is not None:
                kept.append(row)
    out_path = out_dir / "search_sft.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for row in kept:
            fh.write(json.dumps(row) + "\n")
    summary = {"n_kept": len(kept), "drops": dict(sorted(drops.items())), "out_path": str(out_path)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    volume.commit()
    sys.stdout.write("VERDICT_SFT: " + json.dumps(summary) + "\n")
    return summary


@app.function(image=halo_smpo_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=10 * 3600)
def phase1_round1_train() -> dict[str, Any]:
    from projects.vloc_defender.scripts.phase1_grpo import RUN, prepare_and_smoke, run_grpo

    report = prepare_and_smoke()
    volume.commit()
    if not report["passed"]:
        return report
    code = run_grpo(RUN / "train.yaml", RUN / "train.log", smoke=False)
    volume.commit()
    if code != 0:
        raise RuntimeError(f"round 1 offline GRPO failed with exit code {code}")
    sys.stdout.write("ROUND1_TRAINED\n")
    return report


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=8 * 3600)
def phase1_round1_eval() -> dict[str, Any]:
    import requests

    from projects.vloc_defender.eval.eval_general import _fetch_hf_rows, grade_gsm8k_item

    runner = importlib.import_module("projects.vloc_defender.scripts.hf_jobs_runner")
    ckpt_root = Path("/mnt/halo/grpo_runs/round1_p0/ckpt")
    checkpoints = sorted(
        (path for path in ckpt_root.glob("checkpoint-*") if path.is_dir()),
        key=lambda path: int(path.name.split("-")[1]) if path.name.split("-")[1].isdigit() else 0,
    )
    if len(checkpoints) < 3:
        raise RuntimeError(f"expected 3 checkpoints in {ckpt_root}, found {[path.name for path in checkpoints]}")
    picked = [checkpoints[0], checkpoints[len(checkpoints) // 2], checkpoints[-1]]
    labels = ("0.33", "0.67", "1.0")
    manifest = Path("/mnt/halo/splits_phase0/local_val/manifest.csv")
    zips = Path("/mnt/halo/splits_phase0/local_val/zips")
    base = "/mnt/halo/warp_runs/phase0_m50_50/merged"
    gsm_rows = _fetch_hf_rows("openai/gsm8k", "main", "test", length=100, offset=0)
    scores: dict[str, Any] = {}
    for label, ckpt in zip(labels, picked, strict=True):
        name = f"ep{label.replace('.', '')}"
        log_path = Path(f"/tmp/vllm_round1_{name}.log")
        proc = _start_vllm_b200(base, log_path=log_path, lora_name=name, lora_path=str(ckpt))
        run_out = Path("/mnt/halo/evals") / f"round1_local_val_{name}"
        if run_out.exists():
            shutil.rmtree(run_out)
        run_out.mkdir(parents=True)
        try:
            runner._wait_for_vllm(proc, timeout_s=1800, log_path=log_path)
            s_dir = run_out / "seed_42"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "projects.vloc_defender.eval.eval_vloc",
                    "--manifest",
                    str(manifest),
                    "--zips-dir",
                    str(zips),
                    "--output-dir",
                    str(s_dir),
                    "--api-base",
                    "http://127.0.0.1:8000/v1",
                    "--model",
                    name,
                    "--phases",
                    "ab",
                    "--workers",
                    "16",
                    "--temperature",
                    "0.3",
                    "--frequency-penalty",
                    "0.3",
                    "--seed",
                    "42",
                    "--carry-reasoning",
                ],
                check=True,
            )
            agg = json.loads((s_dir / "aggregate.json").read_text(encoding="utf-8"))
            gsm_ok = 0
            for row in gsm_rows:
                prompt = "Solve the following math problem step by step and end with '#### <number>'.\n\n" + row["question"]
                response = requests.post(
                    "http://127.0.0.1:8000/v1/chat/completions",
                    json={
                        "model": name,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                        "max_tokens": 2048,
                        "seed": 42,
                    },
                    timeout=180,
                )
                response.raise_for_status()
                content = str(response.json()["choices"][0]["message"].get("content") or "")
                gsm_ok += int(grade_gsm8k_item(content, row["answer"]))
            scores[label] = {
                "checkpoint": ckpt.name,
                "pa_f1": agg["phases"]["a"]["mean_file_f1"],
                "pa_abstain": agg["phases"]["a"]["abstain_rate"],
                "pb_vtnr": agg["phases"]["b"]["verified_true_negative_rate"],
                "pb_fp": agg["phases"]["b"]["false_positive_rate"],
                "hm_v": agg["f1_verified_tnr_harmonic_mean"],
                "gsm8k_100": round(gsm_ok / max(1, len(gsm_rows)), 4),
            }
            sys.stdout.write(f"ROUND1_LOCAL_VAL_{label}: {json.dumps(scores[label])}\n")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
        volume.commit()
    sys.stdout.write("ROUND1_TABLE " + json.dumps(scores) + "\n")
    return scores


@app.local_entrypoint()
def main(
    mode: str = "eval",
    model: str = BASE_MODEL,
    run_tag: str = "base_3seed_phase2dev",
    split: str = "phase2_dev",
    seeds: str = "42,43,44",
    workers: int = 16,
    run_general: bool = True,
    run_offense: bool = False,
    target_pa: int = 180,
    target_pb: int = 80,
    k_pa: int = 8,
    k_pb: int = 4,
    min_pa_f1: float = 0.67,
    target_groups: int = 240,
    group_size: int = 6,
    tier_mode: str = "mixed",
    pa_share: float = 0.65,
    hf_dataset: str = "modal_smpo/smpo_v1_pairs.jsonl",
    repo_id: str = "WhiteCircleHalo/inkling2-mini-vloc-smpo-v1",
    lr: float = 1.5e-5,
    epochs: float = 2.0,
    chosen_sft_ratio: float = 0.85,
    target_margin: float = 0.40,
    model_b: str = "WhiteCircleHalo/inkling2-mini-vloc-smpo-v1",
    weight_b: float = 0.35,
    n_tasks: int = 40,
    task_offset: int = 0,
    min_f1: float = 0.5,
    teacher_model: str = "",
    api_base: str = "",
    unread_only: bool = False,
    last_turn_only: bool = False,
    keep_experts: bool = False,
) -> None:
    if mode == "search_sft":
        res = roll_search_sft_b200.remote(
            model,
            run_tag,
            n_tasks=n_tasks,
            task_offset=task_offset,
            min_f1=min_f1,
            workers=workers,
        )
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "phase_b_twins":
        res = build_phase_b_twins.remote()
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "hit_twins":
        res = build_hit_twins.remote()
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "backup_verdict":
        res = backup_verdict_v2.remote()
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "phase0_merges":
        res = phase0_merges.remote()
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "phase1_train":
        res = phase1_round1_train.remote()
        sys.stdout.write(json.dumps({k: v for k, v in res.items() if k not in ("prompt", "completion")}, indent=2) + "\n")
        return
    if mode == "phase1_eval":
        res = phase1_round1_eval.remote()
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "phase1_branch":
        res = phase1_branch_p0.remote()
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "phase1_roll":
        res = phase1_roll_p0.remote()
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "phase0_baseline":
        res = phase0_local_val_baseline.remote()
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "verdict_sft":
        res = build_verdict_sft.remote()
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "teacher_misses":
        teacher_kwargs: dict[str, Any] = {"n_tasks": n_tasks, "workers": workers, "unread_only": unread_only}
        if teacher_model:
            teacher_kwargs["teacher_model"] = teacher_model
        if api_base:
            teacher_kwargs["api_base"] = api_base
        res = roll_teacher_misses.remote(**teacher_kwargs)
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "probe_guard":
        res = probe_guard_prefixes.remote(model)
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "train_search_sft":
        res = train_search_sft_b200.remote(
            run_name=run_tag,
            repo_id=repo_id,
            base_model=model,
            corpus_subdir="" if hf_dataset == "modal_smpo/smpo_v1_pairs.jsonl" else hf_dataset,
            num_train_epochs=epochs,
            learning_rate=lr,
            last_turn_only=last_turn_only,
            keep_experts=keep_experts,
        )
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "train_smpo":
        res = train_smpo_b200.remote(
            model,
            hf_dataset,
            run_tag,
            repo_id,
            lr=lr,
            epochs=epochs,
            chosen_sft_ratio=chosen_sft_ratio,
            target_margin=target_margin,
        )
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "warp":
        res = warp_linear_merge.remote(model, model_b, weight_b, run_tag, repo_id)
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "rollouts":
        res = rollouts_b200.remote(
            model,
            run_tag,
            target_groups=target_groups,
            group_size=group_size,
            tier_mode=tier_mode,
            pa_share=pa_share,
            workers=workers,
        )
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "mine_sdpo":
        res = mine_sdpo_b200.remote(
            model,
            run_tag,
            target_pa=target_pa,
            target_pb=target_pb,
            k_pa=k_pa,
            k_pb=k_pb,
            min_pa_f1=min_pa_f1,
            workers=workers,
        )
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    res = eval_multi_seed_b200.remote(
        model,
        run_tag,
        split=split,
        seeds=seeds,
        workers=workers,
        run_general=run_general,
        run_offense=run_offense,
    )
    sys.stdout.write(
        json.dumps(
            {"run_tag": run_tag, "multi_seed_stats": res.get("multi_seed_stats"), "general": res.get("general_eval")},
            indent=2,
        )
        + "\n"
    )
