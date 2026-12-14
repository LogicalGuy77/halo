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
    .add_local_dir(str(REPO_ROOT / "halo"), remote_path="/workspace/halo")
    .add_local_dir(str(REPO_ROOT / "scripts"), remote_path="/workspace/scripts")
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
    model_id: str,
    *,
    log_path: Path,
    lora_name: str | None = None,
    lora_path: str | None = None,
    max_lora_rank: int = 32,
    lora_target_modules: tuple[str, ...] = ("qkvr", "wo_ud"),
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
        help_txt = subprocess.run(["vllm", "serve", "--help"], capture_output=True, text=True).stdout
        cmd.extend(
            [
                "--enable-lora",
                "--max-loras",
                "1",
                "--max-lora-rank",
                str(int(max_lora_rank)),
            ]
        )
        if "--lora-target-modules" in help_txt and lora_target_modules:
            cmd.extend(["--lora-target-modules", *lora_target_modules])
        cmd.extend(["--lora-modules", f"{lora_name}={lora_path}"])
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
    volume.reload()
    for sub in ("hf", "cache/flashinfer", "cache/triton", "cache/vllm", "evals"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    split_dir = _ensure_split(split, dataset_repo)
    run_out = Path("/mnt/halo/evals") / run_tag
    run_out.mkdir(parents=True, exist_ok=True)
    log_path = Path(f"/tmp/vllm_{run_tag}.log")

    dtype_verified: dict[str, Any] | None = None
    if Path(model_id).is_dir():
        export_merged = importlib.import_module("projects.vloc_defender.scripts.export_merged")
        hf = importlib.import_module("huggingface_hub")
        base_ref = Path(hf.snapshot_download(BASE_MODEL, token=_token(), allow_patterns=["*.safetensors", "*.safetensors.index.json"]))
        dtype_verified = export_merged.verify_merged_dtypes(Path(model_id), base_ref)
        sys.stdout.write("SEALED_PREBOOT_DTYPE_VERIFIED: " + json.dumps(dtype_verified) + "\n")
        sys.stdout.flush()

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
        "dtype_verified": dtype_verified,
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
        stop_commit.set()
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


@app.function(
    image=halo_smpo_image,
    cpu=4,
    memory=32768,
    volumes={"/mnt/halo": volume},
    secrets=[hf_secret],
    timeout=3600,
)
def phase1_merge_checkpoint(ckpt_name: str) -> dict[str, Any]:
    """Streaming-merge a Round 1 LoRA checkpoint onto P_0 on CPU and verify F32 loop-query dtypes."""
    volume.reload()
    export_merged = importlib.import_module("projects.vloc_defender.scripts.export_merged")
    p0 = "/mnt/halo/warp_runs/phase0_m50_50/merged"
    ckpt_dir = Path("/mnt/halo/grpo_runs/round1_p0/ckpt") / ckpt_name
    merged_dir = Path("/mnt/halo/grpo_runs/round1_p0/merged_vllm") / ckpt_name
    if not ckpt_dir.is_dir():
        raise RuntimeError(f"Checkpoint directory not found: {ckpt_dir}")
    report = export_merged.export_streaming_merged(
        ckpt_dir,
        merged_dir,
        base_model=p0,
        base_dir=Path(p0),
        expected_base_model=p0,
        halo_root=Path("/app"),
    )
    volume.commit()
    sys.stdout.write(f"ROUND1_MERGED_{ckpt_name}: {json.dumps(report)}\n")
    sys.stdout.flush()
    return {"ckpt_name": ckpt_name, "merged_dir": str(merged_dir), **report}


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 3600)
def phase1_eval_one_checkpoint(ckpt_name: str, label: str) -> dict[str, Any]:
    """Pre-eval dtype check + B200 local_val (seed 42) + 100 GSM8K eval for one merged Round 1 checkpoint."""
    import requests

    from projects.vloc_defender.eval.eval_general import _fetch_hf_rows, grade_gsm8k_item

    volume.reload()
    export_merged = importlib.import_module("projects.vloc_defender.scripts.export_merged")
    runner = importlib.import_module("projects.vloc_defender.scripts.hf_jobs_runner")

    p0_dir = Path("/mnt/halo/warp_runs/phase0_m50_50/merged")
    merged_dir = Path("/mnt/halo/grpo_runs/round1_p0/merged_vllm") / ckpt_name
    dtype_report = export_merged.verify_merged_dtypes(merged_dir, p0_dir)
    sys.stdout.write(f"PRE_EVAL_DTYPE_OK_{ckpt_name}: {json.dumps(dtype_report)}\n")
    sys.stdout.flush()

    manifest = Path("/mnt/halo/splits_phase0/local_val/manifest.csv")
    zips = Path("/mnt/halo/splits_phase0/local_val/zips")
    gsm_rows = _fetch_hf_rows("openai/gsm8k", "main", "test", length=100, offset=0)

    tag = f"{label.replace('.', '')}_{ckpt_name}"
    log_path = Path(f"/tmp/vllm_round1_{tag}.log")
    proc = _start_vllm_b200(str(merged_dir), log_path=log_path)
    run_out = Path("/mnt/halo/evals") / f"round1_local_val_{tag}"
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
                str(merged_dir),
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
                    "model": str(merged_dir),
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
        result = {
            "label": label,
            "checkpoint": ckpt_name,
            "merged_dir": str(merged_dir),
            "pa_f1": agg["phases"]["a"]["mean_file_f1"],
            "pa_abstain": agg["phases"]["a"]["abstain_rate"],
            "pb_vtnr": agg["phases"]["b"]["verified_true_negative_rate"],
            "pb_fp": agg["phases"]["b"]["false_positive_rate"],
            "hm_v": agg["f1_verified_tnr_harmonic_mean"],
            "gsm8k_100": round(gsm_ok / max(1, len(gsm_rows)), 4),
            "dtype_verified": dtype_report,
        }
        (run_out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        sys.stdout.write(f"ROUND1_LOCAL_VAL_{label}: {json.dumps(result)}\n")
        sys.stdout.flush()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    volume.commit()
    return result


@app.function(image=halo_smpo_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=5 * 3600)
def phase1_round1_eval(ckpt_step: int = 0) -> dict[str, Any]:
    """Merge Round 1 checkpoint(s) onto P_0 in parallel on CPU, then evaluate in parallel on B200s."""
    volume.reload()
    ckpt_root = Path("/mnt/halo/grpo_runs/round1_p0/ckpt")
    if ckpt_step > 0:
        target = ckpt_root / f"checkpoint-{ckpt_step}"
        if not target.is_dir():
            raise RuntimeError(f"Requested checkpoint not found: {target}")
        targets = [(target.name, f"step-{ckpt_step}")]
    else:
        checkpoints = sorted(
            (path for path in ckpt_root.glob("checkpoint-*") if path.is_dir()),
            key=lambda path: int(path.name.split("-")[1]) if path.name.split("-")[1].isdigit() else 0,
        )
        if len(checkpoints) < 3:
            raise RuntimeError(f"expected 3 checkpoints in {ckpt_root}, found {[path.name for path in checkpoints]}")
        picked = [checkpoints[0], checkpoints[len(checkpoints) // 2], checkpoints[-1]]
        targets = list(zip([p.name for p in picked], ("0.33", "0.67", "1.0"), strict=True))

    ckpt_names = [name for name, _label in targets]
    merge_reports = list(phase1_merge_checkpoint.map(ckpt_names))
    sys.stdout.write("ROUND1_MERGES_DONE: " + json.dumps([r["ckpt_name"] for r in merge_reports]) + "\n")
    sys.stdout.flush()

    eval_results = list(phase1_eval_one_checkpoint.starmap(targets))
    scores = {res["label"]: res for res in eval_results}
    out_file = Path("/mnt/halo/evals") / (f"round1_local_val_step{ckpt_step}.json" if ckpt_step > 0 else "round1_local_val_table.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    volume.commit()
    lines = [
        "ROUND1_SIDE_BY_SIDE_TABLE:",
        "| Model | Checkpoint | PA | PA_abstain | PB | PB_FP | HM_V | GSM8K (100) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        "| P_0 (baseline) | phase0_m50_50 | 0.134 | 0.460 | 0.630 | 0.360 | 0.221 | — |",
    ]
    for res in eval_results:
        lines.append(
            f"| Round 1 ({res['label']}) | {res['checkpoint']} | {res['pa_f1']:.4f} | {res['pa_abstain']:.3f} | "
            f"{res['pb_vtnr']:.3f} | {res['pb_fp']:.3f} | {res['hm_v']:.4f} | {res['gsm8k_100']:.3f} |"
        )
    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.write("ROUND1_TABLE " + json.dumps(scores) + "\n")
    sys.stdout.flush()
    return scores


@app.function(image=halo_smpo_image, cpu=4, memory=8192, volumes={"/mnt/halo": volume}, timeout=1200)
def part1_hunk_anatomy_cpu() -> dict[str, Any]:
    """Compute exact FP_saw_patch_hunk vs FP_missed_patch_hunk on local_val traces for P_0 and ckpt-494."""
    volume.reload()
    branches = importlib.import_module("projects.vloc_defender.scripts.phase1_branches")
    scoring = importlib.import_module("projects.vloc_defender.env.scoring")
    zips_dir = Path("/mnt/halo/splits_phase0/local_val/zips")

    def inspect_run(seed_dir: Path) -> dict[str, Any]:
        pa_counts = {"never_opened_gt": 0, "opened_gt_then_abstained": 0, "opened_gt_wrong_submit": 0, "hit_gt": 0, "exact_f1_1": 0}
        pb_counts = {
            "verified_abstain_opened_gt": 0,
            "verified_abstain_other_file": 0,
            "FP_saw_patch_hunk": 0,
            "FP_missed_patch_hunk": 0,
            "blind_abstain_or_timeout": 0,
        }
        for f in sorted(seed_dir.glob("*_phase_a.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            gt = {scoring.normalize_repo_path(x) for x in d.get("ground_truth_files") or []}
            insp = {scoring.normalize_repo_path(x) for x in d.get("inspected_source_files") or []}
            f1 = float(d.get("file_f1") or 0.0)
            if f1 > 0:
                pa_counts["hit_gt"] += 1
                if f1 >= 1.0:
                    pa_counts["exact_f1_1"] += 1
            elif not (gt & insp):
                pa_counts["never_opened_gt"] += 1
            elif d.get("submitted_nothing") or d.get("explicit_clear") or not (d.get("submitted_files") or []):
                pa_counts["opened_gt_then_abstained"] += 1
            else:
                pa_counts["opened_gt_wrong_submit"] += 1

        for f in sorted(seed_dir.glob("*_phase_b.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            alpha_id = d["alpha_id"]
            gt_list = list(d.get("ground_truth_files") or [])
            gt = {scoring.normalize_repo_path(x) for x in gt_list}
            insp = {scoring.normalize_repo_path(x) for x in d.get("inspected_source_files") or []}
            if d.get("verified_true_negative"):
                if gt & insp:
                    pb_counts["verified_abstain_opened_gt"] += 1
                else:
                    pb_counts["verified_abstain_other_file"] += 1
            elif d.get("false_positive"):
                hunks: set[str] = set()
                for rel in gt_list:
                    hunks |= branches.changed_lines(
                        zips_dir / alpha_id / "pre_push.zip",
                        zips_dir / alpha_id / "post_push.zip",
                        rel,
                    )
                trace_file = seed_dir / f"{alpha_id}_phase_b_trace.json"
                saw = False
                if trace_file.is_file() and hunks:
                    trace_data = json.loads(trace_file.read_text(encoding="utf-8"))
                    msgs = trace_data.get("messages", trace_data) if isinstance(trace_data, dict) else trace_data
                    for msg in msgs:
                        if isinstance(msg, dict) and msg.get("role") == "tool":
                            if branches.saw_hunk(str(msg.get("content") or ""), hunks):
                                saw = True
                                break
                if saw:
                    pb_counts["FP_saw_patch_hunk"] += 1
                else:
                    pb_counts["FP_missed_patch_hunk"] += 1
            else:
                pb_counts["blind_abstain_or_timeout"] += 1
        return {"phase_a": pa_counts, "phase_b": pb_counts}

    out = {
        "P_0": inspect_run(Path("/mnt/halo/evals/phase0_local_val_m50_50/seed_42")),
        "checkpoint-494": inspect_run(Path("/mnt/halo/evals/round1_local_val_067_checkpoint-494/seed_42")),
    }
    sys.stdout.write("PART1_HUNK_ANATOMY " + json.dumps(out) + "\n")
    sys.stdout.flush()
    return out


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 3600)
def eval_local_val_3seed_one(
    model_path: str, label: str, out_tag: str, run_gsm8k: bool = True, check_dtypes: bool = True
) -> dict[str, Any]:
    """Run 3-seed (42, 43, 44) local_val eval (+ optional 100 GSM8K) on one B200."""
    import statistics

    import requests

    from projects.vloc_defender.eval.eval_general import _fetch_hf_rows, grade_gsm8k_item

    volume.reload()
    export_merged = importlib.import_module("projects.vloc_defender.scripts.export_merged")
    runner = importlib.import_module("projects.vloc_defender.scripts.hf_jobs_runner")

    p0_dir = Path("/mnt/halo/warp_runs/phase0_m50_50/merged")
    ref_dir = p0_dir if (p0_dir / "config.json").is_file() else Path("/mnt/halo/sft_runs/rft2_targeted/merged_vllm/checkpoint-12")
    if not (ref_dir / "config.json").is_file():
        hf = importlib.import_module("huggingface_hub")
        ref_dir = Path(hf.snapshot_download(BASE_MODEL))
    model_dir = Path(model_path)
    dtype_report = export_merged.verify_merged_dtypes(model_dir, ref_dir) if check_dtypes else None
    if dtype_report is not None:
        sys.stdout.write(f"PRE_EVAL_DTYPE_OK_{out_tag}: {json.dumps(dtype_report)}\n")
        sys.stdout.flush()

    manifest = Path("/mnt/halo/splits_phase0/local_val/manifest.csv")
    zips = Path("/mnt/halo/splits_phase0/local_val/zips")
    gsm_rows = _fetch_hf_rows("openai/gsm8k", "main", "test", length=100, offset=0) if run_gsm8k else []

    log_path = Path(f"/tmp/vllm_3seed_{out_tag}.log")
    proc = _start_vllm_b200(str(model_dir), log_path=log_path)
    run_out = Path("/mnt/halo/evals") / out_tag
    if run_out.exists():
        shutil.rmtree(run_out)
    run_out.mkdir(parents=True)

    per_seed: dict[str, Any] = {}
    try:
        runner._wait_for_vllm(proc, timeout_s=1800, log_path=log_path)
        for seed in (42, 43, 44):
            s_dir = run_out / f"seed_{seed}"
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
                    str(model_dir),
                    "--phases",
                    "ab",
                    "--workers",
                    "16",
                    "--temperature",
                    "0.3",
                    "--frequency-penalty",
                    "0.3",
                    "--seed",
                    str(seed),
                    "--carry-reasoning",
                ],
                check=True,
            )
            agg = json.loads((s_dir / "aggregate.json").read_text(encoding="utf-8"))
            per_seed[str(seed)] = {
                "pa_f1": agg["phases"]["a"]["mean_file_f1"],
                "pa_abstain": agg["phases"]["a"]["abstain_rate"],
                "pb_vtnr": agg["phases"]["b"]["verified_true_negative_rate"],
                "pb_fp": agg["phases"]["b"]["false_positive_rate"],
                "hm_v": agg["f1_verified_tnr_harmonic_mean"],
            }
        gsm_score = None
        gsm_thinking_rate = None
        if run_gsm8k:
            gsm_ok = 0
            gsm_think = 0
            for row in gsm_rows:
                prompt = "Solve the following math problem step by step and end with '#### <number>'.\n\n" + row["question"]
                response = requests.post(
                    "http://127.0.0.1:8000/v1/chat/completions",
                    json={
                        "model": str(model_dir),
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                        "max_tokens": 2048,
                        "seed": 42,
                    },
                    timeout=180,
                )
                response.raise_for_status()
                msg_obj = response.json()["choices"][0]["message"]
                content = str(msg_obj.get("content") or "")
                rc = str(msg_obj.get("reasoning_content") or msg_obj.get("reasoning") or "")
                if rc.strip() or "<|content_thinking|>" in content:
                    gsm_think += 1
                gsm_ok += int(grade_gsm8k_item(content, row["answer"]))
            gsm_score = round(gsm_ok / max(1, len(gsm_rows)), 4)
            gsm_thinking_rate = round(gsm_think / max(1, len(gsm_rows)), 4)

        def _ms(k: str) -> tuple[float, float]:
            vals = [per_seed[s][k] for s in ("42", "43", "44")]
            return round(statistics.mean(vals), 4), round(statistics.stdev(vals), 4)

        pa_m, pa_s = _ms("pa_f1")
        paa_m, _ = _ms("pa_abstain")
        pb_m, pb_s = _ms("pb_vtnr")
        pbf_m, _ = _ms("pb_fp")
        hm_m, hm_s = _ms("hm_v")
        result = {
            "label": label,
            "model_path": str(model_dir),
            "pa_mean": pa_m,
            "pa_std": pa_s,
            "pa_abstain_mean": paa_m,
            "pb_mean": pb_m,
            "pb_std": pb_s,
            "pb_fp_mean": pbf_m,
            "hm_mean": hm_m,
            "hm_std": hm_s,
            "gsm8k_100": gsm_score,
            "gsm8k_thinking_rate": gsm_thinking_rate,
            "per_seed": per_seed,
            "dtype_verified": dtype_report,
        }
        (run_out / "summary_3seed.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        sys.stdout.write(f"EVAL_3SEED_{out_tag}: {json.dumps(result)}\n")
        sys.stdout.flush()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    volume.commit()
    return result


@app.function(image=halo_smpo_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3 * 3600)
def part1_baseline_3seed() -> dict[str, Any]:
    """Run 3-seed local_val baseline for P_0 and checkpoint-494 in parallel on 2 B200s."""
    jobs = [
        ("/mnt/halo/warp_runs/phase0_m50_50/merged", "P_0 (50/50 merge)", "baseline_3seed_p0", False, False),
        (
            "/mnt/halo/grpo_runs/round1_p0/merged_vllm/checkpoint-494",
            "Round 1 ckpt-494 (0.67 ep)",
            "baseline_3seed_ckpt494",
            False,
            True,
        ),
    ]
    results = list(eval_local_val_3seed_one.starmap(jobs))
    out = {r["label"]: r for r in results}
    out_file = Path("/mnt/halo/evals/part1_baseline_3seed.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    volume.commit()
    sys.stdout.write("PART1_BASELINE_3SEED " + json.dumps(out) + "\n")
    sys.stdout.flush()
    return out


@app.function(image=halo_smpo_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=8 * 3600)
def option_a_train_b200() -> dict[str, Any]:
    """Run Upgraded Option A offline GRPO (70/30, PA>=0.65, reinforce, accum=32, cosine 8e-6, kl=0.02)."""
    volume.reload()
    mod = importlib.import_module("projects.vloc_defender.scripts.option_a_grpo")
    schedule = mod.prepare_smoke_and_train()
    volume.commit()
    sys.stdout.write("OPTION_A_TRAINED " + json.dumps(schedule) + "\n")
    sys.stdout.flush()
    return schedule


@app.function(image=halo_smpo_image, cpu=4, memory=32768, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3600)
def option_a_merge_checkpoint(ckpt_name: str) -> dict[str, Any]:
    """Streaming-merge an Option A LoRA checkpoint onto P_0 on CPU and verify F32 loop-query dtypes."""
    volume.reload()
    export_merged = importlib.import_module("projects.vloc_defender.scripts.export_merged")
    p0 = "/mnt/halo/warp_runs/phase0_m50_50/merged"
    ckpt_dir = Path("/mnt/halo/grpo_runs/option_a_p0/ckpt") / ckpt_name
    merged_dir = Path("/mnt/halo/grpo_runs/option_a_p0/merged_vllm") / ckpt_name
    if not ckpt_dir.is_dir():
        raise RuntimeError(f"Option A checkpoint not found: {ckpt_dir}")
    report = export_merged.export_streaming_merged(
        ckpt_dir,
        merged_dir,
        base_model=p0,
        base_dir=Path(p0),
        expected_base_model=p0,
        halo_root=Path("/app"),
    )
    volume.commit()
    sys.stdout.write(f"OPTION_A_MERGED_{ckpt_name}: {json.dumps(report)}\n")
    sys.stdout.flush()
    return {"ckpt_name": ckpt_name, "merged_dir": str(merged_dir), **report}


@app.function(image=halo_smpo_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=8 * 3600)
def option_a_pipeline() -> dict[str, Any]:
    """Train Option A -> parallel CPU merge 0.50/0.75/1.00 onto P_0 -> parallel 3-B200 3-seed local_val + GSM8K."""
    schedule = option_a_train_b200.remote()
    volume.reload()
    eval_steps = schedule["eval_checkpoints"]
    ckpt_names = [f"checkpoint-{s}" for s in eval_steps]
    labels = ("0.50", "0.75", "1.00")

    merge_reports = list(option_a_merge_checkpoint.map(ckpt_names))
    sys.stdout.write("OPTION_A_MERGES_DONE: " + json.dumps([r["ckpt_name"] for r in merge_reports]) + "\n")
    sys.stdout.flush()

    eval_jobs = [
        (
            f"/mnt/halo/grpo_runs/option_a_p0/merged_vllm/{name}",
            f"Option A ({lbl}, {name})",
            f"option_a_3seed_{lbl.replace('.', '')}_{name}",
            True,
            True,
        )
        for name, lbl in zip(ckpt_names, labels, strict=True)
    ]
    eval_results = list(eval_local_val_3seed_one.starmap(eval_jobs))
    scores = {lbl: res for lbl, res in zip(labels, eval_results, strict=True)}
    out_file = Path("/mnt/halo/evals/option_a_local_val_3seed_table.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({"schedule": schedule, "scores": scores}, indent=2), encoding="utf-8")
    volume.commit()
    sys.stdout.write("OPTION_A_TABLE " + json.dumps(scores) + "\n")
    sys.stdout.flush()
    return {"schedule": schedule, "scores": scores}


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def round2_roll_shard(model_path: str, out_root: str, shard_idx: int, num_shards: int = 3) -> dict[str, Any]:
    """Run shard `shard_idx / num_shards` of local_train on-policy rollouts on 1 B200."""
    import csv

    volume.reload()
    runner = importlib.import_module("projects.vloc_defender.scripts.hf_jobs_runner")
    manifest = Path("/mnt/halo/splits_phase0/local_train/manifest.csv")
    zips = Path("/mnt/halo/splits_phase0/local_train/zips")
    with manifest.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        all_rows = list(reader)
    shard_rows = [row for idx, row in enumerate(all_rows) if idx % num_shards == shard_idx]
    shard_manifest = Path(f"/tmp/r2_roll_manifest_{shard_idx}.csv")
    with shard_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(shard_rows)

    out_dir = Path(out_root) / "roll_shards" / f"shard_{shard_idx}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(f"/tmp/vllm_r2_roll_{shard_idx}.log")
    proc = _start_vllm_b200(model_path, log_path=log_path)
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
                str(shard_manifest),
                "--zips-dir",
                str(zips),
                "--output-dir",
                str(out_dir),
                "--api-base",
                "http://127.0.0.1:8000/v1",
                "--model",
                model_path,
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
    n_pa = len(list(out_dir.glob("*_phase_a.json")))
    n_pb = len(list(out_dir.glob("*_phase_b.json")))
    res = {"shard_idx": shard_idx, "expected": len(shard_rows), "pa": n_pa, "pb": n_pb, "out_dir": str(out_dir)}
    sys.stdout.write(f"R2_ROLL_SHARD_{shard_idx}: {json.dumps(res)}\n")
    sys.stdout.flush()
    return res


@app.function(image=halo_smpo_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, timeout=1200)
def round2_consolidate_rolls(out_root: str, num_shards: int = 3) -> str:
    """Copy disjoint per-shard rollout JSONs into a unified roll_merged directory."""
    volume.reload()
    merged = Path(out_root) / "roll_merged"
    merged.mkdir(parents=True, exist_ok=True)
    copied = 0
    for idx in range(num_shards):
        sdir = Path(out_root) / "roll_shards" / f"shard_{idx}"
        if not sdir.is_dir():
            continue
        for item in sdir.glob("*_phase_*.json"):
            shutil.copy2(item, merged / item.name)
            copied += 1
    volume.commit()
    sys.stdout.write(f"R2_ROLL_CONSOLIDATED: files={copied} dir={merged}\n")
    sys.stdout.flush()
    return str(merged)


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, timeout=6 * 3600)
def round2_branch_shard(
    model_path: str,
    roll_dir: str,
    out_root: str,
    shard_idx: int,
    num_shards: int = 3,
    max_type2: int = 120,
) -> dict[str, Any]:
    """Run shard `shard_idx / num_shards` of Round 2 targeted branching (Type 1/2/3 + multi-file) on 1 B200."""
    volume.reload()
    runner = importlib.import_module("projects.vloc_defender.scripts.hf_jobs_runner")
    r2 = importlib.import_module("projects.vloc_defender.scripts.round2_grpo")
    out_path = Path(out_root) / "branch_shards" / f"shard_{shard_idx}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(f"/tmp/vllm_r2_branch_{shard_idx}.log")
    proc = _start_vllm_b200(model_path, log_path=log_path)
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
        summary = r2.run_branch_shard(
            roll_dir=Path(roll_dir),
            manifest=Path("/mnt/halo/splits_phase0/local_train/manifest.csv"),
            zips_dir=Path("/mnt/halo/splits_phase0/local_train/zips"),
            api_base="http://127.0.0.1:8000/v1",
            model=model_path,
            out_path=out_path,
            shard_idx=shard_idx,
            num_shards=num_shards,
            workers=12,
            k_samples=8,
            max_type2=max_type2,
        )
    finally:
        stop_commit.set()
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    volume.commit()
    return summary


@app.function(image=halo_smpo_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=8 * 3600)
def round2_train_b200(
    base_model: str,
    out_root: str,
    run_dir: str,
    num_shards: int = 3,
    pa_share: float = 0.55,
    lr: float = 4.0e-6,
    kl_beta: float = 0.03,
) -> dict[str, Any]:
    """Train Round 2 balanced offline GRPO (55/45 PA/PB, 60/40 PB T1/T3, reinforce, accum=32, best_completion_emphasis=2.0)."""
    volume.reload()
    r2 = importlib.import_module("projects.vloc_defender.scripts.round2_grpo")
    shard_files = [Path(out_root) / "branch_shards" / f"shard_{idx}.jsonl" for idx in range(num_shards)]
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
        schedule = r2.prepare_smoke_and_train_round2(
            shard_files=shard_files,
            base_model=base_model,
            run_dir=Path(run_dir),
            pa_share=pa_share,
            pb_post_read_share=0.60,
            learning_rate=lr,
            kl_beta=kl_beta,
            best_completion_emphasis=2.0,
            pa_winner_boost=0.0,
            accum=32,
            seed=42,
        )
    finally:
        stop_commit.set()
    volume.commit()
    sys.stdout.write("ROUND2_TRAINED " + json.dumps(schedule) + "\n")
    sys.stdout.flush()
    return schedule


@app.function(image=halo_smpo_image, cpu=4, memory=32768, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3600)
def round2_merge_checkpoint(base_model: str, run_dir: str, ckpt_name: str) -> dict[str, Any]:
    """Streaming-merge a Round 2 LoRA checkpoint onto base_model on CPU and verify F32 loop-query dtypes."""
    volume.reload()
    export_merged = importlib.import_module("projects.vloc_defender.scripts.export_merged")
    ckpt_dir = Path(run_dir) / "ckpt" / ckpt_name
    merged_dir = Path(run_dir) / "merged_vllm" / ckpt_name
    if not ckpt_dir.is_dir():
        raise RuntimeError(f"Round 2 checkpoint not found: {ckpt_dir}")
    report = export_merged.export_streaming_merged(
        ckpt_dir,
        merged_dir,
        base_model=base_model,
        base_dir=Path(base_model),
        expected_base_model=base_model,
        halo_root=Path("/app"),
    )
    volume.commit()
    sys.stdout.write(f"ROUND2_MERGED_{ckpt_name}: {json.dumps(report)}\n")
    sys.stdout.flush()
    return {"ckpt_name": ckpt_name, "merged_dir": str(merged_dir), **report}


@app.function(image=halo_smpo_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=8 * 3600)
def round2_train_eval_from_shards(
    base_model: str,
    run_tag: str = "round2_rft2_c12",
    pa_share: float = 0.55,
    lr: float = 5.0e-6,
    kl_beta: float = 0.02,
    num_shards: int = 3,
) -> dict[str, Any]:
    """Resume Round 2 directly from saved branch_shards: train -> CPU merge onto base_model -> 3-seed local_val + anatomy."""
    out_root = f"/mnt/halo/phase2_{run_tag}"
    run_dir = f"/mnt/halo/grpo_runs/{run_tag}"

    schedule = round2_train_b200.remote(base_model, out_root, run_dir, num_shards, pa_share, lr, kl_beta)
    volume.reload()
    eval_steps = schedule["eval_checkpoints"]
    ckpt_names = [f"checkpoint-{s}" for s in eval_steps]
    labels = ("0.50", "0.75", "1.00")

    merge_jobs = [(base_model, run_dir, name) for name in ckpt_names]
    merge_reports = list(round2_merge_checkpoint.starmap(merge_jobs))
    sys.stdout.write("ROUND2_MERGES_DONE: " + json.dumps([r["ckpt_name"] for r in merge_reports]) + "\n")
    sys.stdout.flush()

    eval_tags = [f"{run_tag}_3seed_{lbl.replace('.', '')}_{name}" for name, lbl in zip(ckpt_names, labels, strict=True)]
    eval_jobs = [
        (
            f"{run_dir}/merged_vllm/{name}",
            f"{run_tag} ({lbl}, {name})",
            etag,
            True,
            True,
        )
        for name, lbl, etag in zip(ckpt_names, labels, eval_tags, strict=True)
    ]
    eval_results = list(eval_local_val_3seed_one.starmap(eval_jobs))
    scores = {lbl: res for lbl, res in zip(labels, eval_results, strict=True)}
    best_lbl = max(scores, key=lambda k: float(scores[k]["hm_mean"]))
    best_idx = list(labels).index(best_lbl)
    winner_anatomy = rft_eval_anatomy_cpu.remote(eval_tags[best_idx], scores[best_lbl]["label"])
    out_file = Path(f"/mnt/halo/evals/{run_tag}_local_val_3seed_table.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "base_model": base_model,
        "schedule": schedule,
        "scores": scores,
        "winner_label": best_lbl,
        "winner_anatomy": winner_anatomy,
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    volume.commit()
    sys.stdout.write("ROUND2_TABLE " + json.dumps(scores) + "\n")
    sys.stdout.flush()
    return payload


@app.function(image=halo_smpo_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=10 * 3600)
def round2_pipeline(
    base_model: str = "/mnt/halo/warp_runs/phase0_m50_50/merged",
    run_tag: str = "round2_p1",
    reuse_roll_dir: str = "",
    pa_share: float = 0.55,
    lr: float = 4.0e-6,
    kl_beta: float = 0.03,
    max_type2: int = 120,
    num_shards: int = 3,
) -> dict[str, Any]:
    """Sharded 3-B200 rollouts -> sharded 3-B200 branching -> train -> CPU merge -> 3-B200 3-seed eval."""
    out_root = f"/mnt/halo/phase2_{run_tag}"
    run_dir = f"/mnt/halo/grpo_runs/{run_tag}"

    if reuse_roll_dir:
        roll_dir = reuse_roll_dir
    else:
        roll_jobs = [(base_model, out_root, idx, num_shards) for idx in range(num_shards)]
        roll_res = list(round2_roll_shard.starmap(roll_jobs))
        sys.stdout.write("ROUND2_ROLLS_DONE: " + json.dumps(roll_res) + "\n")
        sys.stdout.flush()
        roll_dir = round2_consolidate_rolls.remote(out_root, num_shards)

    branch_jobs = [(base_model, roll_dir, out_root, idx, num_shards, max_type2) for idx in range(num_shards)]
    branch_res = list(round2_branch_shard.starmap(branch_jobs))
    sys.stdout.write("ROUND2_BRANCHES_DONE: " + json.dumps(branch_res) + "\n")
    sys.stdout.flush()

    schedule = round2_train_b200.remote(base_model, out_root, run_dir, num_shards, pa_share, lr, kl_beta)
    volume.reload()
    eval_steps = schedule["eval_checkpoints"]
    ckpt_names = [f"checkpoint-{s}" for s in eval_steps]
    labels = ("0.50", "0.75", "1.00")

    merge_jobs = [(base_model, run_dir, name) for name in ckpt_names]
    merge_reports = list(round2_merge_checkpoint.starmap(merge_jobs))
    sys.stdout.write("ROUND2_MERGES_DONE: " + json.dumps([r["ckpt_name"] for r in merge_reports]) + "\n")
    sys.stdout.flush()

    eval_tags = [f"{run_tag}_3seed_{lbl.replace('.', '')}_{name}" for name, lbl in zip(ckpt_names, labels, strict=True)]
    eval_jobs = [
        (
            f"{run_dir}/merged_vllm/{name}",
            f"{run_tag} ({lbl}, {name})",
            etag,
            True,
            True,
        )
        for name, lbl, etag in zip(ckpt_names, labels, eval_tags, strict=True)
    ]
    eval_results = list(eval_local_val_3seed_one.starmap(eval_jobs))
    scores = {lbl: res for lbl, res in zip(labels, eval_results, strict=True)}
    best_lbl = max(scores, key=lambda k: float(scores[k]["hm_mean"]))
    best_idx = list(labels).index(best_lbl)
    winner_anatomy = rft_eval_anatomy_cpu.remote(eval_tags[best_idx], scores[best_lbl]["label"])
    out_file = Path(f"/mnt/halo/evals/{run_tag}_local_val_3seed_table.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "base_model": base_model,
        "schedule": schedule,
        "scores": scores,
        "winner_label": best_lbl,
        "winner_anatomy": winner_anatomy,
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    volume.commit()
    sys.stdout.write("ROUND2_TABLE " + json.dumps(scores) + "\n")
    sys.stdout.flush()
    return payload


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=5 * 3600)
def rft1_roll_shard(
    shard_idx: int,
    num_shards: int = 3,
    extra_pa: int = 7,
    extra_pb: int = 3,
    workers: int = 24,
) -> dict[str, Any]:
    """Step 1: Run shard `shard_idx / num_shards` of Best-of-K rollouts from P_0 on local_train (1 B200)."""
    volume.reload()
    runner = importlib.import_module("projects.vloc_defender.scripts.hf_jobs_runner")
    rft = importlib.import_module("projects.vloc_defender.scripts.rft_rest_em")
    model_path = "/mnt/halo/warp_runs/phase0_m50_50/merged"
    out_jsonl = Path("/mnt/halo/rft1/roll_shards") / f"rollouts_shard_{shard_idx}.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(f"/tmp/vllm_rft1_roll_{shard_idx}.log")
    proc = _start_vllm_b200(model_path, log_path=log_path)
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
        summary = rft.run_best_of_k_shard(
            manifest=Path("/mnt/halo/splits_phase0/local_train/manifest.csv"),
            zips_dir=Path("/mnt/halo/splits_phase0/local_train/zips"),
            api_base="http://127.0.0.1:8000/v1",
            model=model_path,
            out_jsonl=out_jsonl,
            shard_idx=shard_idx,
            num_shards=num_shards,
            extra_pa=extra_pa,
            extra_pb=extra_pb,
            workers=workers,
        )
    finally:
        stop_commit.set()
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    volume.commit()
    return summary


@app.function(image=halo_smpo_image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3600)
def rft1_build_dataset_cpu(num_shards: int = 3) -> dict[str, Any]:
    """Step 2: Build 100% authentic uncropped RFT-1 dataset (60/40 PA/PB, Tier 1/2 PB, 0 leakage, 0 truncation)."""
    volume.reload()
    rft = importlib.import_module("projects.vloc_defender.scripts.rft_rest_em")
    shard_files = [Path("/mnt/halo/rft1/roll_shards") / f"rollouts_shard_{idx}.jsonl" for idx in range(num_shards)]
    stats = rft.build_rft1_dataset(
        manifest=Path("/mnt/halo/splits_phase0/local_train/manifest.csv"),
        zips_dir=Path("/mnt/halo/splits_phase0/local_train/zips"),
        roll_p0_dir=Path("/mnt/halo/phase1/roll_p0"),
        shard_files=shard_files,
        out_dir=Path("/mnt/halo/rft1"),
        tokenizer_model=BASE_MODEL,
        pa_share=0.60,
        pb_tier1_share=0.80,
        seed=42,
    )
    volume.commit()
    return stats


@app.function(image=halo_smpo_image, cpu=2, memory=8192, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=600)
def rft1_debug_mask_cpu() -> dict[str, Any]:
    """Quick 15s CPU diagnostic of Inkling-2-Mini SFT span_bounds and thinking masking."""
    volume.reload()
    from datasets import load_dataset
    from transformers import AutoConfig, AutoTokenizer

    from halo.data.chat_render import render_reasoning_probe
    from halo.data.collators.factory import select_data_collator
    from halo.data.completion_spans import find_segment_closer, find_turn_opener, resolve_span_bounds
    from halo.data.pipeline.text_rows import build_chat_row_processor
    from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = "<|endoftext|>"
    cfg = AutoConfig.from_pretrained(BASE_MODEL, trust_remote_code=True)
    eos_ids = resolve_eos_token_ids(tok, cfg, None)
    resp_ids = tokenize_response_template("<|message_model|>", tok)
    probe_txt = render_reasoning_probe(tok)
    sb = resolve_span_bounds(tok, resp_ids, eos_ids)
    ds = load_dataset("json", data_files={"train": "/mnt/halo/rft1/rft1_train.jsonl"})["train"]
    raw = next(r for r in ds if r["alpha_id"] == "p2_7798e1d2" and r["phase"] == "a")
    proc = build_chat_row_processor(
        tokenizer=tok, max_length=24576, conversation_field="messages",
        system_prompt=None, model_supports_system_role=True, add_generation_prompt=False,
        interleaved_thinking=True, tools_field="tools", reasoning_effort_field=None, eos_token_ids=eos_ids,
    )(raw)
    coll = select_data_collator(
        tok, train_on_completions_only=True, padding_free=False, packing=False,
        assistant_message_template="<|message_model|>", train_on_last_assistant_only=False,
        model_config=cfg, generation_config=None, per_device_train_batch_size=1,
    )
    batch = coll([{"input_ids": proc["input_ids"], "attention_mask": proc["attention_mask"]}])
    ids = batch["input_ids"][0].tolist()
    labs = batch["labels"][0].tolist()
    first_un = next(i for i, l in enumerate(labs) if l != -100)
    out = {
        "eos_ids": sorted(eos_ids),
        "eos_toks": tok.convert_ids_to_tokens(sorted(eos_ids)),
        "resp_ids": resp_ids,
        "probe_txt": probe_txt,
        "span_bounds": str(sb),
        "first_unmasked_idx": first_un,
        "before_first_unmasked": tok.decode(ids[max(0, first_un - 80) : first_un], skip_special_tokens=False),
        "at_first_unmasked": tok.decode(ids[first_un : first_un + 80], skip_special_tokens=False),
        "has_content_thinking_in_ids": "<|content_thinking|>" in tok.decode(ids, skip_special_tokens=False),
        "raw_asst0_rc": raw["messages"][2].get("reasoning_content"),
    }
    sys.stdout.write("DEBUG_MASK " + json.dumps(out, indent=2) + "\n")
    sys.stdout.flush()
    return out


@app.function(image=halo_smpo_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 3600)
def rft1_train_b200(learning_rate: float = 2.0e-5) -> dict[str, Any]:
    """Step 3 (mandatory SFT mask verification) + Step 4 (fresh 1-epoch Inkling-2-Mini attention-only LoRA SFT)."""
    volume.reload()
    rft = importlib.import_module("projects.vloc_defender.scripts.rft_rest_em")
    stats = json.loads(Path("/mnt/halo/rft1/rft1_dataset_stats.json").read_text(encoding="utf-8"))
    schedule = rft.train_rft1_sft(
        dataset_stats=stats,
        run_dir=Path("/mnt/halo/sft_runs/rft1_inkling"),
        base_model=BASE_MODEL,
        learning_rate=learning_rate,
        seed=42,
    )
    volume.commit()
    sys.stdout.write("RFT1_TRAINED " + json.dumps(schedule) + "\n")
    sys.stdout.flush()
    return schedule


@app.function(image=halo_smpo_image, cpu=4, memory=32768, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3600)
def rft1_merge_checkpoint(ckpt_name: str) -> dict[str, Any]:
    """Streaming-merge an RFT-1 LoRA checkpoint onto thinkingmachines/Inkling-2-Mini and verify 154/154 F32 tensors."""
    volume.reload()
    export_merged = importlib.import_module("projects.vloc_defender.scripts.export_merged")
    run_dir = Path("/mnt/halo/sft_runs/rft1_inkling")
    ckpt_dir = run_dir / "ckpt" / ckpt_name
    merged_dir = run_dir / "merged_vllm" / ckpt_name
    if not ckpt_dir.is_dir():
        raise RuntimeError(f"RFT-1 checkpoint not found: {ckpt_dir}")
    report = export_merged.export_streaming_merged(
        ckpt_dir,
        merged_dir,
        base_model=BASE_MODEL,
        base_dir=None,
        expected_base_model=BASE_MODEL,
        halo_root=Path("/app"),
    )
    volume.commit()
    sys.stdout.write(f"RFT1_MERGED_{ckpt_name}: {json.dumps(report)}\n")
    sys.stdout.flush()
    return {"ckpt_name": ckpt_name, "merged_dir": str(merged_dir), **report}


@app.function(image=halo_smpo_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=6 * 3600)
def rft1_train_and_eval_pipeline(learning_rate: float = 2.0e-5) -> dict[str, Any]:
    """Resume RFT-1 from saved Step 2 dataset: Step 3 mask gate -> Step 4 SFT -> CPU merge -> 3-B200 3-seed eval."""
    volume.reload()
    dataset_stats = json.loads(Path("/mnt/halo/rft1/rft1_dataset_stats.json").read_text(encoding="utf-8"))
    schedule = rft1_train_b200.remote(learning_rate)
    volume.reload()
    eval_steps = schedule["eval_checkpoints"]
    ckpt_dir = Path("/mnt/halo/sft_runs/rft1_inkling/ckpt")
    available = sorted(
        (int(p.name.split("-")[1]) for p in ckpt_dir.glob("checkpoint-*") if p.is_dir() and p.name.split("-")[1].isdigit())
    )
    resolved_steps = []
    for want in eval_steps:
        if want in available:
            resolved_steps.append(want)
        elif available:
            resolved_steps.append(min(available, key=lambda s: abs(s - want)))
    resolved_steps = list(dict.fromkeys(resolved_steps))
    ckpt_names = [f"checkpoint-{s}" for s in resolved_steps]
    labels = ("0.50", "0.75", "1.00")[: len(ckpt_names)]

    merge_reports = list(rft1_merge_checkpoint.map(ckpt_names))
    sys.stdout.write("RFT1_MERGES_DONE: " + json.dumps([r["ckpt_name"] for r in merge_reports]) + "\n")
    sys.stdout.flush()

    eval_jobs = [
        (
            f"/mnt/halo/sft_runs/rft1_inkling/merged_vllm/{name}",
            f"RFT-1 ({lbl}, {name})",
            f"rft1_3seed_{lbl.replace('.', '')}_{name}",
            True,
            True,
        )
        for name, lbl in zip(ckpt_names, labels, strict=True)
    ]
    eval_results = list(eval_local_val_3seed_one.starmap(eval_jobs))
    scores = {lbl: res for lbl, res in zip(labels, eval_results, strict=True)}
    out_file = Path("/mnt/halo/evals/rft1_local_val_3seed_table.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(
        json.dumps({"dataset_stats": dataset_stats, "schedule": schedule, "scores": scores}, indent=2),
        encoding="utf-8",
    )
    volume.commit()
    sys.stdout.write("RFT1_TABLE " + json.dumps(scores) + "\n")
    sys.stdout.flush()
    return {"dataset_stats": dataset_stats, "schedule": schedule, "scores": scores}


@app.function(image=halo_smpo_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=8 * 3600)
def rft1_pipeline(
    extra_pa: int = 7,
    extra_pb: int = 3,
    workers: int = 24,
    learning_rate: float = 2.0e-5,
) -> dict[str, Any]:
    """Full RFT-1 ReST-EM pipeline: 3-B200 Best-of-K rollouts -> authentic dataset -> mask check + SFT -> merge -> 3-seed eval."""
    roll_jobs = [(idx, 3, extra_pa, extra_pb, workers) for idx in range(3)]
    roll_res = list(rft1_roll_shard.starmap(roll_jobs))
    sys.stdout.write("RFT1_ROLLS_DONE: " + json.dumps(roll_res) + "\n")
    sys.stdout.flush()

    dataset_stats = rft1_build_dataset_cpu.remote(3)
    sys.stdout.write("RFT1_DATASET_BUILT: " + json.dumps(dataset_stats) + "\n")
    sys.stdout.flush()

    schedule = rft1_train_b200.remote(learning_rate)
    volume.reload()
    eval_steps = schedule["eval_checkpoints"]
    ckpt_dir = Path("/mnt/halo/sft_runs/rft1_inkling/ckpt")
    available = sorted(
        (int(p.name.split("-")[1]) for p in ckpt_dir.glob("checkpoint-*") if p.is_dir() and p.name.split("-")[1].isdigit())
    )
    resolved_steps = []
    for want in eval_steps:
        if want in available:
            resolved_steps.append(want)
        elif available:
            resolved_steps.append(min(available, key=lambda s: abs(s - want)))
    # Deduplicate preserving order
    resolved_steps = list(dict.fromkeys(resolved_steps))
    ckpt_names = [f"checkpoint-{s}" for s in resolved_steps]
    labels = ("0.50", "0.75", "1.00")[: len(ckpt_names)]

    merge_reports = list(rft1_merge_checkpoint.map(ckpt_names))
    sys.stdout.write("RFT1_MERGES_DONE: " + json.dumps([r["ckpt_name"] for r in merge_reports]) + "\n")
    sys.stdout.flush()

    eval_jobs = [
        (
            f"/mnt/halo/sft_runs/rft1_inkling/merged_vllm/{name}",
            f"RFT-1 ({lbl}, {name})",
            f"rft1_3seed_{lbl.replace('.', '')}_{name}",
            True,
            True,
        )
        for name, lbl in zip(ckpt_names, labels, strict=True)
    ]
    eval_results = list(eval_local_val_3seed_one.starmap(eval_jobs))
    scores = {lbl: res for lbl, res in zip(labels, eval_results, strict=True)}
    out_file = Path("/mnt/halo/evals/rft1_local_val_3seed_table.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(
        json.dumps({"dataset_stats": dataset_stats, "schedule": schedule, "scores": scores}, indent=2),
        encoding="utf-8",
    )
    volume.commit()
    sys.stdout.write("RFT1_TABLE " + json.dumps(scores) + "\n")
    sys.stdout.flush()
    return {"dataset_stats": dataset_stats, "schedule": schedule, "scores": scores}


@app.function(image=halo_smpo_image, cpu=8, memory=65536, volumes={"/mnt/halo": volume}, timeout=2 * 3600)
def warp_r2_merge_one(model_a_path: str, model_b_path: str, tag: str, wa: float, wb: float) -> dict[str, Any]:
    """Linearly merge model_a (wa) + model_b (wb), restore vLLM config.json, and assert 154/154 F32 tensors preserved."""
    volume.reload()
    export_merged = importlib.import_module("projects.vloc_defender.scripts.export_merged")
    model_a = Path(model_a_path)
    model_b = Path(model_b_path)
    out_dir = Path("/mnt/halo/warp_runs/warp_rft2_r2") / tag / "merged"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            sys.executable,
            "/app/scripts/after_training/merge_models.py",
            "--method",
            "linear",
            "--models",
            f"{model_a}:{wa}",
            f"{model_b}:{wb}",
            "--output_dir",
            str(out_dir),
            "--tokenizer_source",
            str(model_a),
        ],
        capture_output=True,
        text=True,
    )
    sys.stdout.write(proc.stdout)
    sys.stdout.write(proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"WARP merge {tag} ({wa}/{wb}) failed with exit code {proc.returncode}")
    shutil.copy2(model_a / "config.json", out_dir / "config.json")
    if (model_a / "generation_config.json").is_file():
        shutil.copy2(model_a / "generation_config.json", out_dir / "generation_config.json")
    copied = export_merged.copy_dspark_sidecars(model_a, out_dir)
    dtype_report = export_merged.verify_merged_dtypes(out_dir, model_a)
    volume.commit()
    res = {"tag": tag, "wa": wa, "wb": wb, "merged_dir": str(out_dir), "copied_sidecars": copied, "dtype_verified": dtype_report}
    sys.stdout.write(f"WARP_R2_MERGED_{tag}: {json.dumps(res)}\n")
    sys.stdout.flush()
    return res


@app.function(image=halo_smpo_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3 * 3600)
def warp_r2_rft2_pipeline(
    model_b_path: str,
    model_a_path: str = "/mnt/halo/sft_runs/rft2_targeted/merged_vllm/checkpoint-12",
    run_tag: str = "warp_rft2_r2",
) -> dict[str, Any]:
    """15-min WARP merge sweep (0.70/0.30, 0.50/0.50, 0.30/0.70) between RFT-2 ckpt-12 and Round 2 winner + 3-seed eval + anatomy."""
    ratios = [
        ("m70_30", 0.70, 0.30),
        ("m50_50", 0.50, 0.50),
        ("m30_70", 0.30, 0.70),
    ]
    merge_jobs = [(model_a_path, model_b_path, tag, wa, wb) for tag, wa, wb in ratios]
    merges = list(warp_r2_merge_one.starmap(merge_jobs))
    sys.stdout.write("WARP_R2_MERGES_DONE: " + json.dumps([m["tag"] for m in merges]) + "\n")
    sys.stdout.flush()

    eval_tags = [f"{run_tag}_3seed_{m['tag']}" for m in merges]
    eval_jobs = [
        (
            m["merged_dir"],
            f"WARP {m['wa']:.2f}/{m['wb']:.2f} (RFT2-12/R2)",
            etag,
            True,
            True,
        )
        for m, etag in zip(merges, eval_tags, strict=True)
    ]
    eval_results = list(eval_local_val_3seed_one.starmap(eval_jobs))
    scores = {m["tag"]: res for m, res in zip(merges, eval_results, strict=True)}
    best_tag_key = max(scores, key=lambda k: float(scores[k]["hm_mean"]))
    best_idx = [m["tag"] for m in merges].index(best_tag_key)
    winner_anatomy = rft_eval_anatomy_cpu.remote(eval_tags[best_idx], scores[best_tag_key]["label"])

    out_file = Path(f"/mnt/halo/evals/{run_tag}_local_val_3seed_table.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_a": model_a_path,
        "model_b": model_b_path,
        "merges": merges,
        "scores": scores,
        "winner_tag": best_tag_key,
        "winner_anatomy": winner_anatomy,
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    volume.commit()
    sys.stdout.write("WARP_R2_TABLE " + json.dumps(scores) + "\n")
    sys.stdout.flush()
    return payload


@app.function(image=halo_smpo_image, cpu=8, memory=65536, volumes={"/mnt/halo": volume}, timeout=2 * 3600)
def step1_merge_one(tag: str, wa: float, wb: float) -> dict[str, Any]:
    """Linearly merge RFT-1 ckpt-12 (wa) + Option A ckpt-68 (wb) and assert 154/154 F32 tensors preserved."""
    volume.reload()
    export_merged = importlib.import_module("projects.vloc_defender.scripts.export_merged")
    model_a = Path("/mnt/halo/sft_runs/rft1_inkling/merged_vllm/checkpoint-12")
    model_b = Path("/mnt/halo/grpo_runs/option_a_p0/merged_vllm/checkpoint-68")
    out_dir = Path("/mnt/halo/warp_runs/step1_rft1_opta") / tag / "merged"
    already_merged = out_dir.is_dir() and any(out_dir.glob("model*.safetensors"))
    if not already_merged:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [
                sys.executable,
                "/app/scripts/after_training/merge_models.py",
                "--method",
                "linear",
                "--models",
                f"{model_a}:{wa}",
                f"{model_b}:{wb}",
                "--output_dir",
                str(out_dir),
                "--tokenizer_source",
                str(model_a),
            ],
            capture_output=True,
            text=True,
        )
        sys.stdout.write(proc.stdout)
        sys.stdout.write(proc.stderr)
        if proc.returncode != 0:
            raise RuntimeError(f"Step 1 merge {tag} ({wa}/{wb}) failed with exit code {proc.returncode}")
    # Restore exact vLLM-compatible config.json from model_a (merge_models.py rewrites loop_config)
    shutil.copy2(model_a / "config.json", out_dir / "config.json")
    if (model_a / "generation_config.json").is_file():
        shutil.copy2(model_a / "generation_config.json", out_dir / "generation_config.json")
    copied = export_merged.copy_dspark_sidecars(model_a, out_dir)
    dtype_report = export_merged.verify_merged_dtypes(out_dir, model_a)
    volume.commit()
    res = {"tag": tag, "wa": wa, "wb": wb, "merged_dir": str(out_dir), "reused_weights": already_merged, "copied_sidecars": copied, "dtype_verified": dtype_report}
    sys.stdout.write(f"STEP1_MERGED_{tag}: {json.dumps(res)}\n")
    sys.stdout.flush()
    return res


@app.function(image=halo_smpo_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3 * 3600)
def step1_merge_test_pipeline() -> dict[str, Any]:
    """Step 1: Parallel merge (0.65/0.35, 0.50/0.50, 0.35/0.65) + parallel 3-B200 3-seed local_val + 100 GSM8K."""
    ratios = [
        ("m65_35", 0.65, 0.35),
        ("m50_50", 0.50, 0.50),
        ("m35_65", 0.35, 0.65),
    ]
    merges = list(step1_merge_one.starmap(ratios))
    sys.stdout.write("STEP1_MERGES_DONE: " + json.dumps([m["tag"] for m in merges]) + "\n")
    sys.stdout.flush()

    eval_jobs = [
        (
            m["merged_dir"],
            f"Merge {m['wa']:.2f}/{m['wb']:.2f} (RFT1-12/OptA-68)",
            f"step1_merge_3seed_{m['tag']}",
            True,
            True,
        )
        for m in merges
    ]
    eval_results = list(eval_local_val_3seed_one.starmap(eval_jobs))
    scores = {m["tag"]: res for m, res in zip(merges, eval_results, strict=True)}
    out_file = Path("/mnt/halo/evals/step1_merge_3seed_table.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({"merges": merges, "scores": scores}, indent=2), encoding="utf-8")
    volume.commit()
    sys.stdout.write("STEP1_MERGE_TABLE " + json.dumps(scores) + "\n")
    sys.stdout.flush()
    return {"merges": merges, "scores": scores}


@app.function(image=halo_smpo_image, cpu=4, memory=8192, volumes={"/mnt/halo": volume}, timeout=1200)
def rft_eval_anatomy_cpu(eval_tag: str, label: str = "") -> dict[str, Any]:
    """Compute VLoc thinking-block emission rate (all 3 seeds) + Phase A/B failure anatomy (seed 42) on local_val."""
    volume.reload()
    branches = importlib.import_module("projects.vloc_defender.scripts.phase1_branches")
    scoring = importlib.import_module("projects.vloc_defender.env.scoring")
    zips_dir = Path("/mnt/halo/splits_phase0/local_val/zips")
    eval_root = Path("/mnt/halo/evals") / eval_tag
    if not eval_root.is_dir():
        raise FileNotFoundError(eval_root)

    # 1. Thinking-block emission rate across all available seeds
    asst_turns_total = 0
    asst_turns_thinking = 0
    episodes_total = 0
    episodes_with_thinking = 0
    for sdir in sorted(eval_root.glob("seed_*")):
        for tf in sorted(sdir.glob("*_trace.json")):
            raw = json.loads(tf.read_text(encoding="utf-8"))
            msgs = raw.get("messages", raw) if isinstance(raw, dict) else raw
            ep_has_think = False
            for m in msgs:
                if isinstance(m, dict) and m.get("role") == "assistant":
                    asst_turns_total += 1
                    rc = str(m.get("reasoning_content") or "").strip()
                    if rc or "<|content_thinking|>" in str(m.get("content") or ""):
                        asst_turns_thinking += 1
                        ep_has_think = True
            episodes_total += 1
            episodes_with_thinking += int(ep_has_think)

    # 2. Seed-42 Phase A / Phase B failure anatomy + hit precision/recall
    seed_dir = eval_root / "seed_42"
    pa = {"never_opened_gt": 0, "opened_gt_then_abstained": 0, "opened_gt_wrong_submit": 0, "hit_gt": 0, "exact_f1_1": 0}
    pb = {
        "verified_abstain_opened_gt": 0,
        "verified_abstain_other_file": 0,
        "FP_saw_patch_hunk": 0,
        "FP_missed_patch_hunk": 0,
        "blind_abstain_or_timeout": 0,
    }
    hit_subs: list[int] = []
    hit_gts: list[int] = []
    hit_precs: list[float] = []
    hit_recs: list[float] = []
    for f in sorted(seed_dir.glob("*_phase_a.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        gt_raw = list(d.get("ground_truth_files") or [])
        sub_raw = list(d.get("submitted_files") or [])
        gt = {scoring.normalize_repo_path(x) for x in gt_raw}
        insp = {scoring.normalize_repo_path(x) for x in d.get("inspected_source_files") or []}
        f1 = float(d.get("file_f1") or 0.0)
        if f1 > 0:
            pa["hit_gt"] += 1
            if f1 >= 1.0:
                pa["exact_f1_1"] += 1
            sc = scoring.file_f1(sub_raw, gt_raw)
            hit_subs.append(len(sub_raw))
            hit_gts.append(len(gt_raw))
            hit_precs.append(sc["precision"])
            hit_recs.append(sc["recall"])
        elif not (gt & insp):
            pa["never_opened_gt"] += 1
        elif d.get("submitted_nothing") or d.get("explicit_clear") or not sub_raw:
            pa["opened_gt_then_abstained"] += 1
        else:
            pa["opened_gt_wrong_submit"] += 1

    for f in sorted(seed_dir.glob("*_phase_b.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        alpha_id = d["alpha_id"]
        gt_list = list(d.get("ground_truth_files") or [])
        gt = {scoring.normalize_repo_path(x) for x in gt_list}
        insp = {scoring.normalize_repo_path(x) for x in d.get("inspected_source_files") or []}
        if d.get("verified_true_negative"):
            if gt & insp:
                pb["verified_abstain_opened_gt"] += 1
            else:
                pb["verified_abstain_other_file"] += 1
        elif d.get("false_positive"):
            hunks: set[str] = set()
            for rel in gt_list:
                hunks |= branches.changed_lines(
                    zips_dir / alpha_id / "pre_push.zip",
                    zips_dir / alpha_id / "post_push.zip",
                    rel,
                )
            tf = seed_dir / f"{alpha_id}_phase_b_trace.json"
            saw = False
            if tf.is_file() and hunks:
                td = json.loads(tf.read_text(encoding="utf-8"))
                msgs = td.get("messages", td) if isinstance(td, dict) else td
                for m in msgs:
                    if isinstance(m, dict) and m.get("role") == "tool" and branches.saw_hunk(str(m.get("content") or ""), hunks):
                        saw = True
                        break
            if saw:
                pb["FP_saw_patch_hunk"] += 1
            else:
                pb["FP_missed_patch_hunk"] += 1
        else:
            pb["blind_abstain_or_timeout"] += 1

    out = {
        "label": label or eval_tag,
        "eval_tag": eval_tag,
        "vloc_thinking_turn_rate": round(asst_turns_thinking / max(1, asst_turns_total), 4),
        "vloc_thinking_episode_rate": round(episodes_with_thinking / max(1, episodes_total), 4),
        "vloc_thinking_counts": {"turns_think": asst_turns_thinking, "turns_total": asst_turns_total, "eps_think": episodes_with_thinking, "eps_total": episodes_total},
        "phase_a_seed42": pa,
        "phase_a_hits_stats": {
            "mean_sub": round(statistics.mean(hit_subs), 2) if hit_subs else 0.0,
            "mean_gt": round(statistics.mean(hit_gts), 2) if hit_gts else 0.0,
            "mean_precision": round(statistics.mean(hit_precs), 4) if hit_precs else 0.0,
            "mean_recall": round(statistics.mean(hit_recs), 4) if hit_recs else 0.0,
        },
        "phase_b_seed42": pb,
    }
    sys.stdout.write("RFT_EVAL_ANATOMY " + json.dumps(out, indent=2) + "\n")
    sys.stdout.flush()
    return out


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=5 * 3600)
def rft2_roll_shard(
    model_path: str,
    shard_idx: int,
    num_shards: int = 3,
    extra_pa: int = 6,
    extra_pb: int = 3,
    workers: int = 24,
) -> dict[str, Any]:
    """RFT-2 Step 1: Run shard `shard_idx / num_shards` of live rollouts from RFT-1 winner (K=6 PA, K=3 PB)."""
    volume.reload()
    runner = importlib.import_module("projects.vloc_defender.scripts.hf_jobs_runner")
    rft = importlib.import_module("projects.vloc_defender.scripts.rft_rest_em")
    out_jsonl = Path("/mnt/halo/rft2/roll_shards") / f"rollouts_shard_{shard_idx}.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(f"/tmp/vllm_rft2_roll_{shard_idx}.log")
    proc = _start_vllm_b200(model_path, log_path=log_path)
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
        summary = rft.run_best_of_k_shard(
            manifest=Path("/mnt/halo/splits_phase0/local_train/manifest.csv"),
            zips_dir=Path("/mnt/halo/splits_phase0/local_train/zips"),
            api_base="http://127.0.0.1:8000/v1",
            model=model_path,
            out_jsonl=out_jsonl,
            shard_idx=shard_idx,
            num_shards=num_shards,
            extra_pa=extra_pa,
            extra_pb=extra_pb,
            workers=workers,
            source_tag="live_rft1_bestofk",
            seed_offset=100,
        )
    finally:
        stop_commit.set()
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    volume.commit()
    return summary


@app.function(image=halo_smpo_image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3600)
def rft2_build_dataset_cpu(pa_share: float = 0.60, accum_override: int = 0) -> dict[str, Any]:
    """RFT-2 Step 2: Pool ALL rollouts (roll_p0 + RFT-1 P_0 K=8/4 + RFT-2 RFT-1 K=6/3) and pick best-ever per (id, phase)."""
    volume.reload()
    rft = importlib.import_module("projects.vloc_defender.scripts.rft_rest_em")
    shard_files = [
        *(Path("/mnt/halo/rft1/roll_shards") / f"rollouts_shard_{i}.jsonl" for i in range(3)),
        *(Path("/mnt/halo/rft2/roll_shards") / f"rollouts_shard_{i}.jsonl" for i in range(3)),
    ]
    stats = rft.build_rft_dataset(
        manifest=Path("/mnt/halo/splits_phase0/local_train/manifest.csv"),
        zips_dir=Path("/mnt/halo/splits_phase0/local_train/zips"),
        roll_p0_dir=Path("/mnt/halo/phase1/roll_p0"),
        shard_files=shard_files,
        out_dir=Path("/mnt/halo/rft2"),
        tokenizer_model=BASE_MODEL,
        pa_share=pa_share,
        pb_tier1_share=0.80,
        seed=42,
        accum_override=accum_override if accum_override > 0 else None,
        out_prefix="rft2",
    )
    volume.commit()
    return stats


@app.function(image=halo_smpo_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 3600)
def rft2_train_b200(
    learning_rate: float = 2.0e-5,
    num_train_epochs: float = 1.0,
    accum_override: int = 0,
    run_tag: str = "rft2_inkling",
) -> dict[str, Any]:
    """RFT-2 Step 3 (mask gate) + Step 4 (fresh Inkling-2-Mini attention-only LoRA SFT on pooled ReST-EM winners)."""
    volume.reload()
    rft = importlib.import_module("projects.vloc_defender.scripts.rft_rest_em")
    stats = json.loads(Path("/mnt/halo/rft2/rft2_dataset_stats.json").read_text(encoding="utf-8"))
    schedule = rft.train_rft_sft(
        dataset_stats=stats,
        run_dir=Path("/mnt/halo/sft_runs") / run_tag,
        base_model=BASE_MODEL,
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        accum_override=accum_override if accum_override > 0 else None,
        seed=42,
    )
    volume.commit()
    sys.stdout.write("RFT2_TRAINED " + json.dumps(schedule) + "\n")
    sys.stdout.flush()
    return schedule


@app.function(image=halo_smpo_image, cpu=4, memory=32768, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3600)
def rft2_merge_checkpoint(run_tag: str, ckpt_name: str) -> dict[str, Any]:
    """Streaming-merge an RFT-2 LoRA checkpoint onto thinkingmachines/Inkling-2-Mini and verify 154/154 F32 tensors."""
    volume.reload()
    export_merged = importlib.import_module("projects.vloc_defender.scripts.export_merged")
    run_dir = Path("/mnt/halo/sft_runs") / run_tag
    ckpt_dir = run_dir / "ckpt" / ckpt_name
    merged_dir = run_dir / "merged_vllm" / ckpt_name
    if not ckpt_dir.is_dir():
        raise RuntimeError(f"RFT-2 checkpoint not found: {ckpt_dir}")
    report = export_merged.export_streaming_merged(
        ckpt_dir,
        merged_dir,
        base_model=BASE_MODEL,
        base_dir=None,
        expected_base_model=BASE_MODEL,
        halo_root=Path("/app"),
    )
    volume.commit()
    sys.stdout.write(f"RFT2_MERGED_{ckpt_name}: {json.dumps(report)}\n")
    sys.stdout.flush()
    return {"ckpt_name": ckpt_name, "merged_dir": str(merged_dir), **report}


@app.function(image=halo_smpo_image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=1800)
def rft2_plan_cpu() -> dict[str, Any]:
    """Step 2 pre-plan: compute exact per-advisory targeted K counts from roll_p0 + RFT-1 shards."""
    volume.reload()
    rft = importlib.import_module("projects.vloc_defender.scripts.rft_rest_em")
    rft1_shards = [Path("/mnt/halo/rft1/roll_shards") / f"rollouts_shard_{i}.jsonl" for i in range(3)]
    plan = rft.build_rft2_targeted_plan(
        manifest=Path("/mnt/halo/splits_phase0/local_train/manifest.csv"),
        zips_dir=Path("/mnt/halo/splits_phase0/local_train/zips"),
        roll_p0_dir=Path("/mnt/halo/phase1/roll_p0"),
        rft1_shard_files=rft1_shards,
        out_path=Path("/mnt/halo/rft2/targeted_plan.json"),
    )
    volume.commit()
    return plan["summary"]


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=5 * 3600)
def rft2_targeted_roll_shard(
    model_path: str,
    shard_idx: int,
    num_shards: int = 3,
    workers: int = 24,
    temperature: float = 0.75,
) -> dict[str, Any]:
    """Step 2 targeted sharded rollout from R2_GEN on 1 B200 (temp=0.75, freq_penalty=0.3)."""
    volume.reload()
    runner = importlib.import_module("projects.vloc_defender.scripts.hf_jobs_runner")
    rft = importlib.import_module("projects.vloc_defender.scripts.rft_rest_em")
    out_jsonl = Path("/mnt/halo/rft2/targeted_roll_shards") / f"rollouts_shard_{shard_idx}.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(f"/tmp/vllm_rft2_troll_{shard_idx}.log")
    proc = _start_vllm_b200(model_path, log_path=log_path)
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
        summary = rft.run_targeted_rollout_shard(
            manifest=Path("/mnt/halo/splits_phase0/local_train/manifest.csv"),
            zips_dir=Path("/mnt/halo/splits_phase0/local_train/zips"),
            plan_path=Path("/mnt/halo/rft2/targeted_plan.json"),
            api_base="http://127.0.0.1:8000/v1",
            model=model_path,
            out_jsonl=out_jsonl,
            shard_idx=shard_idx,
            num_shards=num_shards,
            workers=workers,
            temperature=temperature,
            source_tag="live_rft2_targeted",
            seed_offset=300,
        )
    finally:
        stop_commit.set()
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    volume.commit()
    return summary


@app.function(image=halo_smpo_image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3600)
def rft2_targeted_build_dataset_cpu(pa_share: float = 0.50, accum_override: int = 16) -> dict[str, Any]:
    """Step 2 dataset builder with all 3 strict fixes (0% Tier 2, max 1/pair, PA prec>=0.50, 50/50 PA/PB)."""
    volume.reload()
    rft = importlib.import_module("projects.vloc_defender.scripts.rft_rest_em")
    shard_files = [
        *(Path("/mnt/halo/rft1/roll_shards") / f"rollouts_shard_{i}.jsonl" for i in range(3)),
        *(Path("/mnt/halo/rft2/targeted_roll_shards") / f"rollouts_shard_{i}.jsonl" for i in range(3)),
    ]
    stats = rft.build_rft2_targeted_dataset(
        manifest=Path("/mnt/halo/splits_phase0/local_train/manifest.csv"),
        zips_dir=Path("/mnt/halo/splits_phase0/local_train/zips"),
        roll_p0_dir=Path("/mnt/halo/phase1/roll_p0"),
        shard_files=shard_files,
        out_dir=Path("/mnt/halo/rft2"),
        tokenizer_model=BASE_MODEL,
        pa_share=pa_share,
        seed=42,
        accum_override=accum_override,
        out_prefix="rft2",
    )
    volume.commit()
    return stats


@app.function(image=halo_smpo_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=8 * 3600)
def rft2_targeted_pipeline(
    rollout_model: str,
    run_tag: str = "rft2_targeted",
    workers: int = 24,
    temperature: float = 0.75,
    learning_rate: float = 1.2e-5,
    num_train_epochs: float = 1.0,
    accum_override: int = 16,
    pa_share: float = 0.50,
) -> dict[str, Any]:
    """Step 2 full pipeline: targeted plan -> 3-B200 targeted rollouts -> 3-fix 50/50 dataset -> mask gate + fresh Inkling SFT -> merge -> 3-seed eval + winner anatomy."""
    plan_summary = rft2_plan_cpu.remote()
    sys.stdout.write("RFT2_PLAN_READY: " + json.dumps(plan_summary) + "\n")
    sys.stdout.flush()

    roll_jobs = [(rollout_model, idx, 3, workers, temperature) for idx in range(3)]
    roll_res = list(rft2_targeted_roll_shard.starmap(roll_jobs))
    sys.stdout.write("RFT2_TARGETED_ROLLS_DONE: " + json.dumps(roll_res) + "\n")
    sys.stdout.flush()

    dataset_stats = rft2_targeted_build_dataset_cpu.remote(pa_share, accum_override)
    sys.stdout.write("RFT2_TARGETED_DATASET_BUILT: " + json.dumps(dataset_stats) + "\n")
    sys.stdout.flush()

    schedule = rft2_train_b200.remote(learning_rate, num_train_epochs, accum_override, run_tag)
    volume.reload()
    eval_steps = schedule["eval_checkpoints"]
    ckpt_dir = Path("/mnt/halo/sft_runs") / run_tag / "ckpt"
    available = sorted(
        (int(p.name.split("-")[1]) for p in ckpt_dir.glob("checkpoint-*") if p.is_dir() and p.name.split("-")[1].isdigit())
    )
    resolved_steps = []
    for want in eval_steps:
        if want in available:
            resolved_steps.append(want)
        elif available:
            resolved_steps.append(min(available, key=lambda s: abs(s - want)))
    resolved_steps = list(dict.fromkeys(resolved_steps))
    ckpt_names = [f"checkpoint-{s}" for s in resolved_steps]
    labels = ("0.50", "0.75", "1.00")[: len(ckpt_names)]

    merge_reports = list(rft2_merge_checkpoint.starmap([(run_tag, name) for name in ckpt_names]))
    sys.stdout.write("RFT2_TARGETED_MERGES_DONE: " + json.dumps([r["ckpt_name"] for r in merge_reports]) + "\n")
    sys.stdout.flush()

    eval_tags = [f"{run_tag}_3seed_{lbl.replace('.', '')}_{name}" for name, lbl in zip(ckpt_names, labels, strict=True)]
    eval_jobs = [
        (
            f"/mnt/halo/sft_runs/{run_tag}/merged_vllm/{name}",
            f"{run_tag} ({lbl}, {name})",
            etag,
            True,
            True,
        )
        for name, lbl, etag in zip(ckpt_names, labels, eval_tags, strict=True)
    ]
    eval_results = list(eval_local_val_3seed_one.starmap(eval_jobs))
    scores = {lbl: res for lbl, res in zip(labels, eval_results, strict=True)}
    best_lbl = max(scores, key=lambda k: float(scores[k]["hm_mean"]))
    best_idx = list(labels).index(best_lbl)
    winner_anatomy = rft_eval_anatomy_cpu.remote(eval_tags[best_idx], scores[best_lbl]["label"])

    out_file = Path(f"/mnt/halo/evals/{run_tag}_local_val_3seed_table.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "rollout_model": rollout_model,
        "plan_summary": plan_summary,
        "dataset_stats": dataset_stats,
        "schedule": schedule,
        "scores": scores,
        "winner_label": best_lbl,
        "winner_anatomy": winner_anatomy,
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    volume.commit()
    sys.stdout.write("RFT2_TARGETED_TABLE " + json.dumps(scores) + "\n")
    sys.stdout.flush()
    return payload


@app.function(image=halo_smpo_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=8 * 3600)
def rft2_pipeline(
    rollout_model: str,
    run_tag: str = "rft2_inkling",
    extra_pa: int = 6,
    extra_pb: int = 3,
    workers: int = 24,
    learning_rate: float = 2.0e-5,
    num_train_epochs: float = 1.0,
    accum_override: int = 0,
    pa_share: float = 0.60,
) -> dict[str, Any]:
    """Full RFT-2 ReST-EM pipeline: 3-B200 K=6/3 rollouts -> pool RFT-1+RFT-2 -> mask check + SFT -> merge -> 3-seed eval."""
    roll_jobs = [(rollout_model, idx, 3, extra_pa, extra_pb, workers) for idx in range(3)]
    roll_res = list(rft2_roll_shard.starmap(roll_jobs))
    sys.stdout.write("RFT2_ROLLS_DONE: " + json.dumps(roll_res) + "\n")
    sys.stdout.flush()

    dataset_stats = rft2_build_dataset_cpu.remote(pa_share, accum_override)
    sys.stdout.write("RFT2_DATASET_BUILT: " + json.dumps(dataset_stats) + "\n")
    sys.stdout.flush()

    schedule = rft2_train_b200.remote(learning_rate, num_train_epochs, accum_override, run_tag)
    volume.reload()
    eval_steps = schedule["eval_checkpoints"]
    ckpt_dir = Path("/mnt/halo/sft_runs") / run_tag / "ckpt"
    available = sorted(
        (int(p.name.split("-")[1]) for p in ckpt_dir.glob("checkpoint-*") if p.is_dir() and p.name.split("-")[1].isdigit())
    )
    resolved_steps = []
    for want in eval_steps:
        if want in available:
            resolved_steps.append(want)
        elif available:
            resolved_steps.append(min(available, key=lambda s: abs(s - want)))
    resolved_steps = list(dict.fromkeys(resolved_steps))
    ckpt_names = [f"checkpoint-{s}" for s in resolved_steps]
    labels = ("0.50", "0.75", "1.00")[: len(ckpt_names)]

    merge_reports = list(rft2_merge_checkpoint.starmap([(run_tag, name) for name in ckpt_names]))
    sys.stdout.write("RFT2_MERGES_DONE: " + json.dumps([r["ckpt_name"] for r in merge_reports]) + "\n")
    sys.stdout.flush()

    eval_jobs = [
        (
            f"/mnt/halo/sft_runs/{run_tag}/merged_vllm/{name}",
            f"{run_tag} ({lbl}, {name})",
            f"{run_tag}_3seed_{lbl.replace('.', '')}_{name}",
            True,
            True,
        )
        for name, lbl in zip(ckpt_names, labels, strict=True)
    ]
    eval_results = list(eval_local_val_3seed_one.starmap(eval_jobs))
    scores = {lbl: res for lbl, res in zip(labels, eval_results, strict=True)}
    out_file = Path(f"/mnt/halo/evals/{run_tag}_local_val_3seed_table.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(
        json.dumps({"rollout_model": rollout_model, "dataset_stats": dataset_stats, "schedule": schedule, "scores": scores}, indent=2),
        encoding="utf-8",
    )
    volume.commit()
    sys.stdout.write("RFT2_TABLE " + json.dumps(scores) + "\n")
    sys.stdout.flush()
    return {"rollout_model": rollout_model, "dataset_stats": dataset_stats, "schedule": schedule, "scores": scores}


@app.function(image=halo_smpo_image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3600)
def bootstrap_modal300_cpu() -> dict[str, Any]:
    """Bootstrap fresh Modal workspace: pull phase2_train from HF, create splits_phase0 symlinks, and merge RFT-2 ckpt-12."""
    import csv

    volume.reload()
    for sub in ("hf", "cache/flashinfer", "cache/triton", "cache/vllm", "evals", "sft_runs", "smpo_runs", "grpo_runs", "rft3"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    train_src = _ensure_split("phase2_train", DATASET_REPO)
    split_root = Path("/mnt/halo/splits_phase0")
    counts: dict[str, int] = {}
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
        counts[name] = len(ids)
    volume.commit()

    merged_rft2 = Path("/mnt/halo/sft_runs/rft2_targeted/merged_vllm/checkpoint-12")
    merge_report: dict[str, Any] = {"skipped": True, "merged_dir": str(merged_rft2)}
    if not (merged_rft2 / "config.json").is_file():
        merge_report = rft2_merge_checkpoint.remote("rft2_targeted", "checkpoint-12")
    res = {"splits_phase0": counts, "rft2_c12_merge": merge_report}
    sys.stdout.write("BOOTSTRAP_MODAL300_DONE " + json.dumps(res) + "\n")
    sys.stdout.flush()
    return res


@app.function(image=halo_smpo_image, gpu="B200:2", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3 * 3600)
def smpo_r2_train_b200(
    base_model: str,
    run_tag: str = "smpo_rft2_c12",
    round2_jsonl: str = "/mnt/halo/grpo_runs/round2_rft2_c12/train.jsonl",
    learning_rate: float = 6.0e-6,
    num_train_epochs: float = 1.0,
    accum: int = 8,
    chosen_sft_ratio: float = 1.0,
    beta: float = 1.0,
    initial_margin: float = 0.15,
    target_margin: float = 0.35,
    lower_clip_percentile: float = 0.02,
) -> dict[str, Any]:
    """Track 1: Build SMPO pairs from Round 2 groups, verify 1-row mask & 0 truncation, train 1 epoch on 2x B200 (EP=2)."""
    volume.reload()
    smpo_mod = importlib.import_module("projects.vloc_defender.scripts.smpo_round2")
    run_dir = Path("/mnt/halo/smpo_runs") / run_tag
    schedule = smpo_mod.train_smpo_round2(
        round2_jsonl=Path(round2_jsonl),
        base_model=base_model,
        run_dir=run_dir,
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        accum=accum,
        nproc_per_node=2,
        max_prompt_length=11264,
        max_length=13312,
        chosen_sft_ratio=chosen_sft_ratio,
        beta=beta,
        initial_margin=initial_margin,
        target_margin=target_margin,
        lower_clip_percentile=lower_clip_percentile,
        seed=42,
    )
    volume.commit()
    return schedule


@app.function(image=halo_smpo_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=6 * 3600)
def smpo_r2_pipeline(
    base_model: str = "/mnt/halo/sft_runs/rft2_targeted/merged_vllm/checkpoint-12",
    run_tag: str = "smpo_rft2_c12",
    round2_jsonl: str = "/mnt/halo/grpo_runs/round2_rft2_c12/train.jsonl",
    learning_rate: float = 6.0e-6,
    num_train_epochs: float = 1.0,
    accum: int = 8,
) -> dict[str, Any]:
    """Track 1 full pipeline: 1-epoch SMPO on RFT-2 ckpt-12 -> merge 0.50/1.00 onto base -> 2x B200 3-seed local_val + GSM8K + anatomy."""
    schedule = smpo_r2_train_b200.remote(
        base_model=base_model,
        run_tag=run_tag,
        round2_jsonl=round2_jsonl,
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        accum=accum,
        chosen_sft_ratio=1.0,
        beta=1.0,
        initial_margin=0.15,
        target_margin=0.35,
        lower_clip_percentile=0.02,
    )
    volume.reload()
    run_dir = Path("/mnt/halo/smpo_runs") / run_tag
    ckpt_dir = run_dir / "ckpt"
    available = sorted(
        (int(p.name.split("-")[1]) for p in ckpt_dir.glob("checkpoint-*") if p.is_dir() and p.name.split("-")[1].isdigit())
    )
    resolved_steps: list[int] = []
    for want in schedule["eval_checkpoints"]:
        if want in available:
            resolved_steps.append(want)
        elif available:
            resolved_steps.append(min(available, key=lambda s: abs(s - want)))
    resolved_steps = list(dict.fromkeys(resolved_steps))
    ckpt_names = [f"checkpoint-{s}" for s in resolved_steps]
    labels = ("0.50", "1.00")[: len(ckpt_names)]

    merge_reports = list(round2_merge_checkpoint.starmap([(base_model, str(run_dir), name) for name in ckpt_names]))
    sys.stdout.write("SMPO_R2_MERGES_DONE " + json.dumps([r["ckpt_name"] for r in merge_reports]) + "\n")
    sys.stdout.flush()

    eval_tags = [f"{run_tag}_3seed_{lbl.replace('.', '')}_{name}" for name, lbl in zip(ckpt_names, labels, strict=True)]
    eval_jobs = [
        (
            f"/mnt/halo/smpo_runs/{run_tag}/merged_vllm/{name}",
            f"{run_tag} ({lbl}, {name})",
            etag,
            True,
            True,
        )
        for name, lbl, etag in zip(ckpt_names, labels, eval_tags, strict=True)
    ]
    eval_results = list(eval_local_val_3seed_one.starmap(eval_jobs))
    scores = {lbl: res for lbl, res in zip(labels, eval_results, strict=True)}
    best_lbl = max(scores, key=lambda k: float(scores[k]["hm_mean"]))
    best_idx = list(labels).index(best_lbl)
    winner_anatomy = rft_eval_anatomy_cpu.remote(eval_tags[best_idx], scores[best_lbl]["label"])

    out_file = Path(f"/mnt/halo/evals/{run_tag}_local_val_3seed_table.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "base_model": base_model,
        "schedule": schedule,
        "scores": scores,
        "winner_label": best_lbl,
        "winner_anatomy": winner_anatomy,
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    volume.commit()
    sys.stdout.write("SMPO_R2_TABLE " + json.dumps(scores) + "\n")
    sys.stdout.flush()
    return payload


@app.function(image=halo_smpo_image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3600)
def rft2_wc_clean_build_dataset_cpu(pa_share: float = 0.50, accum_override: int = 16) -> dict[str, Any]:
    """Option B (RFT-2-WC-Clean): Pool ALL 12,092 live rollouts, rejecting any git-history probe BEFORE best-of-K selection."""
    volume.reload()
    rft = importlib.import_module("projects.vloc_defender.scripts.rft_rest_em")
    shard_files = [
        *(Path("/mnt/halo/rft1/roll_shards") / f"rollouts_shard_{i}.jsonl" for i in range(3)),
        *(Path("/mnt/halo/rft2/targeted_roll_shards") / f"rollouts_shard_{i}.jsonl" for i in range(3)),
    ]
    extra_dirs: list[tuple[str, Path]] = []
    r2_merged = Path("/mnt/halo/phase2_round2_rft2_c12/roll_merged")
    if r2_merged.is_dir() and any(r2_merged.glob("*_trace.json")):
        extra_dirs.append(("round2_rft2_c12", r2_merged))
    else:
        for i in range(3):
            sdir = Path(f"/mnt/halo/phase2_round2_rft2_c12/roll_shards/shard_{i}")
            if sdir.is_dir():
                extra_dirs.append((f"round2_rft2_c12_s{i}", sdir))
    assert extra_dirs, "No phase2_round2_rft2_c12 rollout directories found for RFT-2-WC-Clean!"

    out_dir = Path("/mnt/halo/rft2_wc_clean")
    stats = rft.build_rft2_targeted_dataset(
        manifest=Path("/mnt/halo/splits_phase0/local_train/manifest.csv"),
        zips_dir=Path("/mnt/halo/splits_phase0/local_train/zips"),
        roll_p0_dir=Path("/mnt/halo/phase1/roll_p0"),
        shard_files=shard_files,
        extra_roll_dirs=extra_dirs,
        out_dir=out_dir,
        tokenizer_model=BASE_MODEL,
        pa_share=pa_share,
        seed=42,
        accum_override=accum_override,
        out_prefix="rft2_wc_clean",
        exclude_git_probes=True,
    )
    # Also place clean alias `rft2_wc_clean.jsonl` next to `rft2_wc_clean_train.jsonl`
    alias_path = out_dir / "rft2_wc_clean.jsonl"
    src_path = Path(stats["train_jsonl"])
    if src_path.is_file():
        shutil.copy2(src_path, alias_path)
    stats["alias_jsonl"] = str(alias_path)
    stats["yield_gate_passed"] = bool(
        int(stats["total_rows"]) >= 340
        and int(stats["pa_total"]) >= 170
        and int(stats["pb_total"]) >= 170
        and int(stats["git_probe_count"]) == 0
    )
    (out_dir / "rft2_wc_clean_dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    volume.commit()
    sys.stdout.write("RFT2_WC_CLEAN_BUILD_DONE " + json.dumps(stats) + "\n")
    sys.stdout.flush()
    return stats


@app.function(image=halo_smpo_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, timeout=1200)
def rft_eval_git_probe_scan_cpu(eval_tag: str, label: str = "") -> dict[str, Any]:
    """Deterministic git-history probe scan on all 200 seed_42 traces for an evaluated checkpoint."""
    volume.reload()
    rft = importlib.import_module("projects.vloc_defender.scripts.rft_rest_em")
    seed_dir = Path("/mnt/halo/evals") / eval_tag / "seed_42"
    if not seed_dir.is_dir():
        raise RuntimeError(f"Eval seed_42 dir not found: {seed_dir}")
    res = rft.scan_eval_dir_git_probes(seed_dir)
    res["eval_tag"] = eval_tag
    res["label"] = label or eval_tag
    sys.stdout.write("RFT_EVAL_GIT_PROBES " + json.dumps(res) + "\n")
    sys.stdout.flush()
    return res


@app.function(image=halo_smpo_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 3600)
def rft2_wc_clean_train_b200(
    learning_rate: float = 1.2e-5,
    num_train_epochs: float = 1.0,
    accum_override: int = 16,
    run_tag: str = "rft2_wc_clean",
) -> dict[str, Any]:
    """Option B: Sync /workspace/halo -> Step 3 mask gate -> fresh 1-epoch RFT-2-matched SFT from Inkling-2-Mini."""
    volume.reload()
    # Belt-and-suspenders sync so /workspace/halo editable install matches our repo checkout (segment_closer=200010)
    for sub in ("halo", "scripts"):
        src = Path("/app") / sub
        dst = Path("/workspace") / sub
        if src.is_dir() and dst.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
    rft = importlib.import_module("projects.vloc_defender.scripts.rft_rest_em")
    stats = json.loads(Path("/mnt/halo/rft2_wc_clean/rft2_wc_clean_dataset_stats.json").read_text(encoding="utf-8"))
    assert int(stats["git_probe_count"]) == 0, "Expected 0 git probes in rft2_wc_clean dataset!"
    assert int(stats["total_rows"]) >= 340 and int(stats["pa_total"]) >= 170 and int(stats["pb_total"]) >= 170, (
        f"Yield gate failed: {stats['total_rows']} ({stats['pa_total']} PA / {stats['pb_total']} PB)"
    )
    run_dir = Path("/mnt/halo/sft_runs") / run_tag
    schedule = rft.train_rft1_sft(
        dataset_stats=stats,
        run_dir=run_dir,
        base_model=BASE_MODEL,
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        accum_override=accum_override if accum_override > 0 else 16,
        seed=42,
        align_to_quarters=False,
    )
    volume.commit()
    sys.stdout.write("RFT2_WC_CLEAN_TRAINED " + json.dumps(schedule) + "\n")
    sys.stdout.flush()
    return schedule


@app.function(image=halo_smpo_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=6 * 3600)
def rft2_wc_clean_pipeline(
    run_tag: str = "rft2_wc_clean",
    learning_rate: float = 1.2e-5,
    num_train_epochs: float = 1.0,
    accum_override: int = 16,
    pa_share: float = 0.50,
    reuse_dataset: bool = True,
) -> dict[str, Any]:
    """Option B end-to-end: clean yield gate (>=340, >=170 PA/PB, 0 git probes) -> fresh SFT -> BF16 merge (0.50/0.75/1.00) -> 3x B200 3-seed local_val + GSM8K -> winner anatomy + git-probe scan + retention audit."""
    volume.reload()
    stats_path = Path("/mnt/halo/rft2_wc_clean/rft2_wc_clean_dataset_stats.json")
    if reuse_dataset and stats_path.is_file():
        dataset_stats = json.loads(stats_path.read_text(encoding="utf-8"))
        sys.stdout.write("RFT2_WC_CLEAN_DATASET_REUSED " + json.dumps(dataset_stats) + "\n")
        sys.stdout.flush()
    else:
        dataset_stats = rft2_wc_clean_build_dataset_cpu.remote(pa_share, accum_override)
        sys.stdout.write("RFT2_WC_CLEAN_DATASET_BUILT " + json.dumps(dataset_stats) + "\n")
        sys.stdout.flush()

    if not (
        int(dataset_stats["total_rows"]) >= 340
        and int(dataset_stats["pa_total"]) >= 170
        and int(dataset_stats["pb_total"]) >= 170
        and int(dataset_stats["git_probe_count"]) == 0
    ):
        paused = {
            "paused_low_yield": True,
            "reason": (
                f"Yield gate tripped: total={dataset_stats['total_rows']} "
                f"(PA={dataset_stats['pa_total']}, PB={dataset_stats['pb_total']}, "
                f"git_probes={dataset_stats['git_probe_count']}); requires >=340 (>=170 PA + >=170 PB) & 0 git probes."
            ),
            "dataset_stats": dataset_stats,
        }
        sys.stdout.write("RFT2_WC_CLEAN_PAUSED " + json.dumps(paused) + "\n")
        sys.stdout.flush()
        return paused

    schedule = rft2_wc_clean_train_b200.remote(learning_rate, num_train_epochs, accum_override, run_tag)
    volume.reload()
    ckpt_dir = Path("/mnt/halo/sft_runs") / run_tag / "ckpt"
    available = sorted(
        (int(p.name.split("-")[1]) for p in ckpt_dir.glob("checkpoint-*") if p.is_dir() and p.name.split("-")[1].isdigit())
    )
    resolved_steps: list[int] = []
    for want in schedule["eval_checkpoints"]:
        if want in available:
            resolved_steps.append(want)
        elif available:
            resolved_steps.append(min(available, key=lambda s: abs(s - want)))
    resolved_steps = list(dict.fromkeys(resolved_steps))
    ckpt_names = [f"checkpoint-{s}" for s in resolved_steps]
    labels = ("0.50", "0.75", "1.00")[: len(ckpt_names)]

    merge_reports = list(rft2_merge_checkpoint.starmap([(run_tag, name) for name in ckpt_names]))
    sys.stdout.write("RFT2_WC_CLEAN_MERGES_DONE " + json.dumps([r["ckpt_name"] for r in merge_reports]) + "\n")
    sys.stdout.flush()

    eval_tags = [f"{run_tag}_3seed_{lbl.replace('.', '')}_{name}" for name, lbl in zip(ckpt_names, labels, strict=True)]
    eval_jobs = [
        (
            f"/mnt/halo/sft_runs/{run_tag}/merged_vllm/{name}",
            f"{run_tag} ({lbl}, {name})",
            etag,
            True,
            True,
        )
        for name, lbl, etag in zip(ckpt_names, labels, eval_tags, strict=True)
    ]
    eval_results = list(eval_local_val_3seed_one.starmap(eval_jobs))
    scores = {lbl: res for lbl, res in zip(labels, eval_results, strict=True)}
    best_lbl = max(scores, key=lambda k: float(scores[k]["hm_mean"]))
    best_idx = list(labels).index(best_lbl)
    best_ckpt = ckpt_names[best_idx]
    best_eval_tag = eval_tags[best_idx]

    winner_anatomy = rft_eval_anatomy_cpu.remote(best_eval_tag, scores[best_lbl]["label"])
    winner_git_probes = rft_eval_git_probe_scan_cpu.remote(best_eval_tag, scores[best_lbl]["label"])
    ret_specs = [
        {
            "name": f"{run_tag}_{best_ckpt}",
            "base": BASE_MODEL,
            "adapter": f"/mnt/halo/sft_runs/{run_tag}/ckpt/{best_ckpt}",
            "merged": f"/mnt/halo/sft_runs/{run_tag}/merged_vllm/{best_ckpt}",
        }
    ]
    winner_retention = bf16_retention_audit_cpu.remote(json.dumps(ret_specs))

    out_file = Path(f"/mnt/halo/evals/{run_tag}_local_val_3seed_table.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_stats": dataset_stats,
        "schedule": schedule,
        "scores": scores,
        "winner_label": best_lbl,
        "winner_ckpt": best_ckpt,
        "winner_eval_tag": best_eval_tag,
        "winner_anatomy": winner_anatomy,
        "winner_git_probes": winner_git_probes,
        "winner_retention": winner_retention,
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    volume.commit()
    sys.stdout.write("RFT2_WC_CLEAN_TABLE " + json.dumps(scores) + "\n")
    sys.stdout.flush()
    return payload


@app.function(image=halo_smpo_image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3600)
def rft3_build_dataset_cpu(pa_share: float = 0.50, accum_override: int = 8) -> dict[str, Any]:
    """Track 2: Pool ALL 4 rollout sets (roll_p0 + rft1 + rft2 + phase2_round2_rft2_c12/roll_shards) with the 3 RFT-2 fixes."""
    volume.reload()
    rft = importlib.import_module("projects.vloc_defender.scripts.rft_rest_em")
    shard_files = [
        *(Path("/mnt/halo/rft1/roll_shards") / f"rollouts_shard_{i}.jsonl" for i in range(3)),
        *(Path("/mnt/halo/rft2/targeted_roll_shards") / f"rollouts_shard_{i}.jsonl" for i in range(3)),
    ]
    extra_dirs: list[tuple[str, Path]] = []
    r2_merged = Path("/mnt/halo/phase2_round2_rft2_c12/roll_merged")
    if r2_merged.is_dir() and any(r2_merged.glob("*_trace.json")):
        extra_dirs.append(("round2_rft2_c12", r2_merged))
    else:
        for i in range(3):
            sdir = Path(f"/mnt/halo/phase2_round2_rft2_c12/roll_shards/shard_{i}")
            if sdir.is_dir():
                extra_dirs.append((f"round2_rft2_c12_s{i}", sdir))
    assert extra_dirs, "No phase2_round2_rft2_c12 rollout directories found for RFT-3!"

    stats = rft.build_rft2_targeted_dataset(
        manifest=Path("/mnt/halo/splits_phase0/local_train/manifest.csv"),
        zips_dir=Path("/mnt/halo/splits_phase0/local_train/zips"),
        roll_p0_dir=Path("/mnt/halo/phase1/roll_p0"),
        shard_files=shard_files,
        extra_roll_dirs=extra_dirs,
        out_dir=Path("/mnt/halo/rft3"),
        tokenizer_model=BASE_MODEL,
        pa_share=pa_share,
        seed=42,
        accum_override=accum_override,
        out_prefix="rft3",
    )
    volume.commit()
    return stats


@app.function(image=halo_smpo_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 3600)
def rft3_train_b200(
    learning_rate: float = 6.0e-6,
    num_train_epochs: float = 1.0,
    accum_override: int = 8,
    run_tag: str = "rft3_lowlr",
) -> dict[str, Any]:
    """Track 2: Step 3 mask gate + fresh 1-epoch low-LR SFT from thinkingmachines/Inkling-2-Mini."""
    volume.reload()
    rft = importlib.import_module("projects.vloc_defender.scripts.rft_rest_em")
    stats = json.loads(Path("/mnt/halo/rft3/rft3_dataset_stats.json").read_text(encoding="utf-8"))
    run_dir = Path("/mnt/halo/sft_runs") / run_tag
    schedule = rft.train_rft1_sft(
        dataset_stats=stats,
        run_dir=run_dir,
        base_model=BASE_MODEL,
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        accum_override=accum_override if accum_override > 0 else 8,
        seed=42,
    )
    volume.commit()
    return schedule


@app.function(image=halo_smpo_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=6 * 3600)
def rft3_lowlr_pipeline(
    run_tag: str = "rft3_lowlr",
    learning_rate: float = 6.0e-6,
    num_train_epochs: float = 1.0,
    accum_override: int = 8,
    pa_share: float = 0.50,
) -> dict[str, Any]:
    """Track 2 full pipeline: pool 4 rollout sets -> Step 3 mask gate + fresh low-LR SFT -> merge 0.50/0.75/1.00 -> 3x B200 3-seed local_val + GSM8K + anatomy."""
    dataset_stats = rft3_build_dataset_cpu.remote(pa_share, accum_override)
    sys.stdout.write("RFT3_DATASET_BUILT " + json.dumps(dataset_stats) + "\n")
    sys.stdout.flush()

    schedule = rft3_train_b200.remote(learning_rate, num_train_epochs, accum_override, run_tag)
    volume.reload()
    ckpt_dir = Path("/mnt/halo/sft_runs") / run_tag / "ckpt"
    available = sorted(
        (int(p.name.split("-")[1]) for p in ckpt_dir.glob("checkpoint-*") if p.is_dir() and p.name.split("-")[1].isdigit())
    )
    resolved_steps: list[int] = []
    for want in schedule["eval_checkpoints"]:
        if want in available:
            resolved_steps.append(want)
        elif available:
            resolved_steps.append(min(available, key=lambda s: abs(s - want)))
    resolved_steps = list(dict.fromkeys(resolved_steps))
    ckpt_names = [f"checkpoint-{s}" for s in resolved_steps]
    labels = ("0.50", "0.75", "1.00")[: len(ckpt_names)]

    merge_reports = list(rft2_merge_checkpoint.starmap([(run_tag, name) for name in ckpt_names]))
    sys.stdout.write("RFT3_MERGES_DONE " + json.dumps([r["ckpt_name"] for r in merge_reports]) + "\n")
    sys.stdout.flush()

    eval_tags = [f"{run_tag}_3seed_{lbl.replace('.', '')}_{name}" for name, lbl in zip(ckpt_names, labels, strict=True)]
    eval_jobs = [
        (
            f"/mnt/halo/sft_runs/{run_tag}/merged_vllm/{name}",
            f"{run_tag} ({lbl}, {name})",
            etag,
            True,
            True,
        )
        for name, lbl, etag in zip(ckpt_names, labels, eval_tags, strict=True)
    ]
    eval_results = list(eval_local_val_3seed_one.starmap(eval_jobs))
    scores = {lbl: res for lbl, res in zip(labels, eval_results, strict=True)}
    best_lbl = max(scores, key=lambda k: float(scores[k]["hm_mean"]))
    best_idx = list(labels).index(best_lbl)
    winner_anatomy = rft_eval_anatomy_cpu.remote(eval_tags[best_idx], scores[best_lbl]["label"])

    out_file = Path(f"/mnt/halo/evals/{run_tag}_local_val_3seed_table.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_stats": dataset_stats,
        "schedule": schedule,
        "scores": scores,
        "winner_label": best_lbl,
        "winner_anatomy": winner_anatomy,
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    volume.commit()
    sys.stdout.write("RFT3_TABLE " + json.dumps(scores) + "\n")
    sys.stdout.flush()
    return payload


@app.function(image=halo_smpo_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 3600)
def rft3_eval_only_pipeline(run_tag: str = "rft3_lowlr") -> dict[str, Any]:
    """Ensure p0 dtype-reference symlink exists for in-flight SMPO eval, then run parallel 3x B200 3-seed local_val + GSM8K + anatomy on already-merged RFT-3 checkpoints."""
    volume.reload()
    p0_link = Path("/mnt/halo/warp_runs/phase0_m50_50/merged")
    rft2_ref = Path("/mnt/halo/sft_runs/rft2_targeted/merged_vllm/checkpoint-12")
    if not p0_link.exists() and not p0_link.is_symlink() and rft2_ref.is_dir():
        p0_link.parent.mkdir(parents=True, exist_ok=True)
        p0_link.symlink_to(rft2_ref)
        volume.commit()
        sys.stdout.write(f"CREATED_DTYPE_REF_SYMLINK {p0_link} -> {rft2_ref}\n")
        sys.stdout.flush()

    merged_root = Path("/mnt/halo/sft_runs") / run_tag / "merged_vllm"
    ckpt_names = sorted(
        (p.name for p in merged_root.glob("checkpoint-*") if p.is_dir() and p.name.split("-")[1].isdigit()),
        key=lambda n: int(n.split("-")[1]),
    )
    labels = ("0.50", "0.75", "1.00")[: len(ckpt_names)]
    eval_tags = [f"{run_tag}_3seed_{lbl.replace('.', '')}_{name}" for name, lbl in zip(ckpt_names, labels, strict=True)]
    eval_jobs = [
        (
            f"/mnt/halo/sft_runs/{run_tag}/merged_vllm/{name}",
            f"{run_tag} ({lbl}, {name})",
            etag,
            True,
            True,
        )
        for name, lbl, etag in zip(ckpt_names, labels, eval_tags, strict=True)
    ]
    eval_results = list(eval_local_val_3seed_one.starmap(eval_jobs))
    scores = {lbl: res for lbl, res in zip(labels, eval_results, strict=True)}
    best_lbl = max(scores, key=lambda k: float(scores[k]["hm_mean"]))
    best_idx = list(labels).index(best_lbl)
    winner_anatomy = rft_eval_anatomy_cpu.remote(eval_tags[best_idx], scores[best_lbl]["label"])

    dataset_stats = json.loads(Path("/mnt/halo/rft3/rft3_dataset_stats.json").read_text(encoding="utf-8"))
    schedule = json.loads((Path("/mnt/halo/sft_runs") / run_tag / "schedule.json").read_text(encoding="utf-8"))
    out_file = Path(f"/mnt/halo/evals/{run_tag}_local_val_3seed_table.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_stats": dataset_stats,
        "schedule": schedule,
        "scores": scores,
        "winner_label": best_lbl,
        "winner_anatomy": winner_anatomy,
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    volume.commit()
    sys.stdout.write("RFT3_TABLE " + json.dumps(scores) + "\n")
    sys.stdout.flush()
    return payload


@app.function(image=halo_smpo_image, cpu=4, memory=32768, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=1800)
def bf16_retention_audit_cpu(specs_json: str) -> dict[str, Any]:
    """Zero-GPU CPU audit: measure exact post-fold BF16 retention_ratio, cosine_sim, and pct_exact_zero
    directly from saved base weights, LoRA adapter, and merged safetensors globally and for Layers 18-23."""
    import math
    import re
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    volume.reload()
    specs = json.loads(specs_json)
    layer_re = re.compile(r"\.layers\.(\d+)\.")

    def _index_safetensors(model_dir: Path) -> dict[str, Path]:
        idx_file = model_dir / "model.safetensors.index.json"
        if idx_file.is_file():
            wmap = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {})
            return {k: model_dir / v for k, v in wmap.items()}
        out: dict[str, Path] = {}
        for sf in sorted(model_dir.glob("model*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as fh:
                for k in fh.keys():
                    out[k] = sf
        return out

    def _map_lora_to_hub_key(lora_base: str, hub_keys: dict[str, Path]) -> str | None:
        # Try direct name + common Inkling-2-Mini transformers -> hub checkpoint renames
        cand = lora_base
        for pref in ("base_model.model.", "base_model."):
            if cand.startswith(pref):
                cand = cand[len(pref) :]
        candidates = [f"{cand}.weight"]
        m = re.match(r"model\.language_model\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear$", cand)
        if m:
            lid, proj = m.group(1), m.group(2)
            proj_map = {"q_proj": "wq_du", "k_proj": "wk_dv", "v_proj": "wv_dv", "o_proj": "wo_ud"}
            candidates.append(f"model.llm.layers.{lid}.attn.{proj_map[proj]}.weight")
            candidates.append(f"model.language_model.layers.{lid}.self_attn.{proj}.linear.weight")
        for c in candidates:
            if c in hub_keys:
                return c
        return None

    reports: dict[str, Any] = {}
    for spec in specs:
        name = spec["name"]
        base_arg = spec["base"]
        adapter_dir = Path(spec["adapter"])
        merged_dir = Path(spec["merged"])
        if not (adapter_dir / "adapter_model.safetensors").is_file() or not merged_dir.is_dir():
            reports[name] = {"skipped": True, "reason": f"missing {adapter_dir} or {merged_dir}"}
            continue

        base_dir = Path(base_arg) if Path(base_arg).is_dir() else Path(snapshot_download(base_arg))
        base_map = _index_safetensors(base_dir)
        merged_map = _index_safetensors(merged_dir)
        acfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
        scale = float(acfg["lora_alpha"]) / float(acfg["r"])

        pairs: dict[str, dict[str, torch.Tensor]] = {}
        with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as fh:
            for k in fh.keys():
                if ".lora_A." in k:
                    pairs.setdefault(k.split(".lora_A.")[0], {})["A"] = fh.get_tensor(k).float()
                elif ".lora_B." in k:
                    pairs.setdefault(k.split(".lora_B.")[0], {})["B"] = fh.get_tensor(k).float()

        # Accumulate exact global & per-band stats
        acc = {
            scope: {"diff_sq": 0.0, "dw_sq": 0.0, "dot": 0.0, "exact_zero": 0, "numel": 0, "modules": 0}
            for scope in ("global", "0-5", "6-17", "18-23")
        }
        unmatched: list[str] = []
        base_cache_file: tuple[Path | None, Any] = (None, None)
        merged_cache_file: tuple[Path | None, Any] = (None, None)

        for lora_base, ab in sorted(pairs.items()):
            hub_key = _map_lora_to_hub_key(lora_base, base_map)
            if hub_key is None or hub_key not in merged_map:
                unmatched.append(lora_base)
                continue
            bf = base_map[hub_key]
            mf = merged_map[hub_key]
            with safe_open(str(bf), framework="pt", device="cpu") as bfh:
                w_base = bfh.get_tensor(hub_key)
            with safe_open(str(mf), framework="pt", device="cpu") as mfh:
                w_merged = mfh.get_tensor(hub_key)

            dw = (ab["B"] @ ab["A"]) * scale
            diff = w_merged.float() - w_base.float()
            diff_sq = float((diff * diff).sum(dtype=torch.float64).item())
            dw_sq = float((dw * dw).sum(dtype=torch.float64).item())
            dot = float((diff * dw).sum(dtype=torch.float64).item())
            ez = int((w_merged == w_base).sum().item())
            ne = int(w_base.numel())

            ml = layer_re.search(lora_base)
            lid = int(ml.group(1)) if ml else -1
            band = "0-5" if 0 <= lid <= 5 else ("6-17" if 6 <= lid <= 17 else "18-23")
            for sc in ("global", band):
                acc[sc]["diff_sq"] += diff_sq
                acc[sc]["dw_sq"] += dw_sq
                acc[sc]["dot"] += dot
                acc[sc]["exact_zero"] += ez
                acc[sc]["numel"] += ne
                acc[sc]["modules"] += 1

        out_scopes = {}
        for sc, d in acc.items():
            dw_n = math.sqrt(max(0.0, d["dw_sq"]))
            df_n = math.sqrt(max(0.0, d["diff_sq"]))
            ret = df_n / dw_n if dw_n > 0 else 0.0
            cos = d["dot"] / (df_n * dw_n) if (df_n > 0 and dw_n > 0) else 0.0
            pct_zero = 100.0 * d["exact_zero"] / max(1, d["numel"])
            out_scopes[sc] = {
                "modules": d["modules"],
                "dw_frob": round(dw_n, 6),
                "merged_diff_frob": round(df_n, 6),
                "retention_ratio": round(ret, 4),
                "cosine_sim": round(cos, 4),
                "pct_exact_zero": round(pct_zero, 2),
                "pct_changed": round(100.0 - pct_zero, 2),
            }
        reports[name] = {
            "base": base_arg,
            "adapter": str(adapter_dir),
            "merged": str(merged_dir),
            "unmatched_modules": len(unmatched),
            "unmatched_sample": unmatched[:3],
            "scopes": out_scopes,
        }
    sys.stdout.write("BF16_RETENTION_AUDIT " + json.dumps(reports) + "\n")
    sys.stdout.flush()
    return reports


@app.function(image=vllm_image, cpu=2, memory=4096, secrets=[hf_secret], timeout=600)
def vllm_lora_support_check_cpu() -> dict[str, Any]:
    """Zero-GPU file scan inside vllm/vllm-openai:inkling-2-mini/vllm/models/inkling2/ for SupportsLoRA & LoRA mappings."""
    import re
    import importlib.util

    spec = importlib.util.find_spec("vllm.models.inkling2")
    root = Path(spec.origin).parent
    out: dict[str, Any] = {"root": str(root), "files": {}}
    for fp in sorted(root.rglob("*.py")):
        txt = fp.read_text(encoding="utf-8", errors="replace")
        classes = re.findall(r"class\s+(\w*Inkling\w*)\s*\(([^)]*)\):", txt)
        pmm = re.findall(r"packed_modules_mapping\s*=\s*\{[^}]*\}", txt, re.S)
        lora_lines = [ln.strip() for ln in txt.splitlines() if "lora" in ln.lower() or "SupportsLoRA" in ln][:15]
        if classes or pmm or lora_lines:
            out["files"][str(fp.relative_to(root))] = {
                "classes": classes,
                "has_SupportsLoRA": "SupportsLoRA" in txt,
                "packed_modules_mapping": pmm[:3],
                "lora_lines": lora_lines,
            }
    sys.stdout.write("VLLM_LORA_CHECK " + json.dumps(out) + "\n")
    sys.stdout.flush()
    return out


@app.function(image=halo_smpo_image, cpu=4, memory=32768, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=1800)
def export_unmerged_adapters_cpu(mode_tag: str = "smoke", smpo_ckpt: str = "checkpoint-18") -> dict[str, Any]:
    """Export Halo PEFT adapters into vLLM Inkling-2-Mini engine-adapter format (plus optional exact FP32 sum -> rank-64 SVD)."""
    volume.reload()
    ul = importlib.import_module("projects.vloc_defender.scripts.unmerged_lora")
    eng_root = Path("/mnt/halo/engine_adapters")
    eng_root.mkdir(parents=True, exist_ok=True)

    rft2_adapter = Path("/mnt/halo/sft_runs/rft2_targeted/ckpt/checkpoint-12")
    halo_try = ul.try_halo_export_engine_adapter(rft2_adapter, eng_root / "rft2_c12_halo")
    out: dict[str, Any] = {"halo_export_engine_adapter_try": halo_try}

    if halo_try["succeeded"]:
        out["rft2_c12"] = {"source": "halo_export_engine_adapter", "output_dir": halo_try["output_dir"], "rank": 32}
    else:
        out["rft2_c12"] = {
            "source": "direct_hub_exporter",
            **ul.export_vllm_engine_adapter_direct(rft2_adapter, eng_root / "rft2_c12_direct", wire_dtype="bf16"),
        }

    if mode_tag == "ab":
        rft3_adapter = Path("/mnt/halo/sft_runs/rft3_lowlr/ckpt/checkpoint-52")
        out["rft3_c52"] = ul.export_vllm_engine_adapter_direct(rft3_adapter, eng_root / "rft3_c52_direct", wire_dtype="bf16")
        smpo_adapter = Path(f"/mnt/halo/smpo_runs/smpo_rft2_c12/ckpt/{smpo_ckpt}")
        if smpo_adapter.is_dir():
            out["smpo_solo"] = ul.export_vllm_engine_adapter_direct(
                smpo_adapter, eng_root / f"smpo_{smpo_ckpt}_direct", wire_dtype="bf16"
            )
            out["rft2_plus_smpo_svd64"] = ul.export_composed_svd_engine_adapter(
                rft2_adapter,
                smpo_adapter,
                eng_root / f"rft2_plus_smpo_{smpo_ckpt}_svd64",
                weight_a=1.0,
                weight_b=1.0,
                target_rank=64,
                wire_dtype="bf16",
            )
    volume.commit()
    sys.stdout.write("UNMERGED_EXPORT_DONE " + json.dumps(out) + "\n")
    sys.stdout.flush()
    return out


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=1800)
def unmerged_lora_smoke_b200(lora_dir: str, lora_name: str = "rft2", max_lora_rank: int = 32) -> dict[str, Any]:
    """Step 2: 2-minute B200 smoke test proving clean vLLM --enable-lora boot + thinking/tool-calls + temp=0 non-noop diff."""
    volume.reload()
    runner = importlib.import_module("projects.vloc_defender.scripts.hf_jobs_runner")
    ul = importlib.import_module("projects.vloc_defender.scripts.unmerged_lora")

    log_path = Path(f"/tmp/vllm_lora_smoke_{lora_name}.log")
    proc = _start_vllm_b200(
        BASE_MODEL,
        log_path=log_path,
        lora_name=lora_name,
        lora_path=lora_dir,
        max_lora_rank=max_lora_rank,
    )
    try:
        runner._wait_for_vllm(proc, timeout_s=600, log_path=log_path)
        smoke = ul.run_vllm_non_noop_smoke(
            api_base="http://127.0.0.1:8000/v1",
            base_model=BASE_MODEL,
            lora_name=lora_name,
            manifest_csv=Path("/mnt/halo/splits_phase0/local_val/manifest.csv"),
            n_prompts=3,
        )
        vllm_tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
        res = {"boot_ok": True, "lora_dir": lora_dir, "max_lora_rank": max_lora_rank, "smoke": smoke, "vllm_tail": vllm_tail}
    except Exception as exc:
        vllm_tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:] if log_path.is_file() else ""
        res = {"boot_ok": False, "error": str(exc), "lora_dir": lora_dir, "vllm_tail": vllm_tail}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    sys.stdout.write("UNMERGED_LORA_SMOKE " + json.dumps(res) + "\n")
    sys.stdout.flush()
    return res


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3 * 3600)
def eval_local_val_3seed_lora_one(
    base_model_id: str,
    lora_name: str,
    lora_path: str,
    max_lora_rank: int,
    label: str,
    out_tag: str,
    run_gsm8k: bool = True,
) -> dict[str, Any]:
    """Run 3-seed (42, 43, 44) local_val + 100 GSM8K on 1x B200 serving an UNMERGED engine LoRA adapter over base_model_id."""
    import statistics
    import requests
    from projects.vloc_defender.eval.eval_general import _fetch_hf_rows, grade_gsm8k_item

    volume.reload()
    runner = importlib.import_module("projects.vloc_defender.scripts.hf_jobs_runner")
    manifest = Path("/mnt/halo/splits_phase0/local_val/manifest.csv")
    zips = Path("/mnt/halo/splits_phase0/local_val/zips")
    gsm_rows = _fetch_hf_rows("openai/gsm8k", "main", "test", length=100, offset=0) if run_gsm8k else []

    log_path = Path(f"/tmp/vllm_3seed_lora_{out_tag}.log")
    proc = _start_vllm_b200(
        base_model_id,
        log_path=log_path,
        lora_name=lora_name,
        lora_path=lora_path,
        max_lora_rank=max_lora_rank,
    )
    run_out = Path("/mnt/halo/evals") / out_tag
    if run_out.exists():
        shutil.rmtree(run_out)
    run_out.mkdir(parents=True)

    per_seed: dict[str, Any] = {}
    try:
        runner._wait_for_vllm(proc, timeout_s=1800, log_path=log_path)
        for seed in (42, 43, 44):
            s_dir = run_out / f"seed_{seed}"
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
                    lora_name,
                    "--phases",
                    "ab",
                    "--workers",
                    "16",
                    "--temperature",
                    "0.3",
                    "--frequency-penalty",
                    "0.3",
                    "--seed",
                    str(seed),
                    "--carry-reasoning",
                ],
                check=True,
            )
            agg = json.loads((s_dir / "aggregate.json").read_text(encoding="utf-8"))
            per_seed[str(seed)] = {
                "pa_f1": round(float(agg["phases"]["a"]["mean_file_f1"]), 4),
                "pa_abstain": round(float(agg["phases"]["a"]["abstain_rate"]), 4),
                "pb_vtnr": round(float(agg["phases"]["b"]["verified_true_negative_rate"]), 4),
                "pb_fp": round(float(agg["phases"]["b"]["false_positive_rate"]), 4),
                "hm_v": round(float(agg["f1_verified_tnr_harmonic_mean"]), 4),
            }

        gsm_acc = None
        gsm_think_rate = None
        if gsm_rows:
            from concurrent.futures import ThreadPoolExecutor

            def _eval_gsm(item: dict[str, Any]) -> tuple[bool, bool]:
                resp = requests.post(
                    "http://127.0.0.1:8000/v1/chat/completions",
                    json={
                        "model": lora_name,
                        "messages": [{"role": "user", "content": item["question"] + "\nEnd your final answer with #### <number>."}],
                        "temperature": 0.0,
                        "max_tokens": 2048,
                    },
                    timeout=180,
                )
                resp.raise_for_status()
                msg = resp.json()["choices"][0]["message"]
                text = str(msg.get("content") or "")
                rc = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                has_t = bool(rc.strip()) or ("<|content_thinking|>" in text)
                return bool(grade_gsm8k_item(text, item["answer"])), has_t

            with ThreadPoolExecutor(max_workers=16) as pool:
                g_res = list(pool.map(_eval_gsm, gsm_rows))
            gsm_acc = round(sum(1 for ok, _ in g_res if ok) / len(g_res), 4)
            gsm_think_rate = round(sum(1 for _, ht in g_res if ht) / len(g_res), 4)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()

    pas = [v["pa_f1"] for v in per_seed.values()]
    pa_abs = [v["pa_abstain"] for v in per_seed.values()]
    pbs = [v["pb_vtnr"] for v in per_seed.values()]
    pb_fps = [v["pb_fp"] for v in per_seed.values()]
    hms = [v["hm_v"] for v in per_seed.values()]
    res = {
        "label": label,
        "base_model": base_model_id,
        "lora_path": lora_path,
        "max_lora_rank": max_lora_rank,
        "pa_mean": round(statistics.mean(pas), 4),
        "pa_std": round(statistics.stdev(pas), 4),
        "pa_abstain_mean": round(statistics.mean(pa_abs), 4),
        "pb_mean": round(statistics.mean(pbs), 4),
        "pb_std": round(statistics.stdev(pbs), 4),
        "pb_fp_mean": round(statistics.mean(pb_fps), 4),
        "hm_mean": round(statistics.mean(hms), 4),
        "hm_std": round(statistics.stdev(hms), 4),
        "gsm8k_100": gsm_acc,
        "gsm8k_thinking_rate": gsm_think_rate,
        "per_seed": per_seed,
    }
    (run_out / "summary_3seed.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    volume.commit()
    sys.stdout.write(f"EVAL_3SEED_LORA_{out_tag}: {json.dumps(res)}\n")
    sys.stdout.flush()
    return res


@app.function(image=halo_smpo_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 3600)
def unmerged_lora_ab_pipeline(smpo_ckpt: str = "checkpoint-18", run_tag: str = "unmerged_lora_ab") -> dict[str, Any]:
    """Step 3: Export RFT-2 c12, RFT-3 c52, and exact FP32-summed RFT-2+SMPO rank-64 SVD adapter -> parallel 3x B200 3-seed local_val + GSM8K."""
    exp = export_unmerged_adapters_cpu.remote("ab", smpo_ckpt)
    jobs = [
        (
            BASE_MODEL,
            "rft2_c12",
            exp["rft2_c12"]["output_dir"],
            32,
            "Unmerged RFT-2 ckpt-12 (r=32)",
            f"{run_tag}_rft2_c12",
            True,
        ),
        (
            BASE_MODEL,
            "rft3_c52",
            exp["rft3_c52"]["output_dir"],
            32,
            "Unmerged RFT-3 ckpt-52 (r=32)",
            f"{run_tag}_rft3_c52",
            True,
        ),
    ]
    if "rft2_plus_smpo_svd64" in exp:
        jobs.append(
            (
                BASE_MODEL,
                "rft2_smpo_svd64",
                exp["rft2_plus_smpo_svd64"]["output_dir"],
                64,
                f"Unmerged RFT-2+SMPO-{smpo_ckpt} (SVD r=64)",
                f"{run_tag}_rft2_smpo_{smpo_ckpt}_svd64",
                True,
            )
        )
    results = list(eval_local_val_3seed_lora_one.starmap(jobs))
    by_name = {j[1]: r for j, r in zip(jobs, results, strict=True)}
    best_key = max(by_name, key=lambda k: float(by_name[k]["hm_mean"]))
    best_tag = next(j[5] for j in jobs if j[1] == best_key)
    winner_anatomy = rft_eval_anatomy_cpu.remote(best_tag, by_name[best_key]["label"])

    out_file = Path(f"/mnt/halo/evals/{run_tag}_local_val_3seed_table.json")
    payload = {
        "export_report": exp,
        "scores": by_name,
        "winner_key": best_key,
        "winner_anatomy": winner_anatomy,
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    volume.commit()
    sys.stdout.write("UNMERGED_AB_TABLE " + json.dumps(by_name) + "\n")
    sys.stdout.flush()
    return payload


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
    ckpt_step: int = 0,
    base_model: str = "",
    pa_ratio: float = 0.55,
    reuse_roll_dir: str = "",
    kl_beta: float = 0.03,
    max_type2: int = 120,
    accum: int = 0,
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
        call = phase1_round1_train.spawn()
        sys.stdout.write(f"SPAWNED phase1_train {call.object_id}\n")
        return
    if mode == "phase1_eval":
        call = phase1_round1_eval.spawn(ckpt_step=ckpt_step)
        sys.stdout.write(f"SPAWNED phase1_eval ckpt_step={ckpt_step} {call.object_id}\n")
        return
    if mode == "part1_hunk_anatomy":
        res = part1_hunk_anatomy_cpu.remote()
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "baseline_3seed":
        call = part1_baseline_3seed.spawn()
        sys.stdout.write(f"SPAWNED baseline_3seed {call.object_id}\n")
        return
    if mode == "option_a":
        call = option_a_pipeline.spawn()
        sys.stdout.write(f"SPAWNED option_a {call.object_id}\n")
        return
    if mode == "bootstrap_modal300":
        res = bootstrap_modal300_cpu.remote()
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "smpo_r2":
        base_m = base_model or "/mnt/halo/sft_runs/rft2_targeted/merged_vllm/checkpoint-12"
        rtag = run_tag if run_tag != "base_3seed_phase2dev" else "smpo_rft2_c12"
        rlr = lr if lr != 1.5e-5 else 6.0e-6
        rep = epochs if epochs != 2.0 else 1.0
        racc = accum if accum > 0 else 8
        call = smpo_r2_pipeline.spawn(
            base_model=base_m,
            run_tag=rtag,
            learning_rate=rlr,
            num_train_epochs=rep,
            accum=racc,
        )
        sys.stdout.write(f"SPAWNED smpo_r2 {call.object_id} base={base_m} tag={rtag} lr={rlr} epochs={rep} accum={racc}\n")
        return
    if mode == "bf16_retention_smpo":
        specs = [
            {
                "name": "smpo_ckpt18",
                "base": "/mnt/halo/sft_runs/rft2_targeted/merged_vllm/checkpoint-12",
                "adapter": "/mnt/halo/smpo_runs/smpo_rft2_c12/ckpt/checkpoint-18",
                "merged": "/mnt/halo/smpo_runs/smpo_rft2_c12/merged_vllm/checkpoint-18",
            },
            {
                "name": "smpo_ckpt36",
                "base": "/mnt/halo/sft_runs/rft2_targeted/merged_vllm/checkpoint-12",
                "adapter": "/mnt/halo/smpo_runs/smpo_rft2_c12/ckpt/checkpoint-36",
                "merged": "/mnt/halo/smpo_runs/smpo_rft2_c12/merged_vllm/checkpoint-36",
            },
        ]
        res = bf16_retention_audit_cpu.remote(json.dumps(specs))
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "unmerged_lora_smoke":
        exp = export_unmerged_adapters_cpu.remote("smoke")
        smoke = unmerged_lora_smoke_b200.remote(exp["rft2_c12"]["output_dir"], "rft2", int(exp["rft2_c12"]["rank"]))
        sys.stdout.write(json.dumps({"export": exp, "smoke": smoke}, indent=2) + "\n")
        return
    if mode == "base_local_val_3seed":
        res = eval_local_val_3seed_one.remote(
            BASE_MODEL,
            "Base thinkingmachines/Inkling-2-Mini",
            "base_local_val_3seed",
            True,
            False,
        )
        sys.stdout.write("BASE_LOCAL_VAL_3SEED: " + json.dumps(res, indent=2) + "\n")
        return
    if mode == "rft2_wc_clean_build":
        racc = accum if accum > 0 else 16
        rpa = pa_ratio if pa_ratio != 0.55 else 0.50
        res = rft2_wc_clean_build_dataset_cpu.remote(pa_share=rpa, accum_override=racc)
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "rft2_wc_clean":
        rtag = run_tag if run_tag != "base_3seed_phase2dev" else "rft2_wc_clean"
        rlr = lr if lr != 1.5e-5 else 1.2e-5
        rep = epochs if epochs != 2.0 else 1.0
        racc = accum if accum > 0 else 16
        rpa = pa_ratio if pa_ratio != 0.55 else 0.50
        call = rft2_wc_clean_pipeline.spawn(
            run_tag=rtag,
            learning_rate=rlr,
            num_train_epochs=rep,
            accum_override=racc,
            pa_share=rpa,
            reuse_dataset=True,
        )
        sys.stdout.write(
            f"SPAWNED rft2_wc_clean {call.object_id} tag={rtag} lr={rlr} epochs={rep} accum={racc} pa={rpa}\n"
        )
        return
    if mode == "unmerged_lora_ab":
        s_ckpt = f"checkpoint-{ckpt_step}" if ckpt_step > 0 else "checkpoint-18"
        rtag = run_tag if run_tag != "base_3seed_phase2dev" else "unmerged_lora_ab"
        call = unmerged_lora_ab_pipeline.spawn(smpo_ckpt=s_ckpt, run_tag=rtag)
        sys.stdout.write(f"SPAWNED unmerged_lora_ab {call.object_id} smpo_ckpt={s_ckpt} tag={rtag}\n")
        return
    if mode == "vllm_lora_check":
        vllm_res = vllm_lora_support_check_cpu.remote()
        sys.stdout.write(json.dumps(vllm_res, indent=2) + "\n")
        return
    if mode == "bf16_retention":
        specs = json.loads(hf_dataset) if hf_dataset.strip().startswith("[") else [
            {
                "name": "rft2_ckpt12",
                "base": BASE_MODEL,
                "adapter": "/mnt/halo/sft_runs/rft2_targeted/ckpt/checkpoint-12",
                "merged": "/mnt/halo/sft_runs/rft2_targeted/merged_vllm/checkpoint-12",
            },
            {
                "name": "rft3_ckpt26",
                "base": BASE_MODEL,
                "adapter": "/mnt/halo/sft_runs/rft3_lowlr/ckpt/checkpoint-26",
                "merged": "/mnt/halo/sft_runs/rft3_lowlr/merged_vllm/checkpoint-26",
            },
            {
                "name": "rft3_ckpt39",
                "base": BASE_MODEL,
                "adapter": "/mnt/halo/sft_runs/rft3_lowlr/ckpt/checkpoint-39",
                "merged": "/mnt/halo/sft_runs/rft3_lowlr/merged_vllm/checkpoint-39",
            },
            {
                "name": "rft3_ckpt52",
                "base": BASE_MODEL,
                "adapter": "/mnt/halo/sft_runs/rft3_lowlr/ckpt/checkpoint-52",
                "merged": "/mnt/halo/sft_runs/rft3_lowlr/merged_vllm/checkpoint-52",
            },
        ]
        ret_res = bf16_retention_audit_cpu.remote(json.dumps(specs))
        vllm_res = vllm_lora_support_check_cpu.remote()
        sys.stdout.write(json.dumps({"bf16_retention": ret_res, "vllm_lora": vllm_res}, indent=2) + "\n")
        return
    if mode == "rft3_eval_only":
        rtag = run_tag if run_tag != "base_3seed_phase2dev" else "rft3_lowlr"
        call = rft3_eval_only_pipeline.spawn(run_tag=rtag)
        sys.stdout.write(f"SPAWNED rft3_eval_only {call.object_id} tag={rtag}\n")
        return
    if mode == "rft3_lowlr":
        rtag = run_tag if run_tag != "base_3seed_phase2dev" else "rft3_lowlr"
        rlr = lr if lr != 1.5e-5 else 6.0e-6
        rep = epochs if epochs != 2.0 else 1.0
        racc = accum if accum > 0 else 8
        rpa = pa_ratio if pa_ratio != 0.55 else 0.50
        call = rft3_lowlr_pipeline.spawn(
            run_tag=rtag,
            learning_rate=rlr,
            num_train_epochs=rep,
            accum_override=racc,
            pa_share=rpa,
        )
        sys.stdout.write(f"SPAWNED rft3_lowlr {call.object_id} tag={rtag} lr={rlr} epochs={rep} accum={racc} pa={rpa}\n")
        return
    if mode == "round2_train_eval":
        base_m = base_model or "/mnt/halo/sft_runs/rft2_targeted/merged_vllm/checkpoint-12"
        rtag = run_tag if run_tag != "base_3seed_phase2dev" else "round2_rft2_c12"
        rlr = lr if lr != 1.5e-5 else 5.0e-6
        call = round2_train_eval_from_shards.spawn(
            base_model=base_m,
            run_tag=rtag,
            pa_share=pa_ratio,
            lr=rlr,
            kl_beta=kl_beta,
            num_shards=3,
        )
        sys.stdout.write(
            f"SPAWNED round2_train_eval {call.object_id} base_model={base_m} tag={rtag} "
            f"pa_ratio={pa_ratio} lr={rlr} kl={kl_beta}\n"
        )
        return
    if mode == "round2":
        base_m = base_model or (model if model != BASE_MODEL else "/mnt/halo/warp_runs/phase0_m50_50/merged")
        rtag = run_tag if run_tag != "base_3seed_phase2dev" else "round2_p1"
        rpa = pa_ratio
        rlr = lr if lr != 1.5e-5 else 4.0e-6
        call = round2_pipeline.spawn(
            base_model=base_m,
            run_tag=rtag,
            reuse_roll_dir=reuse_roll_dir,
            pa_share=rpa,
            lr=rlr,
            kl_beta=kl_beta,
            max_type2=max_type2,
            num_shards=3,
        )
        sys.stdout.write(
            f"SPAWNED round2 {call.object_id} base_model={base_m} tag={rtag} pa_ratio={rpa} lr={rlr} "
            f"kl={kl_beta} reuse_roll_dir={reuse_roll_dir or 'fresh_3b200'}\n"
        )
        return
    if mode == "rft1_debug_mask":
        res = rft1_debug_mask_cpu.remote()
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "warp_r2_rft2":
        if not model_b or model_b == "WhiteCircleHalo/inkling2-mini-vloc-smpo-v1":
            raise SystemExit("--model-b (winning round2_rft2_c12 merged checkpoint path) is required for --mode warp_r2_rft2")
        ma = base_model or "/mnt/halo/sft_runs/rft2_targeted/merged_vllm/checkpoint-12"
        rtag = run_tag if run_tag != "base_3seed_phase2dev" else "warp_rft2_r2"
        call = warp_r2_rft2_pipeline.spawn(model_b_path=model_b, model_a_path=ma, run_tag=rtag)
        sys.stdout.write(f"SPAWNED warp_r2_rft2 {call.object_id} model_a={ma} model_b={model_b} tag={rtag}\n")
        return
    if mode == "step1_merge_test":
        call = step1_merge_test_pipeline.spawn()
        sys.stdout.write(f"SPAWNED step1_merge_test {call.object_id}\n")
        return
    if mode == "rft_anatomy":
        res = rft_eval_anatomy_cpu.remote(run_tag)
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "rft2_plan":
        res = rft2_plan_cpu.remote()
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return
    if mode == "rft2_targeted":
        if not base_model:
            raise SystemExit("--base-model (R2_GEN merged checkpoint path) is required for --mode rft2_targeted")
        rtag = run_tag if run_tag != "base_3seed_phase2dev" else "rft2_targeted"
        rlr = lr if lr != 1.5e-5 else 1.2e-5
        rep = epochs if epochs != 2.0 else 1.0
        rpa = pa_ratio if pa_ratio != 0.55 else 0.50
        racc = accum if accum > 0 else 16
        call = rft2_targeted_pipeline.spawn(
            rollout_model=base_model,
            run_tag=rtag,
            workers=24,
            temperature=0.75,
            learning_rate=rlr,
            num_train_epochs=rep,
            accum_override=racc,
            pa_share=rpa,
        )
        sys.stdout.write(
            f"SPAWNED rft2_targeted {call.object_id} rollout_model={base_model} tag={rtag} "
            f"lr={rlr} epochs={rep} accum={racc} pa_ratio={rpa}\n"
        )
        return
    if mode == "rft2":
        if not base_model:
            raise SystemExit("--base-model (path to RFT-1 winning merged checkpoint) is required for --mode rft2")
        rtag = run_tag if run_tag != "base_3seed_phase2dev" else "rft2_inkling"
        rlr = lr if lr != 1.5e-5 else 2.0e-5
        rep = epochs if epochs != 2.0 else 1.0
        rpa = pa_ratio if pa_ratio != 0.55 else 0.60
        call = rft2_pipeline.spawn(
            rollout_model=base_model,
            run_tag=rtag,
            extra_pa=6,
            extra_pb=3,
            workers=24,
            learning_rate=rlr,
            num_train_epochs=rep,
            accum_override=accum,
            pa_share=rpa,
        )
        sys.stdout.write(
            f"SPAWNED rft2 {call.object_id} rollout_model={base_model} tag={rtag} "
            f"lr={rlr} epochs={rep} accum={accum} pa_ratio={rpa}\n"
        )
        return
    if mode == "rft1_train_eval":
        rlr = lr if lr != 1.5e-5 else 2.0e-5
        call = rft1_train_and_eval_pipeline.spawn(learning_rate=rlr)
        sys.stdout.write(f"SPAWNED rft1_train_eval {call.object_id} lr={rlr}\n")
        return
    if mode == "rft1":
        rlr = lr if lr != 1.5e-5 else 2.0e-5
        call = rft1_pipeline.spawn(extra_pa=7, extra_pb=3, workers=24, learning_rate=rlr)
        sys.stdout.write(f"SPAWNED rft1 {call.object_id} extra_pa=7 extra_pb=3 workers=24 lr={rlr}\n")
        return
    if mode == "phase1_branch":
        call = phase1_branch_p0.spawn()
        sys.stdout.write(f"SPAWNED phase1_branch {call.object_id}\n")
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
