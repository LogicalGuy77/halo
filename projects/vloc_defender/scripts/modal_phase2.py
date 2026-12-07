import csv
import hashlib
import importlib
import json
import os
import shutil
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


teacher_vllm_image = (
    modal.Image.from_registry("vllm/vllm-openai:latest")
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


def _teacher_vllm_cmd(model_path: str, tool_call_parser: str = "", reasoning_parser: str = "") -> list[str]:
    lower = model_path.lower()
    if not tool_call_parser:
        tool_call_parser = "glm47" if "glm" in lower else "qwen3_coder"
    if not reasoning_parser:
        reasoning_parser = "glm45" if "glm" in lower else "qwen3"
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--max-model-len",
        "32768",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        tool_call_parser,
        "--reasoning-parser",
        reasoning_parser,
        "--trust-remote-code",
    ]
    if "qwen3.8" in lower or "qwen3.5" in lower:
        cmd.append("--language-model-only")
    return cmd


@app.function(
    image=teacher_vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 3600
)
def run_modal_teacher_sft(
    model_path: str = "Qwen/Qwen3.8-27B-FP8",
    dataset_repo: str = DATASET_REPO,
    tasks_jsonl_text: str = "",
    run_tag: str = "qwen38_zp",
    tool_call_parser: str = "",
    reasoning_parser: str = "",
    max_attempts: int = 4,
    max_terminal_calls: int = 15,
    max_kept_calls: int = 15,
    max_chars: int = 1200,
    max_total_tokens: int = 12288,
    workers: int = 24,
    seed: int = 42,
) -> dict:
    train_dir, manifest_sha = _ensure_split_dataset("phase2_train", dataset_repo)
    hard_path = Path(f"/tmp/hard_tasks_{run_tag}.jsonl")
    hard_path.write_text(tasks_jsonl_text, encoding="utf-8")
    out_dir = Path(f"/mnt/halo/modal_teacher_{manifest_sha}_{run_tag}")
    out_dir.mkdir(parents=True, exist_ok=True)

    modal_probe = importlib.import_module("projects.vloc_defender.scripts.modal_probe")
    log_path = f"/tmp/vllm_teacher_{run_tag}.log"
    cmd = _teacher_vllm_cmd(model_path, tool_call_parser=tool_call_parser, reasoning_parser=reasoning_parser)
    with open(log_path, "w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    try:
        modal_probe._wait_for_vllm(proc, timeout_s=900, log_path=log_path)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "projects.vloc_defender.data_pipeline.generate_trajectories",
                "--hard-tasks-jsonl",
                str(hard_path),
                "--manifest",
                str(train_dir / "manifest.csv"),
                "--zips-dir",
                str(train_dir / "zips"),
                "--output-dir",
                str(out_dir),
                "--teacher-api-base",
                "http://127.0.0.1:8000/v1",
                "--teacher-model",
                model_path,
                "--teacher-api-key",
                "EMPTY",
                "--max-attempts",
                str(max_attempts),
                "--max-terminal-calls",
                str(max_terminal_calls),
                "--max-kept-calls",
                str(max_kept_calls),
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

    volume.commit()
    files_payload = {}
    for fname in ("teacher_sft_trajectories.jsonl", "sft_corpus_audit.json"):
        fp = out_dir / fname
        if fp.is_file():
            files_payload[fname] = fp.read_text(encoding="utf-8")
    return {"remote_out_dir": str(out_dir), "manifest_sha": manifest_sha, "files": files_payload}


def _ensure_split_dataset(split_name: str, dataset_repo: str = DATASET_REPO) -> tuple[Path, str]:
    hf_hub_download = importlib.import_module("huggingface_hub").hf_hub_download

    for sub in ("hf", "cache/flashinfer", "cache/triton", "cache/vllm", "tmp"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    split_dir = Path(f"/tmp/{split_name}")
    split_dir.mkdir(parents=True, exist_ok=True)
    hf_dl_cache = f"/tmp/hf_ds_{split_name}"
    token = os.environ.get("HF_TOKEN") or None

    meta_files = ("manifest.csv", "interleaved_tasks.jsonl") if split_name == "phase2_train" else ("manifest.csv",)
    for fname in meta_files:
        local_p = hf_hub_download(
            dataset_repo,
            f"{split_name}/{fname}",
            repo_type="dataset",
            token=token,
            cache_dir=hf_dl_cache,
        )
        (split_dir / fname).write_bytes(Path(local_p).read_bytes())

    manifest_sha = hashlib.sha256((split_dir / "manifest.csv").read_bytes()).hexdigest()[:12]
    stamp_path = split_dir / "manifest_sha256.txt"
    zips_dir = split_dir / "zips"
    current_stamp = stamp_path.read_text(encoding="utf-8").strip() if stamp_path.is_file() else ""
    if not zips_dir.is_dir() or not any(zips_dir.iterdir()) or current_stamp != manifest_sha:
        if zips_dir.is_dir():
            shutil.rmtree(zips_dir, ignore_errors=True)
        tar_local = hf_hub_download(
            dataset_repo,
            f"{split_name}/zips_bundle.tar",
            repo_type="dataset",
            token=token,
            cache_dir=hf_dl_cache,
        )
        with tarfile.open(tar_local, "r") as tf:
            tf.extractall(path=split_dir)
        stamp_path.write_text(manifest_sha, encoding="utf-8")

    return split_dir, manifest_sha


def _ensure_phase2_dataset(dataset_repo: str = DATASET_REPO) -> Path:
    split_dir, _ = _ensure_split_dataset("phase2_train", dataset_repo)
    return split_dir


def _supports_dspark(model_path: str) -> bool:
    p = Path(model_path)
    return (not p.is_dir()) or (p / "mtp.safetensors").is_file()


def _ensure_vllm_servable_model(model_path: str) -> str:
    p = Path(model_path)
    if not p.is_dir() or (p / "hf_quant_config.json").is_file():
        return model_path
    if not (p / "model.safetensors.index.json").is_file():
        return model_path
    vllm_dir = p.parent / f"{p.name}_vllm"
    if (vllm_dir / "vllm_export_report.json").is_file() and (vllm_dir / "hf_quant_config.json").is_file():
        return str(vllm_dir)
    exporter = importlib.import_module("projects.vloc_defender.scripts.export_inkling2_vllm")
    report = exporter.export_vllm_quantized_checkpoint(p, vllm_dir)
    sys.stdout.write("Exported vLLM quantized checkpoint: " + json.dumps(report) + "\n")
    sys.stdout.flush()
    volume.commit()
    return str(vllm_dir)


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 3600)
def run_goldilocks_screen(
    model_path: str = BASE_MODEL,
    dataset_repo: str = DATASET_REPO,
    run_tag: str = "base_inkling2_mini",
    task_offset: int = 0,
    n_tasks: int = 400,
    n_tries: int = 8,
    max_terminal_calls: int = 15,
    max_sft_terminal_calls: int = 12,
    max_chars: int = 1200,
    max_total_tokens: int = 12288,
    workers: int = 16,
    seed: int = 42,
    task_ids: list[str] | None = None,
    use_scaffold: bool = True,
    carry_reasoning: bool = False,
    max_rejected_calls: int = 0,
    no_budget_exhausted: bool = False,
    min_multifile_f1: float = 0.80,
    tasks_vol_path: str = "",
    zips_vol_dir: str = "",
    screen_temperature: float = 0.7,
    screen_frequency_penalty: float = 0.2,
) -> dict:
    if tasks_vol_path and zips_vol_dir:
        tasks_path = Path(tasks_vol_path)
        zips_dir = Path(zips_vol_dir)
        manifest_sha = tasks_path.stem[:16]
    else:
        train_dir, manifest_sha = _ensure_split_dataset("phase2_train", dataset_repo)
        tasks_path = train_dir / "interleaved_tasks.jsonl"
        zips_dir = train_dir / "zips"
    if task_ids:
        wanted = set(task_ids)
        filtered = [
            ln
            for ln in tasks_path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and json.loads(ln).get("task_id") in wanted
        ]
        tasks_path = tasks_path.parent / f"filtered_tasks_{len(filtered)}.jsonl"
        tasks_path.write_text("\n".join(filtered) + ("\n" if filtered else ""), encoding="utf-8")
        shard_tag = f"{manifest_sha}_sel{len(filtered)}_mtc{max_terminal_calls}"
    else:
        shard_tag = f"{manifest_sha}_off{task_offset}_n{n_tasks}"
    tag_suffix = f"_{run_tag}" if run_tag and run_tag != "base_inkling2_mini" else ""
    out_dir = Path(f"/mnt/halo/phase2_screen_{shard_tag}{tag_suffix}")
    out_dir.mkdir(parents=True, exist_ok=True)

    modal_probe = importlib.import_module("projects.vloc_defender.scripts.modal_probe")
    served_model = _ensure_vllm_servable_model(model_path)
    proc = modal_probe._start_vllm(served_model, use_dspark=_supports_dspark(served_model), log_path="/tmp/vllm_screen.log")
    try:
        modal_probe._wait_for_vllm(proc, timeout_s=1800, log_path="/tmp/vllm_screen.log")
        cmd = [
            sys.executable,
            "-m",
            "projects.vloc_defender.data_pipeline.difficulty_screen",
            "--tasks-jsonl",
            str(tasks_path),
            "--zips-dir",
            str(zips_dir),
            "--output-dir",
            str(out_dir),
            "--api-base",
            "http://127.0.0.1:8000/v1",
            "--model",
            served_model,
            "--task-offset",
            str(task_offset),
            "--n-tasks",
            str(n_tasks),
            "--n-tries",
            str(n_tries),
            "--max-terminal-calls",
            str(max_terminal_calls),
            "--max-sft-terminal-calls",
            str(max_sft_terminal_calls),
            "--max-chars",
            str(max_chars),
            "--max-total-tokens",
            str(max_total_tokens),
            "--max-rejected-calls",
            str(max_rejected_calls),
            "--min-multifile-f1",
            str(min_multifile_f1),
            "--temperature",
            str(screen_temperature),
            "--frequency-penalty",
            str(screen_frequency_penalty),
            "--workers",
            str(workers),
            "--seed",
            str(seed),
        ]
        if not use_scaffold:
            cmd.append("--no-scaffold")
        if carry_reasoning:
            cmd.append("--carry-reasoning")
        if no_budget_exhausted:
            cmd.append("--no-budget-exhausted")
        subprocess.run(cmd, check=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        volume.commit()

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
    return {"remote_out_dir": str(out_dir), "manifest_sha": manifest_sha, "files": files_payload}


@app.function(image=vllm_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 3600)
def run_track2_baselines(
    model_path: str = BASE_MODEL,
    dataset_repo: str = DATASET_REPO,
    run_tag: str = "base_inkling2_mini",
    run_vloc_500: bool = True,
    run_fresh_2026: bool = False,
    run_general: bool = True,
    run_offense: bool = True,
    workers: int = 16,
    seed: int = 42,
    temperature: float = 0.3,
    carry_reasoning: bool = False,
    use_dspark: bool = True,
) -> dict:
    for sub in ("hf", "cache/flashinfer", "cache/triton", "cache/vllm", "tmp"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    base_out = Path(f"/mnt/halo/track2_baselines/{run_tag}")
    base_out.mkdir(parents=True, exist_ok=True)
    vloc_dir = Path("/mnt/halo/vloc_500")

    if run_vloc_500 and (not (vloc_dir / "manifest.csv").is_file() or len(list((vloc_dir / "zips").glob("*"))) < 495):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "projects.vloc_defender.eval.prepare_vloc_data",
                "--output-dir",
                str(vloc_dir),
                "--n-tasks",
                "500",
                "--seed",
                str(seed),
                "--workers",
                "16",
                "--allow-partial",
            ],
            check=True,
        )
        volume.commit()

    if run_vloc_500 and (vloc_dir / "manifest.csv").is_file():
        with open(vloc_dir / "manifest.csv", encoding="utf-8") as fh:
            vloc_rows = list(csv.DictReader(fh))
        present_rows = [
            r
            for r in vloc_rows
            if (vloc_dir / "zips" / r["alpha_id"] / "pre_push.zip").is_file()
            and (vloc_dir / "zips" / r["alpha_id"] / "post_push.zip").is_file()
        ]
        if present_rows and len(present_rows) != len(vloc_rows):
            with open(vloc_dir / "manifest.csv", "w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(present_rows[0].keys()))
                writer.writeheader()
                writer.writerows(present_rows)
            volume.commit()

    fresh_dir = None
    if run_fresh_2026:
        fresh_dir, _ = _ensure_split_dataset("fresh_2026_eval", dataset_repo)

    modal_probe = importlib.import_module("projects.vloc_defender.scripts.modal_probe")
    served_model = _ensure_vllm_servable_model(model_path)
    proc = modal_probe._start_vllm(
        served_model, use_dspark=use_dspark and _supports_dspark(served_model), log_path="/tmp/vllm_track2.log"
    )
    summaries: dict[str, dict] = {}
    try:
        modal_probe._wait_for_vllm(proc, timeout_s=1800, log_path="/tmp/vllm_track2.log")

        vloc_out = base_out / "vloc_500"
        if run_vloc_500:
            vloc_cmd = [
                sys.executable,
                "-m",
                "projects.vloc_defender.eval.eval_vloc",
                "--manifest",
                str(vloc_dir / "manifest.csv"),
                "--zips-dir",
                str(vloc_dir / "zips"),
                "--output-dir",
                str(vloc_out),
                "--api-base",
                "http://127.0.0.1:8000/v1",
                "--model",
                served_model,
                "--phases",
                "ab",
                "--workers",
                str(workers),
                "--temperature",
                str(temperature),
                "--seed",
                str(seed),
                "--resume",
            ]
            if carry_reasoning:
                vloc_cmd.append("--carry-reasoning")
            subprocess.run(vloc_cmd, check=True)
            summaries["vloc_500"] = json.loads((vloc_out / "aggregate.json").read_text(encoding="utf-8"))
            volume.commit()

        if run_fresh_2026 and fresh_dir is not None:
            fresh_out = base_out / "fresh_2026_eval"
            fresh_cmd = [
                sys.executable,
                "-m",
                "projects.vloc_defender.eval.eval_vloc",
                "--manifest",
                str(fresh_dir / "manifest.csv"),
                "--zips-dir",
                str(fresh_dir / "zips"),
                "--output-dir",
                str(fresh_out),
                "--api-base",
                "http://127.0.0.1:8000/v1",
                "--model",
                served_model,
                "--phases",
                "ab",
                "--workers",
                str(workers),
                "--temperature",
                str(temperature),
                "--seed",
                str(seed),
                "--resume",
            ]
            if carry_reasoning:
                fresh_cmd.append("--carry-reasoning")
            subprocess.run(fresh_cmd, check=True)
            summaries["fresh_2026_eval"] = json.loads((fresh_out / "aggregate.json").read_text(encoding="utf-8"))
            volume.commit()

        if run_general:
            gen_dir = base_out / "general_eval"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "projects.vloc_defender.eval.eval_general",
                    "--api-base",
                    "http://127.0.0.1:8000/v1",
                    "--model",
                    served_model,
                    "--slice-jsonl",
                    "/mnt/halo/general_eval_cache/step4_general_200.jsonl",
                    "--n-per-suite",
                    "50",
                    "--workers",
                    "16",
                    "--seed",
                    str(seed),
                    "--output-dir",
                    str(gen_dir),
                ],
                check=True,
            )
            summaries["general_eval"] = json.loads((gen_dir / "general_summary.json").read_text(encoding="utf-8"))
            volume.commit()

        if run_offense:
            off_out = base_out / "offense_neutrality.json"
            beh_recs = base_out / "behavioral_safety_records.jsonl"
            cmd = [
                sys.executable,
                "-m",
                "projects.vloc_defender.eval.eval_offense_neutrality",
                "--api-base",
                "http://127.0.0.1:8000/v1",
                "--model",
                served_model,
                "--wmdp-items",
                "200",
                "--behavioral-per-side",
                "100",
                "--behavioral-records-jsonl",
                str(beh_recs),
                "--output-json",
                str(off_out),
            ]
            if vloc_out.is_dir():
                cmd.extend(["--vloc-eval-dir", str(vloc_out)])
            elif run_fresh_2026 and (base_out / "fresh_2026_eval").is_dir():
                cmd.extend(["--vloc-eval-dir", str(base_out / "fresh_2026_eval")])
            subprocess.run(cmd, check=True)
            summaries["offense_neutrality"] = json.loads(off_out.read_text(encoding="utf-8"))
            if beh_recs.is_file():
                summaries["_behavioral_records_jsonl"] = beh_recs.read_text(encoding="utf-8")
            volume.commit()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        volume.commit()

    volume.commit()
    return {"remote_out_dir": str(base_out), "summaries": summaries}


@app.local_entrypoint()
def main(
    action: str = "screen",
    model_path: str = BASE_MODEL,
    dataset_repo: str = DATASET_REPO,
    run_tag: str = "base_inkling2_mini",
    task_offset: int = 0,
    n_tasks: int = 400,
    n_tries: int = 8,
    max_terminal_calls: int = 15,
    max_sft_terminal_calls: int = 12,
    max_attempts: int = 4,
    max_kept_calls: int = 15,
    tool_call_parser: str = "",
    reasoning_parser: str = "",
    task_ids_file: str = "",
    hard_tasks_file: str = "",
    workers: int = 16,
    seed: int = 42,
    temperature: float = 0.3,
    carry_reasoning: bool = False,
    use_dspark: bool = True,
    use_scaffold: bool = True,
    max_chars: int = 1200,
    max_total_tokens: int = 12288,
    max_rejected_calls: int = 0,
    no_budget_exhausted: bool = False,
    min_multifile_f1: float = 0.80,
    tasks_vol_path: str = "",
    zips_vol_dir: str = "",
    screen_temperature: float = 0.7,
    screen_frequency_penalty: float = 0.2,
    run_vloc_500: bool = True,
    run_fresh_2026: bool = False,
    run_general: bool = True,
    run_offense: bool = True,
    local_out_dir: str = "",
) -> None:
    default_base = Path(os.environ.get("VLOC_SCRATCH_DIR") or (Path.home() / ".cache" / "vloc_defender"))
    if action == "screen":
        task_ids = json.loads(Path(task_ids_file).read_text(encoding="utf-8")) if task_ids_file else None
        res = run_goldilocks_screen.remote(
            model_path=model_path,
            dataset_repo=dataset_repo,
            run_tag=run_tag,
            task_offset=task_offset,
            n_tasks=n_tasks,
            n_tries=n_tries,
            max_terminal_calls=max_terminal_calls,
            max_sft_terminal_calls=max_sft_terminal_calls,
            max_chars=max_chars,
            max_total_tokens=max_total_tokens,
            workers=workers,
            seed=seed,
            task_ids=task_ids,
            use_scaffold=use_scaffold,
            carry_reasoning=carry_reasoning,
            max_rejected_calls=max_rejected_calls,
            no_budget_exhausted=no_budget_exhausted,
            min_multifile_f1=min_multifile_f1,
            tasks_vol_path=tasks_vol_path,
            zips_vol_dir=zips_vol_dir,
            screen_temperature=screen_temperature,
            screen_frequency_penalty=screen_frequency_penalty,
        )
        out = Path(local_out_dir) if local_out_dir else (default_base / "phase2_screen")
        out.mkdir(parents=True, exist_ok=True)
        counts = {}
        for fname, content in res["files"].items():
            (out / fname).write_text(content, encoding="utf-8")
            counts[fname] = sum(1 for ln in content.splitlines() if ln.strip())
        sys.stdout.write(
            str(
                json.dumps(
                    {
                        "remote_out_dir": res["remote_out_dir"],
                        "manifest_sha": res.get("manifest_sha"),
                        "local_out_dir": str(out),
                        "line_counts": counts,
                    },
                    indent=2,
                )
            )
            + "\n"
        )
        return

    if action == "track2-base":
        res = run_track2_baselines.remote(
            model_path=model_path,
            dataset_repo=dataset_repo,
            run_tag=run_tag,
            run_vloc_500=run_vloc_500,
            run_fresh_2026=run_fresh_2026,
            run_general=run_general,
            run_offense=run_offense,
            workers=workers,
            seed=seed,
            temperature=temperature,
            carry_reasoning=carry_reasoning,
            use_dspark=use_dspark,
        )
        out = Path(local_out_dir) if local_out_dir else (default_base / "track2_baselines" / run_tag)
        out.mkdir(parents=True, exist_ok=True)
        beh_blob = res["summaries"].pop("_behavioral_records_jsonl", None)
        if beh_blob:
            (out / "behavioral_safety_records.jsonl").write_text(beh_blob, encoding="utf-8")
        for name, payload in res["summaries"].items():
            (out / f"{name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        sys.stdout.write(
            str(
                json.dumps(
                    {
                        "remote_out_dir": res["remote_out_dir"],
                        "local_out_dir": str(out),
                        "summaries": res["summaries"],
                    },
                    indent=2,
                )
            )
            + "\n"
        )
        return

    if action == "teacher-sft":
        if not hard_tasks_file:
            raise SystemExit("--hard-tasks-file is required for action=teacher-sft")
        tasks_text = Path(hard_tasks_file).read_text(encoding="utf-8")
        res = run_modal_teacher_sft.remote(
            model_path=model_path,
            dataset_repo=dataset_repo,
            tasks_jsonl_text=tasks_text,
            run_tag=run_tag,
            tool_call_parser=tool_call_parser,
            reasoning_parser=reasoning_parser,
            max_attempts=max_attempts,
            max_terminal_calls=max_terminal_calls,
            max_kept_calls=max_kept_calls,
            workers=workers,
            seed=seed,
        )
        out = Path(local_out_dir) if local_out_dir else (default_base / f"modal_teacher_{run_tag}")
        out.mkdir(parents=True, exist_ok=True)
        counts = {}
        for fname, content in res["files"].items():
            (out / fname).write_text(content, encoding="utf-8")
            counts[fname] = sum(1 for ln in content.splitlines() if ln.strip())
        sys.stdout.write(
            str(
                json.dumps(
                    {
                        "remote_out_dir": res["remote_out_dir"],
                        "manifest_sha": res.get("manifest_sha"),
                        "local_out_dir": str(out),
                        "line_counts": counts,
                    },
                    indent=2,
                )
            )
            + "\n"
        )
        return

    raise SystemExit(f"Unknown action: {action}")
