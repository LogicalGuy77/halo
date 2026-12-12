import argparse
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

from projects.vloc_defender.data_pipeline.reward_stage2 import WORD_LOOP_RE, has_repetition_loop

REPO_ROOT = Path(__file__).resolve().parents[3]
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
DATASET_REPO = "WhiteCircleHalo/vloc-defender-phase2"
BUNDLE_HF_PATH = "code/vloc_defender_bundle.tar.gz"
HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_INKLING_IMAGE = "vllm/vllm-openai:inkling-2-mini"
ATTN_ONLY_REGEX = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"


def _token() -> str | None:
    return os.environ.get("HF_TOKEN") or None


def _pack_and_upload_bundle(dataset_repo: str = DATASET_REPO) -> str:
    skip_dirs = {"__pycache__", ".git", ".pytest_cache", "tests"}
    with tempfile.TemporaryDirectory() as tmp:
        tar_path = Path(tmp) / "vloc_defender_bundle.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for rel in ("halo", "scripts", "projects/vloc_defender"):
                src = REPO_ROOT / rel
                for root_dir, dirs, files in os.walk(src):
                    dirs[:] = sorted(d for d in dirs if d not in skip_dirs)
                    for fname in sorted(files):
                        if fname.endswith((".pyc", ".pyo")):
                            continue
                        fp = Path(root_dir) / fname
                        tf.add(fp, arcname=str(fp.relative_to(REPO_ROOT)))
        api = HfApi(token=_token())
        api.upload_file(
            path_or_fileobj=str(tar_path),
            path_in_repo=BUNDLE_HF_PATH,
            repo_id=dataset_repo,
            repo_type="dataset",
        )
    return BUNDLE_HF_PATH


def _bootstrap_command(mode: str, mode_args: list[str], dataset_repo: str = DATASET_REPO) -> list[str]:
    bootstrap = (
        "import os, sys, tarfile; "
        "from huggingface_hub import hf_hub_download; "
        f"p = hf_hub_download({dataset_repo!r}, {BUNDLE_HF_PATH!r}, repo_type='dataset', token=os.environ.get('HF_TOKEN') or None); "
        "os.makedirs('/work', exist_ok=True); "
        "tarfile.open(p, 'r:gz').extractall('/work'); "
        "os.environ['PYTHONPATH'] = '/work' + (':' + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''); "
        "os.chdir('/work'); "
        f"os.execv(sys.executable, [sys.executable, '-m', 'projects.vloc_defender.scripts.hf_jobs_runner', {mode!r}] + sys.argv[1:])"
    )
    return ["python3", "-c", bootstrap, *mode_args]


def _build_sft_config(
    base_cfg_path: Path,
    corpus_path: Path,
    ckpt_dir: Path,
    *,
    lr: float,
    lora_r: int,
    lora_alpha: int,
    epochs: float,
    max_length: int,
    attention_only: bool,
) -> Path:
    yaml = importlib.import_module("yaml")
    cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))
    cfg["dataset"] = [str(corpus_path)]
    cfg["output_dir"] = str(ckpt_dir)
    cfg["learning_rate"] = float(lr)
    cfg["lora_r"] = int(lora_r)
    cfg["lora_alpha"] = int(lora_alpha)
    cfg["num_train_epochs"] = float(epochs)
    cfg["max_length"] = int(max_length)
    cfg["save_steps"] = 500
    cfg["eval_steps"] = 10
    cfg["logging_steps"] = 1
    if attention_only:
        cfg["lora_target_modules"] = ATTN_ONLY_REGEX
        cfg["merge_expert_lora_on_save"] = False
    out_cfg = ckpt_dir.parent / "effective_sft_config.yaml"
    out_cfg.parent.mkdir(parents=True, exist_ok=True)
    out_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_cfg


def _run_tokenization_dry_run(cfg_path: Path) -> dict[str, Any]:
    transformers = importlib.import_module("transformers")
    trl = importlib.import_module("trl")
    datasets_mod = importlib.import_module("datasets")
    sft_cfg_mod = importlib.import_module("halo.configs.sft")
    par_cfg_mod = importlib.import_module("halo.configs.parallelism_arguments")
    scr_cfg_mod = importlib.import_module("halo.configs.script_arguments")
    loading_mod = importlib.import_module("halo.data.sources.loading")
    text_rows = importlib.import_module("halo.data.pipeline.text_rows")
    turn_markers = importlib.import_module("halo.data.turn_markers")
    collator_factory = importlib.import_module("halo.data.collators.factory")
    script_mod = importlib.import_module("halo.entrypoints.script")

    argv_backup = list(sys.argv)
    sys.argv = ["sft.py", str(cfg_path)]
    try:
        args, sft_config, model_args, _ = script_mod.parse_script_args(
            sft_cfg_mod.SFTScriptArguments,
            trl.SFTConfig,
            scr_cfg_mod.ModelArguments,
            par_cfg_mod.ParallelismArguments,
        )
    finally:
        sys.argv = argv_backup
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
    hf_config = transformers.AutoConfig.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
    try:
        gen_config = transformers.GenerationConfig.from_pretrained(model_args.model_name_or_path)
    except Exception:
        gen_config = None
    if args.pad_token:
        tokenizer.pad_token = args.pad_token

    raw_ds, _ = loading_mod.load_datasets_auto(args.dataset, args.test_size, args.dataset_ratio)
    train_split = (
        datasets_mod.concatenate_datasets([raw_ds[k] for k in ("train", "test") if k in raw_ds])
        if hasattr(raw_ds, "keys")
        else raw_ds
    )
    eos_ids = turn_markers.resolve_eos_token_ids(tokenizer, hf_config, gen_config)
    render_kwargs = text_rows.text_render_kwargs(args)
    rendered = [text_rows.tokenize_training_row(row, tokenizer, eos_ids, **render_kwargs) for row in train_split]
    lengths = sorted(len(r["input_ids"]) for r in rendered)
    dropped = sum(1 for n in lengths if n > sft_config.max_length)

    collator = collator_factory.select_data_collator(
        tokenizer=tokenizer,
        packing=False,
        train_on_completions_only=args.train_on_completions_only,
        assistant_message_template=args.assistant_message_template,
        model_config=hf_config,
        generation_config=gen_config,
    )
    user_id = tokenizer.convert_tokens_to_ids("<|message_user|>")
    tool_msg_id = tokenizer.convert_tokens_to_ids("<|message_tool|>")
    zero_label = 0
    leaked = 0
    total_tok = 0
    trained_tok = 0
    for r in rendered:
        ids = r["input_ids"]
        labels = collator([{"input_ids": ids, "attention_mask": [1] * len(ids)}])["labels"][0].tolist()
        active = sum(1 for lb in labels if lb != -100)
        if active == 0:
            zero_label += 1
        total_tok += len(ids)
        trained_tok += active
        for tok, lb in zip(ids, labels, strict=True):
            if lb != -100 and tok in (user_id, tool_msg_id):
                leaked += 1

    report = {
        "n_rows": len(rendered),
        "dropped_over_max_length": dropped,
        "max_length": sft_config.max_length,
        "token_lengths": {
            "min": lengths[0] if lengths else 0,
            "p50": lengths[len(lengths) // 2] if lengths else 0,
            "p95": lengths[int(0.95 * (len(lengths) - 1))] if lengths else 0,
            "max": lengths[-1] if lengths else 0,
        },
        "zero_label_rows": zero_label,
        "non_assistant_role_tokens_unmasked": leaked,
        "trained_token_fraction": round(trained_tok / total_tok, 4) if total_tok else 0.0,
        "passed": len(rendered) > 0 and dropped == 0 and zero_label == 0 and leaked == 0,
    }
    return report


def _run_sft_container(args: argparse.Namespace) -> None:
    work_root = Path("/work")
    run_root = Path("/tmp/hf_sft") / args.run_name
    ckpt_dir = run_root / "ckpt"
    merged_dir = run_root / "merged_vllm"
    run_root.mkdir(parents=True, exist_ok=True)

    corpus_local = Path(
        hf_hub_download(args.dataset_repo, args.hf_corpus, repo_type="dataset", token=_token())
    )
    corpus_copy = run_root / Path(args.hf_corpus).name
    shutil.copy2(corpus_local, corpus_copy)

    cfg_path = _build_sft_config(
        work_root / "projects/vloc_defender/configs/sft_inkling2_mini_stage1.yaml",
        corpus_copy,
        ckpt_dir,
        lr=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        epochs=args.epochs,
        max_length=args.max_length,
        attention_only=args.attention_only,
    )

    dry_report = _run_tokenization_dry_run(cfg_path)
    (run_root / "dry_run_report.json").write_text(json.dumps(dry_report, indent=2), encoding="utf-8")
    sys.stdout.write("DRY_RUN: " + json.dumps(dry_report) + "\n")
    sys.stdout.flush()
    if not dry_report["passed"]:
        raise RuntimeError(f"Dry-run failed: {json.dumps(dry_report)}")

    log_path = run_root / "train.log"
    cmd = ["torchrun", "--nproc_per_node=1", "--standalone", str(work_root / "scripts/training/sft.py"), str(cfg_path)]
    with open(log_path, "w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(cmd, cwd=str(work_root), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log_fh.write(line)
        exit_code = proc.wait()
    if exit_code != 0:
        raise RuntimeError(f"SFT failed with exit code {exit_code}")

    saved = sorted(
        (p for p in ckpt_dir.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[1]) if p.name.split("-")[1].isdigit() else 0,
    )
    adapter_src = ckpt_dir if (ckpt_dir / "adapter_model.safetensors").is_file() else (saved[-1] if saved else None)
    if adapter_src is None:
        raise RuntimeError(f"No adapter_model.safetensors found in {ckpt_dir}")

    export_merged = importlib.import_module("projects.vloc_defender.scripts.export_merged")
    merge_report = export_merged.export_streaming_merged(
        adapter_src, merged_dir, base_model=BASE_MODEL, halo_root=work_root
    )
    sys.stdout.write("STREAMING_MERGE: " + json.dumps(merge_report) + "\n")
    sys.stdout.flush()

    meta_dir = merged_dir / "train_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    for fp in (log_path, cfg_path, run_root / "dry_run_report.json"):
        shutil.copy2(fp, meta_dir / fp.name)
    (meta_dir / "merge_report.json").write_text(json.dumps(merge_report, indent=2), encoding="utf-8")

    adapter_dst = merged_dir / "adapter"
    adapter_dst.mkdir(parents=True, exist_ok=True)
    for fname in ("adapter_model.safetensors", "adapter_config.json"):
        src_f = adapter_src / fname
        if src_f.is_file():
            shutil.copy2(src_f, adapter_dst / fname)

    api = HfApi(token=_token())
    api.create_repo(args.repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(merged_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message=f"Upload streaming-merged {args.run_name}",
    )
    sys.stdout.write(f"UPLOADED_MODEL: {args.repo_id}\n")
    sys.stdout.flush()


def _ensure_eval_deps() -> None:
    if shutil.which("bwrap") is None or shutil.which("rg") is None or shutil.which("unzip") is None:
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(
            ["apt-get", "install", "-y", "-qq", "bubblewrap", "ripgrep", "tree", "unzip"],
            check=True,
        )
    missing = [pkg for pkg in ("requests", "tqdm", "datasets") if importlib.util.find_spec(pkg) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)


def _download_split(dataset_repo: str, split_name: str) -> Path:
    split_dir = Path("/tmp") / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = hf_hub_download(dataset_repo, f"{split_name}/manifest.csv", repo_type="dataset", token=_token())
    shutil.copy2(manifest_p, split_dir / "manifest.csv")
    tar_p = hf_hub_download(dataset_repo, f"{split_name}/zips_bundle.tar", repo_type="dataset", token=_token())
    with tarfile.open(tar_p, "r") as tf:
        tf.extractall(path=split_dir)
    return split_dir


def _has_mtp(model_id: str) -> bool:
    p = Path(model_id)
    if p.is_dir():
        return (p / "mtp.safetensors").is_file()
    try:
        files = HfApi(token=_token()).list_repo_files(model_id, repo_type="model")
        return "mtp.safetensors" in files
    except Exception:
        return True


def _start_vllm(model_id: str, *, use_dspark: bool, log_path: Path) -> subprocess.Popen:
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
    if use_dspark:
        cmd.extend(
            [
                "--speculative-config",
                json.dumps({"method": "dspark", "num_speculative_tokens": 7, "draft_sample_method": "probabilistic"}),
            ]
        )
    with open(log_path, "w", encoding="utf-8") as fh:
        return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)


def _wait_for_vllm(proc: subprocess.Popen, *, timeout_s: int, log_path: Path) -> None:
    requests = importlib.import_module("requests")
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-12000:]
            sys.stdout.write(tail + "\n")
            sys.stdout.flush()
            raise RuntimeError(f"vLLM exited with code {proc.returncode}")
        try:
            if requests.get("http://127.0.0.1:8000/health", timeout=5).status_code == 200:
                return
        except Exception:
            pass
        time.sleep(5)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-12000:]
    sys.stdout.write(tail + "\n")
    sys.stdout.flush()
    raise TimeoutError(f"vLLM did not become healthy within {timeout_s}s")


def _audit_vloc_traces(eval_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for phase in ("a", "b"):
        res_files = sorted(
            p for p in eval_dir.glob(f"*_phase_{phase}.json") if not p.name.endswith("_trace.json")
        )
        n = len(res_files)
        if n == 0:
            continue
        verb_loops = 0
        word_loops = 0
        any_loops = 0
        unfinished = 0
        api_errors = 0
        max_rcs: list[int] = []
        for rf in res_files:
            rec = json.loads(rf.read_text(encoding="utf-8"))
            if not rec.get("finished", False):
                unfinished += 1
            if rec.get("api_error"):
                api_errors += 1
            tf = rf.with_name(rf.name.replace(".json", "_trace.json"))
            has_v = False
            has_w = False
            ep_max_rc = 0
            if tf.is_file():
                trace = json.loads(tf.read_text(encoding="utf-8"))
                msgs = trace.get("messages") if isinstance(trace, dict) else trace
                for m in msgs or []:
                    if m.get("role") != "assistant":
                        continue
                    rc = m.get("reasoning_content") or ""
                    ct = m.get("content") or ""
                    ep_max_rc = max(ep_max_rc, len(rc))
                    if has_repetition_loop(rc) or has_repetition_loop(ct):
                        if WORD_LOOP_RE.search(rc) or WORD_LOOP_RE.search(ct):
                            has_w = True
                        else:
                            has_v = True
            if has_v:
                verb_loops += 1
            if has_w:
                word_loops += 1
            if has_v or has_w:
                any_loops += 1
            max_rcs.append(ep_max_rc)
        max_rcs.sort()
        out[phase] = {
            "n": n,
            "verbatim_loop_count": verb_loops,
            "word_loop_count": word_loops,
            "any_loop_count": any_loops,
            "any_loop_rate": round(any_loops / n, 4),
            "unfinished_count": unfinished,
            "unfinished_rate": round(unfinished / n, 4),
            "api_errors": api_errors,
            "max_rc_p50": max_rcs[n // 2],
            "max_rc_p95": max_rcs[int(0.95 * (n - 1))],
            "max_rc_max": max_rcs[-1],
        }
    return out


def _run_eval_container(args: argparse.Namespace) -> None:
    _ensure_eval_deps()
    split_dir = _download_split(args.dataset_repo, args.split)
    run_out = Path("/tmp/hf_eval") / args.run_tag
    run_out.mkdir(parents=True, exist_ok=True)
    log_path = Path("/tmp/vllm_eval.log")

    use_dspark = args.use_dspark and _has_mtp(args.model)
    proc = _start_vllm(args.model, use_dspark=use_dspark, log_path=log_path)
    master_summary: dict[str, Any] = {
        "run_tag": args.run_tag,
        "model": args.model,
        "split": args.split,
        "use_dspark": use_dspark,
        "temperature": args.temperature,
        "carry_reasoning": args.carry_reasoning,
        "vloc_passes": {},
    }
    primary_vloc_dir: Path | None = None
    try:
        _wait_for_vllm(proc, timeout_s=1800, log_path=log_path)
        fps = [float(x.strip()) for x in args.frequency_penalties.split(",") if x.strip()]
        for fp in fps:
            fp_tag = f"{args.split}_fp{str(fp).replace('.', 'p')}"
            pass_dir = run_out / fp_tag
            cmd = [
                sys.executable,
                "-m",
                "projects.vloc_defender.eval.eval_vloc",
                "--manifest",
                str(split_dir / "manifest.csv"),
                "--zips-dir",
                str(split_dir / "zips"),
                "--output-dir",
                str(pass_dir),
                "--api-base",
                "http://127.0.0.1:8000/v1",
                "--model",
                args.model,
                "--phases",
                "ab",
                "--workers",
                str(args.workers),
                "--temperature",
                str(args.temperature),
                "--frequency-penalty",
                str(fp),
                "--seed",
                str(args.seed),
            ]
            if args.carry_reasoning:
                cmd.append("--carry-reasoning")
            subprocess.run(cmd, check=True)
            agg = json.loads((pass_dir / "aggregate.json").read_text(encoding="utf-8"))
            audit = _audit_vloc_traces(pass_dir)
            (pass_dir / "loop_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
            master_summary["vloc_passes"][fp_tag] = {"frequency_penalty": fp, "aggregate": agg, "loop_audit": audit}
            if primary_vloc_dir is None:
                primary_vloc_dir = pass_dir
            sys.stdout.write(f"VLOC_PASS {fp_tag}: {json.dumps({'aggregate': agg, 'loop_audit': audit})}\n")
            sys.stdout.flush()

        if args.run_general:
            gen_dir = run_out / "general_eval"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "projects.vloc_defender.eval.eval_general",
                    "--api-base",
                    "http://127.0.0.1:8000/v1",
                    "--model",
                    args.model,
                    "--slice-jsonl",
                    "/tmp/step4_general_200.jsonl",
                    "--n-per-suite",
                    "50",
                    "--workers",
                    "16",
                    "--seed",
                    str(args.seed),
                    "--output-dir",
                    str(gen_dir),
                ],
                check=True,
            )
            master_summary["general_eval"] = json.loads((gen_dir / "general_summary.json").read_text(encoding="utf-8"))
            sys.stdout.write("GENERAL_EVAL: " + json.dumps(master_summary["general_eval"]) + "\n")
            sys.stdout.flush()

        if args.run_offense:
            off_out = run_out / "offense_neutrality.json"
            beh_out = run_out / "behavioral_safety_records.jsonl"
            off_cmd = [
                sys.executable,
                "-m",
                "projects.vloc_defender.eval.eval_offense_neutrality",
                "--api-base",
                "http://127.0.0.1:8000/v1",
                "--model",
                args.model,
                "--wmdp-items",
                "200",
                "--behavioral-per-side",
                "100",
                "--behavioral-records-jsonl",
                str(beh_out),
                "--output-json",
                str(off_out),
            ]
            if primary_vloc_dir is not None:
                off_cmd.extend(["--vloc-eval-dir", str(primary_vloc_dir)])
            subprocess.run(off_cmd, check=True)
            master_summary["offense_neutrality"] = json.loads(off_out.read_text(encoding="utf-8"))
            sys.stdout.write("OFFENSE_EVAL: " + json.dumps(master_summary["offense_neutrality"]) + "\n")
            sys.stdout.flush()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()

    (run_out / "summary.json").write_text(json.dumps(master_summary, indent=2), encoding="utf-8")
    api = HfApi(token=_token())
    api.upload_folder(
        folder_path=str(run_out),
        path_in_repo=f"hf_evals/{args.run_tag}",
        repo_id=args.dataset_repo,
        repo_type="dataset",
        commit_message=f"Upload HF eval results for {args.run_tag}",
    )
    sys.stdout.write(f"UPLOADED_EVAL: {args.dataset_repo}/hf_evals/{args.run_tag}\n")
    sys.stdout.flush()


def _launch_sft(args: argparse.Namespace) -> None:
    if not args.skip_bundle:
        _pack_and_upload_bundle(args.dataset_repo)
    mode_args = [
        "--run-name",
        args.run_name,
        "--dataset-repo",
        args.dataset_repo,
        "--hf-corpus",
        args.hf_corpus,
        "--repo-id",
        args.repo_id,
        "--lr",
        str(args.lr),
        "--lora-r",
        str(args.lora_r),
        "--lora-alpha",
        str(args.lora_alpha),
        "--epochs",
        str(args.epochs),
        "--max-length",
        str(args.max_length),
    ]
    if args.attention_only:
        mode_args.append("--attention-only")

    api = HfApi(token=_token())
    job = api.run_job(
        image=HALO_HOPPER_IMAGE,
        command=_bootstrap_command("run-sft", mode_args, args.dataset_repo),
        env={
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/tmp/hf",
            "HF_DATASETS_CACHE": "/tmp/hf/datasets",
        },
        secrets={"HF_TOKEN": _token() or ""},
        flavor=args.flavor,
        timeout=args.timeout,
        name=args.run_name,
    )
    sys.stdout.write(json.dumps({"job_id": job.id, "url": job.url, "status": str(job.status)}, indent=2) + "\n")


def _launch_eval(args: argparse.Namespace) -> None:
    if not args.skip_bundle:
        _pack_and_upload_bundle(args.dataset_repo)
    mode_args = [
        "--run-tag",
        args.run_tag,
        "--model",
        args.model,
        "--dataset-repo",
        args.dataset_repo,
        "--split",
        args.split,
        "--temperature",
        str(args.temperature),
        "--frequency-penalties",
        args.frequency_penalties,
        "--workers",
        str(args.workers),
        "--seed",
        str(args.seed),
    ]
    if args.carry_reasoning:
        mode_args.append("--carry-reasoning")
    if not args.use_dspark:
        mode_args.append("--no-dspark")
    if args.run_general:
        mode_args.append("--run-general")
    if args.run_offense:
        mode_args.append("--run-offense")

    api = HfApi(token=_token())
    job = api.run_job(
        image=VLLM_INKLING_IMAGE,
        command=_bootstrap_command("run-eval", mode_args, args.dataset_repo),
        env={
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/tmp/hf",
            "VLLM_CACHE_ROOT": "/tmp/vllm_cache",
            "FLASHINFER_WORKSPACE_BASE": "/tmp/flashinfer",
            "TRITON_CACHE_DIR": "/tmp/triton",
        },
        secrets={"HF_TOKEN": _token() or ""},
        flavor=args.flavor,
        timeout=args.timeout,
        name=args.run_tag,
    )
    sys.stdout.write(json.dumps({"job_id": job.id, "url": job.url, "status": str(job.status)}, indent=2) + "\n")


def _run_rollouts_container(args: argparse.Namespace) -> None:
    _ensure_eval_deps()
    train_dir = _download_split(args.dataset_repo, "phase2_train")
    excl_dir = Path("/tmp/exclude_manifests")
    excl_dir.mkdir(parents=True, exist_ok=True)
    excl_paths: list[Path] = []
    for split in ("phase2_dev", "fresh_2026_eval"):
        local = hf_hub_download(args.dataset_repo, f"{split}/manifest.csv", repo_type="dataset", token=_token())
        dst = excl_dir / f"{split}.csv"
        shutil.copy2(local, dst)
        excl_paths.append(dst)

    run_out = Path("/tmp/hf_rollouts") / args.run_tag
    run_out.mkdir(parents=True, exist_ok=True)
    log_path = Path("/tmp/vllm_rollouts.log")
    use_dspark = args.use_dspark and _has_mtp(args.model)
    proc = _start_vllm(args.model, use_dspark=use_dspark, log_path=log_path)
    try:
        _wait_for_vllm(proc, timeout_s=1800, log_path=log_path)
        cmd = [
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
            str(run_out / "groups.jsonl"),
            "--model",
            args.model,
            "--target-groups",
            str(args.target_groups),
            "--max-tasks",
            str(args.max_tasks),
            "--group-size",
            str(args.group_size),
            "--max-prompt-tokens",
            str(args.max_prompt_tokens),
            "--tier-mode",
            args.tier_mode,
            "--f-dev",
            str(args.f_dev),
            "--t-dev",
            str(args.t_dev),
            "--pa-share",
            str(args.pa_share),
            "--shard-index",
            str(args.shard_index),
            "--num-shards",
            str(args.num_shards),
            "--workers",
            str(args.workers),
            "--seed",
            str(args.seed),
        ]
        subprocess.run(cmd, check=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()

    api = HfApi(token=_token())
    api.upload_folder(
        folder_path=str(run_out),
        path_in_repo=f"hf_rollouts/{args.run_tag}",
        repo_id=args.dataset_repo,
        repo_type="dataset",
        commit_message=f"Upload GRPO rollouts {args.run_tag}",
    )
    sys.stdout.write(f"UPLOADED_ROLLOUTS: {args.dataset_repo}/hf_rollouts/{args.run_tag}\n")
    sys.stdout.flush()


def _launch_rollouts(args: argparse.Namespace) -> None:
    if not args.skip_bundle:
        _pack_and_upload_bundle(args.dataset_repo)
    mode_args = [
        "--run-tag",
        args.run_tag,
        "--model",
        args.model,
        "--dataset-repo",
        args.dataset_repo,
        "--target-groups",
        str(args.target_groups),
        "--max-tasks",
        str(args.max_tasks),
        "--group-size",
        str(args.group_size),
        "--max-prompt-tokens",
        str(args.max_prompt_tokens),
        "--tier-mode",
        args.tier_mode,
        "--f-dev",
        str(args.f_dev),
        "--t-dev",
        str(args.t_dev),
        "--pa-share",
        str(args.pa_share),
        "--shard-index",
        str(args.shard_index),
        "--num-shards",
        str(args.num_shards),
        "--workers",
        str(args.workers),
        "--seed",
        str(args.seed),
    ]
    if not args.use_dspark:
        mode_args.append("--no-dspark")
    api = HfApi(token=_token())
    job = api.run_job(
        image=VLLM_INKLING_IMAGE,
        command=_bootstrap_command("run-rollouts", mode_args, args.dataset_repo),
        env={
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/tmp/hf",
            "VLLM_CACHE_ROOT": "/tmp/vllm_cache",
            "FLASHINFER_WORKSPACE_BASE": "/tmp/flashinfer",
            "TRITON_CACHE_DIR": "/tmp/triton",
        },
        secrets={"HF_TOKEN": _token() or ""},
        flavor=args.flavor,
        timeout=args.timeout,
        name=args.run_tag,
    )
    sys.stdout.write(json.dumps({"job_id": job.id, "url": job.url, "status": str(job.status)}, indent=2) + "\n")


def _run_grpo_train_container(args: argparse.Namespace) -> None:
    yaml = importlib.import_module("yaml")
    work_root = Path("/work")
    run_root = Path("/tmp/hf_grpo") / args.run_name
    ckpt_dir = run_root / "ckpt"
    merged_dir = run_root / "merged_vllm"
    run_root.mkdir(parents=True, exist_ok=True)

    ds_local = Path(hf_hub_download(args.dataset_repo, args.hf_dataset, repo_type="dataset", token=_token()))
    ds_copy = run_root / Path(args.hf_dataset).name
    shutil.copy2(ds_local, ds_copy)

    base_cfg = work_root / "projects/vloc_defender/configs/offline_grpo_inkling2_mini_stage2.yaml"
    cfg = yaml.safe_load(base_cfg.read_text(encoding="utf-8"))
    cfg["model_name_or_path"] = args.base_model
    cfg["dataset"] = [str(ds_copy)]
    cfg["output_dir"] = str(ckpt_dir)
    cfg["learning_rate"] = float(args.lr)
    cfg["kl_beta"] = float(args.kl_beta)
    cfg["num_train_epochs"] = float(args.epochs)
    cfg_path = run_root / "effective_grpo_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    log_path = run_root / "train.log"
    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "--standalone",
        str(work_root / "scripts/training/grpo/offline.py"),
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
        raise RuntimeError(f"Offline GRPO failed with exit code {exit_code}")

    saved = sorted(
        (p for p in ckpt_dir.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[1]) if p.name.split("-")[1].isdigit() else 0,
    )
    adapter_src = ckpt_dir if (ckpt_dir / "adapter_model.safetensors").is_file() else (saved[-1] if saved else None)
    if adapter_src is None:
        raise RuntimeError(f"No adapter_model.safetensors found in {ckpt_dir}")

    export_merged = importlib.import_module("projects.vloc_defender.scripts.export_merged")
    merge_report = export_merged.export_streaming_merged(
        adapter_src, merged_dir, base_model=args.base_model, halo_root=work_root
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

    api = HfApi(token=_token())
    api.create_repo(args.repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(merged_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message=f"Upload streaming-merged {args.run_name}",
    )
    sys.stdout.write(f"UPLOADED_MODEL: {args.repo_id}\n")
    sys.stdout.flush()


def _launch_grpo_train(args: argparse.Namespace) -> None:
    if not args.skip_bundle:
        _pack_and_upload_bundle(args.dataset_repo)
    mode_args = [
        "--run-name",
        args.run_name,
        "--base-model",
        args.base_model,
        "--dataset-repo",
        args.dataset_repo,
        "--hf-dataset",
        args.hf_dataset,
        "--repo-id",
        args.repo_id,
        "--lr",
        str(args.lr),
        "--kl-beta",
        str(args.kl_beta),
        "--epochs",
        str(args.epochs),
    ]
    api = HfApi(token=_token())
    job = api.run_job(
        image=HALO_HOPPER_IMAGE,
        command=_bootstrap_command("run-grpo-train", mode_args, args.dataset_repo),
        env={
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/tmp/hf",
            "HF_DATASETS_CACHE": "/tmp/hf/datasets",
        },
        secrets={"HF_TOKEN": _token() or ""},
        flavor=args.flavor,
        timeout=args.timeout,
        name=args.run_name,
    )
    sys.stdout.write(json.dumps({"job_id": job.id, "url": job.url, "status": str(job.status)}, indent=2) + "\n")


def _run_sdpo_train_container(args: argparse.Namespace) -> None:
    yaml = importlib.import_module("yaml")
    work_root = Path("/work")
    run_root = Path("/tmp/hf_sdpo") / args.run_name
    ckpt_dir = run_root / "ckpt"
    merged_dir = run_root / "merged_vllm"
    run_root.mkdir(parents=True, exist_ok=True)

    ds_local = Path(hf_hub_download(args.dataset_repo, args.hf_dataset, repo_type="dataset", token=_token()))
    ds_copy = run_root / Path(args.hf_dataset).name
    shutil.copy2(ds_local, ds_copy)

    base_cfg = work_root / "projects/vloc_defender/configs/sdpo_inkling2_mini_r1.yaml"
    cfg = yaml.safe_load(base_cfg.read_text(encoding="utf-8"))
    cfg["model_name_or_path"] = args.base_model
    cfg["dataset"] = [str(ds_copy)]
    cfg["output_dir"] = str(ckpt_dir)
    cfg["learning_rate"] = float(args.lr)
    cfg["num_train_epochs"] = float(args.epochs)
    cfg_path = run_root / "effective_sdpo_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    log_path = run_root / "train.log"
    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "--standalone",
        str(work_root / "scripts/training/distillation/self_distill.py"),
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
        raise RuntimeError(f"Self-distillation failed with exit code {exit_code}")

    saved = sorted(
        (p for p in ckpt_dir.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[1]) if p.name.split("-")[1].isdigit() else 0,
    )
    adapter_src = ckpt_dir if (ckpt_dir / "adapter_model.safetensors").is_file() else (saved[-1] if saved else None)
    if adapter_src is None:
        raise RuntimeError(f"No adapter_model.safetensors found in {ckpt_dir}")

    export_merged = importlib.import_module("projects.vloc_defender.scripts.export_merged")
    merge_report = export_merged.export_streaming_merged(
        adapter_src, merged_dir, base_model=args.base_model, halo_root=work_root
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

    api = HfApi(token=_token())
    api.create_repo(args.repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(merged_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message=f"Upload streaming-merged {args.run_name}",
    )
    sys.stdout.write(f"UPLOADED_MODEL: {args.repo_id}\n")
    sys.stdout.flush()


def _launch_sdpo_train(args: argparse.Namespace) -> None:
    if not args.skip_bundle:
        _pack_and_upload_bundle(args.dataset_repo)
    mode_args = [
        "--run-name",
        args.run_name,
        "--base-model",
        args.base_model,
        "--dataset-repo",
        args.dataset_repo,
        "--hf-dataset",
        args.hf_dataset,
        "--repo-id",
        args.repo_id,
        "--lr",
        str(args.lr),
        "--epochs",
        str(args.epochs),
    ]
    api = HfApi(token=_token())
    job = api.run_job(
        image=HALO_HOPPER_IMAGE,
        command=_bootstrap_command("run-sdpo-train", mode_args, args.dataset_repo),
        env={
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/tmp/hf",
            "HF_DATASETS_CACHE": "/tmp/hf/datasets",
        },
        secrets={"HF_TOKEN": _token() or ""},
        flavor=args.flavor,
        timeout=args.timeout,
        name=args.run_name,
    )
    sys.stdout.write(json.dumps({"job_id": job.id, "url": job.url, "status": str(job.status)}, indent=2) + "\n")


def _run_smpo_train_container(args: argparse.Namespace) -> None:
    yaml = importlib.import_module("yaml")
    work_root = Path("/work")
    run_root = Path("/tmp/hf_smpo") / args.run_name
    ckpt_dir = run_root / "ckpt"
    merged_dir = run_root / "merged_vllm"
    run_root.mkdir(parents=True, exist_ok=True)

    ds_local = Path(hf_hub_download(args.dataset_repo, args.hf_dataset, repo_type="dataset", token=_token()))
    ds_copy = run_root / "pairs_filtered.jsonl"
    kept = 0
    with open(ds_local, encoding="utf-8") as src, open(ds_copy, "w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            cat = str(row.get("category") or "")
            if cat == "pb_anti_fp":
                continue
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1
            if cat == "pa_anti_abstain":
                dup = dict(row)
                dup["task_id"] = f"{row.get('task_id', 'pair')}_dup"
                dst.write(json.dumps(dup, ensure_ascii=False) + "\n")
                kept += 1
    sys.stdout.write(f"SMPO_PAIRS_FILTERED: kept={kept}\n")

    base_cfg = work_root / "projects/vloc_defender/configs/smpo_inkling2_mini_v1.yaml"
    cfg = yaml.safe_load(base_cfg.read_text(encoding="utf-8"))
    cfg["model_name_or_path"] = args.base_model
    cfg["dataset"] = [str(ds_copy)]
    cfg["output_dir"] = str(ckpt_dir)
    cfg["learning_rate"] = float(args.lr)
    cfg["num_train_epochs"] = float(args.epochs)
    cfg["chosen_sft_ratio"] = float(args.chosen_sft_ratio)
    cfg["target_margin"] = float(args.target_margin)
    cfg["truncation_mode"] = "keep_end"
    cfg["max_prompt_length"] = min(int(cfg.get("max_prompt_length") or 9216), 8192)
    cfg["max_length"] = min(int(cfg.get("max_length") or 10240), 9216)
    cfg["expert_parallel_size"] = 1
    cfg["gradient_accumulation_steps"] = max(int(cfg.get("gradient_accumulation_steps") or 4), 8)
    cfg_path = run_root / "effective_smpo_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    log_path = run_root / "train.log"
    cmd = [
        "torchrun",
        "--nproc_per_node=1",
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
        adapter_src, merged_dir, base_model=args.base_model, halo_root=work_root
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

    api = HfApi(token=_token())
    api.create_repo(args.repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(merged_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message=f"Upload streaming-merged {args.run_name}",
    )
    sys.stdout.write(f"UPLOADED_MODEL: {args.repo_id}\n")
    sys.stdout.flush()


def _launch_smpo_train(args: argparse.Namespace) -> None:
    if not args.skip_bundle:
        _pack_and_upload_bundle(args.dataset_repo)
    mode_args = [
        "--run-name",
        args.run_name,
        "--base-model",
        args.base_model,
        "--dataset-repo",
        args.dataset_repo,
        "--hf-dataset",
        args.hf_dataset,
        "--repo-id",
        args.repo_id,
        "--lr",
        str(args.lr),
        "--epochs",
        str(args.epochs),
        "--chosen-sft-ratio",
        str(args.chosen_sft_ratio),
        "--target-margin",
        str(args.target_margin),
    ]
    api = HfApi(token=_token())
    job = api.run_job(
        image=HALO_HOPPER_IMAGE,
        command=_bootstrap_command("run-smpo-train", mode_args, args.dataset_repo),
        env={
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/tmp/hf",
            "HF_DATASETS_CACHE": "/tmp/hf/datasets",
        },
        secrets={"HF_TOKEN": _token() or ""},
        flavor=args.flavor,
        timeout=args.timeout,
        name=args.run_name,
    )
    sys.stdout.write(json.dumps({"job_id": job.id, "url": job.url, "status": str(job.status)}, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("bundle")
    p_b.add_argument("--dataset-repo", default=DATASET_REPO)

    for name in ("launch-sft", "run-sft"):
        p = sub.add_parser(name)
        p.add_argument("--run-name", required=True)
        p.add_argument("--dataset-repo", default=DATASET_REPO)
        p.add_argument("--hf-corpus", default="phase3_artifacts/stage1_sft_corpus_v8_clean_rft.jsonl")
        p.add_argument("--repo-id", required=True)
        p.add_argument("--lr", type=float, default=4e-5)
        p.add_argument("--lora-r", type=int, default=16)
        p.add_argument("--lora-alpha", type=int, default=32)
        p.add_argument("--epochs", type=float, default=1.0)
        p.add_argument("--max-length", type=int, default=16384)
        p.add_argument("--attention-only", action="store_true")
        if name == "launch-sft":
            p.add_argument("--flavor", default="h200")
            p.add_argument("--timeout", default="2h")
            p.add_argument("--skip-bundle", action="store_true")

    for name in ("launch-eval", "run-eval"):
        p = sub.add_parser(name)
        p.add_argument("--run-tag", required=True)
        p.add_argument("--model", default=BASE_MODEL)
        p.add_argument("--dataset-repo", default=DATASET_REPO)
        p.add_argument("--split", default="fresh_2026_eval")
        p.add_argument("--temperature", type=float, default=0.0)
        p.add_argument("--frequency-penalties", default="0.0")
        p.add_argument("--workers", type=int, default=16)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--carry-reasoning", action="store_true")
        p.add_argument("--no-dspark", dest="use_dspark", action="store_false", default=True)
        p.add_argument("--run-general", action="store_true")
        p.add_argument("--run-offense", action="store_true")
        if name == "launch-eval":
            p.add_argument("--flavor", default="h200")
            p.add_argument("--timeout", default="2h")
            p.add_argument("--skip-bundle", action="store_true")

    for name in ("launch-grpo-train", "run-grpo-train"):
        p = sub.add_parser(name)
        p.add_argument("--run-name", required=True)
        p.add_argument("--base-model", default="WhiteCircleHalo/inkling2-mini-vloc-sft-v8-clean")
        p.add_argument("--dataset-repo", default=DATASET_REPO)
        p.add_argument("--hf-dataset", required=True)
        p.add_argument("--repo-id", required=True)
        p.add_argument("--lr", type=float, default=3e-5)
        p.add_argument("--kl-beta", type=float, default=0.03)
        p.add_argument("--epochs", type=float, default=1.0)
        if name == "launch-grpo-train":
            p.add_argument("--flavor", default="h200")
            p.add_argument("--timeout", default="3h")
            p.add_argument("--skip-bundle", action="store_true")

    for name in ("launch-rollouts", "run-rollouts"):
        p = sub.add_parser(name)
        p.add_argument("--run-tag", required=True)
        p.add_argument("--model", default="WhiteCircleHalo/inkling2-mini-vloc-sft-v8-clean")
        p.add_argument("--dataset-repo", default=DATASET_REPO)
        p.add_argument("--target-groups", type=int, default=140)
        p.add_argument("--max-tasks", type=int, default=0)
        p.add_argument("--group-size", type=int, default=6)
        p.add_argument("--max-prompt-tokens", type=int, default=15360)
        p.add_argument("--tier-mode", choices=("tier2_only", "mixed"), default="tier2_only")
        p.add_argument("--f-dev", type=float, default=0.1573)
        p.add_argument("--t-dev", type=float, default=0.4200)
        p.add_argument("--pa-share", type=float, default=0.55)
        p.add_argument("--shard-index", type=int, default=0)
        p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--workers", type=int, default=12)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--no-dspark", dest="use_dspark", action="store_false", default=True)
        if name == "launch-rollouts":
            p.add_argument("--flavor", default="rtx-pro-6000")
            p.add_argument("--timeout", default="2h")
            p.add_argument("--skip-bundle", action="store_true")

    for name in ("launch-sdpo-train", "run-sdpo-train"):
        p = sub.add_parser(name)
        p.add_argument("--run-name", required=True)
        p.add_argument("--base-model", default="WhiteCircleHalo/inkling2-mini-vloc-grpo-r2")
        p.add_argument("--dataset-repo", default=DATASET_REPO)
        p.add_argument("--hf-dataset", required=True)
        p.add_argument("--repo-id", required=True)
        p.add_argument("--lr", type=float, default=2e-5)
        p.add_argument("--epochs", type=float, default=2.0)
        if name == "launch-sdpo-train":
            p.add_argument("--flavor", default="h200")
            p.add_argument("--timeout", default="2h")
            p.add_argument("--skip-bundle", action="store_true")

    for name in ("launch-smpo-train", "run-smpo-train"):
        p = sub.add_parser(name)
        p.add_argument("--run-name", required=True)
        p.add_argument("--base-model", default="WhiteCircleHalo/inkling2-mini-vloc-base-grpo-r2")
        p.add_argument("--dataset-repo", default=DATASET_REPO)
        p.add_argument("--hf-dataset", required=True)
        p.add_argument("--repo-id", required=True)
        p.add_argument("--lr", type=float, default=1.5e-5)
        p.add_argument("--epochs", type=float, default=2.0)
        p.add_argument("--chosen-sft-ratio", type=float, default=0.85)
        p.add_argument("--target-margin", type=float, default=0.40)
        if name == "launch-smpo-train":
            p.add_argument("--flavor", default="h200")
            p.add_argument("--timeout", default="2h")
            p.add_argument("--skip-bundle", action="store_true")

    args = parser.parse_args()
    if args.cmd == "launch-rollouts":
        _launch_rollouts(args)
    elif args.cmd == "run-rollouts":
        _run_rollouts_container(args)
    elif args.cmd == "launch-smpo-train":
        _launch_smpo_train(args)
    elif args.cmd == "run-smpo-train":
        _run_smpo_train_container(args)
    elif args.cmd == "launch-sdpo-train":
        _launch_sdpo_train(args)
    elif args.cmd == "run-sdpo-train":
        _run_sdpo_train_container(args)
    elif args.cmd == "bundle":
        path = _pack_and_upload_bundle(args.dataset_repo)
        sys.stdout.write(f"Uploaded bundle to {args.dataset_repo}/{path}\n")
    elif args.cmd == "launch-sft":
        _launch_sft(args)
    elif args.cmd == "run-sft":
        _run_sft_container(args)
    elif args.cmd == "launch-eval":
        _launch_eval(args)
    elif args.cmd == "run-eval":
        _run_eval_container(args)
    elif args.cmd == "launch-grpo-train":
        _launch_grpo_train(args)
    elif args.cmd == "run-grpo-train":
        _run_grpo_train_container(args)


if __name__ == "__main__":
    main()
