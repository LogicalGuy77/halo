import importlib
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

_PARENTS = Path(__file__).resolve().parents
REPO_ROOT = _PARENTS[3] if len(_PARENTS) > 3 and (_PARENTS[3] / "halo").is_dir() else Path("/workspace")
VLOC_PKG = _PARENTS[1] if len(_PARENTS) > 1 and (_PARENTS[1] / "env").is_dir() else Path("/app/projects/vloc_defender")
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
DATASET_REPO = "WhiteCircleHalo/vloc-defender-phase2"
VOLUME_NAME = "halo-runs"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
COMPACT_MIXED_TARGETS = ["o_proj.linear", "gate_up_proj", "down_proj"]
ATTN_ONLY_REGEX = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"

app = modal.App("inkling-vloc-phase3-sft")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")

halo_sft_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "FLASHINFER_WORKSPACE_BASE": "/mnt/halo/cache/flashinfer",
            "TRITON_CACHE_DIR": "/mnt/halo/cache/triton",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONPATH": "/workspace",
        }
    )
    .add_local_dir(str(REPO_ROOT / "halo"), remote_path="/workspace/halo")
    .add_local_dir(str(REPO_ROOT / "scripts"), remote_path="/workspace/scripts")
    .add_local_dir(str(REPO_ROOT / "projects" / "vloc_defender"), remote_path="/workspace/projects/vloc_defender")
)

vllm_replay_image = (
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
            "FLASHINFER_WORKSPACE_BASE": "/mnt/halo/cache/flashinfer",
            "TRITON_CACHE_DIR": "/mnt/halo/cache/triton",
            "VLLM_CACHE_ROOT": "/mnt/halo/cache/vllm",
            "PYTHONPATH": "/app",
        }
    )
    .add_local_dir(str(VLOC_PKG), remote_path="/app/projects/vloc_defender")
)


def _download_sft_corpus(
    dataset_repo: str = DATASET_REPO,
    hf_filename: str = "phase2_artifacts/stage1_sft_corpus_v2_selfreplay.jsonl",
) -> Path:
    hf_hub_download = importlib.import_module("huggingface_hub").hf_hub_download
    for sub in ("hf", "hf/datasets", "cache/flashinfer", "cache/triton", "checkpoints", "datasets", "tmp"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    vol_cached = Path("/mnt/halo/datasets") / Path(hf_filename).name
    dst = Path("/tmp") / Path(hf_filename).name
    if vol_cached.is_file() and vol_cached.stat().st_size > 0:
        dst.write_bytes(vol_cached.read_bytes())
        return dst
    local_p = hf_hub_download(
        dataset_repo,
        hf_filename,
        repo_type="dataset",
        token=os.environ.get("HF_TOKEN") or None,
        cache_dir="/tmp/hf_sft",
    )
    dst.write_bytes(Path(local_p).read_bytes())
    return dst


def _extract_gsm8k_number(text: str) -> str | None:
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else None


def _chat_completion(
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float = 0.4,
    max_tokens: int = 4096,
    port: int = 8000,
) -> dict:
    requests = importlib.import_module("requests")
    payload: dict = {
        "model": BASE_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    resp = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=payload, timeout=180)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]


def _refresh_single_replay_row(row: dict) -> tuple[dict, dict]:
    source = str(row.get("source", ""))
    raw_tools = row.get("tools")
    parsed_tools = json.loads(raw_tools) if isinstance(raw_tools, str) and raw_tools.strip() else raw_tools
    orig_msgs = row["messages"]
    new_msgs: list[dict] = []
    refreshed_turns = 0
    kept_orig_turns = 0
    idx = 0

    while idx < len(orig_msgs):
        msg = orig_msgs[idx]
        if msg["role"] != "assistant":
            new_msgs.append(dict(msg))
            idx += 1
            continue

        orig_tcs = msg.get("tool_calls") or []
        if orig_tcs:
            expected_names = [tc["function"]["name"] for tc in orig_tcs]
            matched_msg = None
            for attempt in range(3):
                cand = _chat_completion(new_msgs, tools=parsed_tools, temperature=0.2 + 0.2 * attempt)
                cand_tcs = cand.get("tool_calls") or []
                cand_names = [tc["function"]["name"] for tc in cand_tcs]
                reasoning = (cand.get("reasoning_content") or cand.get("reasoning") or "").strip()
                if reasoning and sorted(cand_names) == sorted(expected_names):
                    matched_msg = {
                        "role": "assistant",
                        "content": cand.get("content") or "",
                        "reasoning_content": reasoning,
                        "tool_calls": cand_tcs,
                    }
                    break
            if matched_msg is not None:
                new_msgs.append(matched_msg)
                refreshed_turns += 1
                tool_block: list[dict] = []
                j = idx + 1
                while j < len(orig_msgs) and orig_msgs[j]["role"] == "tool":
                    tool_block.append(dict(orig_msgs[j]))
                    j += 1
                remaining = list(matched_msg["tool_calls"])
                for tmsg in tool_block:
                    tname = tmsg.get("name")
                    pick = next((k for k, c in enumerate(remaining) if c["function"]["name"] == tname), 0)
                    matched_tc = remaining.pop(pick)
                    tmsg["tool_call_id"] = matched_tc["id"]
                    new_msgs.append(tmsg)
                idx = j
                continue
            new_msgs.append(dict(msg))
            kept_orig_turns += 1
            idx += 1
            continue

        gold_num = _extract_gsm8k_number(msg.get("content", "")) if "gsm8k" in source else None
        accepted = None
        for attempt in range(3):
            cand = _chat_completion(new_msgs, tools=parsed_tools, temperature=0.2 + 0.2 * attempt)
            content = (cand.get("content") or "").strip()
            reasoning = (cand.get("reasoning_content") or cand.get("reasoning") or "").strip()
            if not content or not reasoning or cand.get("tool_calls"):
                continue
            if gold_num is not None:
                pred_num = _extract_gsm8k_number(content)
                if pred_num != gold_num:
                    continue
            accepted = {"role": "assistant", "content": content, "reasoning_content": reasoning}
            break
        if accepted is not None:
            new_msgs.append(accepted)
            refreshed_turns += 1
        else:
            new_msgs.append(dict(msg))
            kept_orig_turns += 1
        idx += 1

    out = dict(row)
    out["messages"] = new_msgs
    if refreshed_turns > 0:
        out["source"] = f"{source}:self_mini"
    return out, {"refreshed_turns": refreshed_turns, "kept_orig_turns": kept_orig_turns}


@app.function(image=vllm_replay_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3600)
def refresh_self_replay(
    dataset_repo: str = DATASET_REPO,
    upload_to_hf: bool = True,
) -> dict:
    for sub in ("hf", "cache/flashinfer", "cache/triton", "cache/vllm", "datasets", "tmp"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    src_path = _download_sft_corpus(dataset_repo, "phase2_artifacts/stage1_sft_corpus.jsonl")
    rows = [json.loads(line) for line in src_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    modal_probe = importlib.import_module("projects.vloc_defender.scripts.modal_probe")
    log_path = "/tmp/vllm_replay.log"
    proc = modal_probe._start_vllm(BASE_MODEL, port=8000, max_model_len=32768, use_dspark=True, log_path=log_path)
    out_rows: list[dict] = []
    stats = {"total_replay_rows": 0, "fully_refreshed_rows": 0, "refreshed_turns": 0, "kept_orig_turns": 0}
    try:
        modal_probe._wait_for_vllm(proc, port=8000, timeout_s=720, log_path=log_path)
        for row in rows:
            if row.get("phase") != "general_replay":
                out_rows.append(row)
                continue
            stats["total_replay_rows"] += 1
            new_row, st = _refresh_single_replay_row(row)
            stats["refreshed_turns"] += st["refreshed_turns"]
            stats["kept_orig_turns"] += st["kept_orig_turns"]
            if st["refreshed_turns"] > 0 and st["kept_orig_turns"] == 0:
                stats["fully_refreshed_rows"] += 1
            out_rows.append(new_row)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()

    vol_out = Path("/mnt/halo/datasets/stage1_sft_corpus_v2_selfreplay.jsonl")
    vol_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")
    volume.commit()

    uploaded = False
    if upload_to_hf and os.environ.get("HF_TOKEN"):
        hf_hub = importlib.import_module("huggingface_hub")
        api = hf_hub.HfApi(token=os.environ["HF_TOKEN"])
        api.upload_file(
            path_or_fileobj=str(vol_out),
            path_in_repo="phase2_artifacts/stage1_sft_corpus_v2_selfreplay.jsonl",
            repo_id=dataset_repo,
            repo_type="dataset",
            commit_message="Add self-sampled Inkling-2-Mini thinking replay Stage-1 SFT corpus",
        )
        uploaded = True

    return {"output_path": str(vol_out), "total_rows": len(out_rows), "uploaded_to_hf": uploaded, **stats}


def _build_run_config(
    base_cfg_path: Path,
    *,
    corpus_local_path: Path,
    run_name: str,
    learning_rate: float | None = None,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    max_steps: int | None = None,
    num_train_epochs: float | None = None,
    loss_type: str | None = None,
    use_liger_kernel: bool | None = None,
    compact_targets: bool = False,
    attention_only: bool = False,
    save_steps: int | None = None,
) -> tuple[Path, Path]:
    yaml = importlib.import_module("yaml")
    cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))
    cfg["dataset"] = [str(corpus_local_path)]
    ckpt_dir = Path("/mnt/halo/checkpoints") / run_name
    cfg["output_dir"] = str(ckpt_dir)
    if learning_rate is not None:
        cfg["learning_rate"] = float(learning_rate)
    if lora_r is not None and lora_r > 0:
        cfg["lora_r"] = int(lora_r)
    if lora_alpha is not None and lora_alpha > 0:
        cfg["lora_alpha"] = int(lora_alpha)
    if num_train_epochs is not None and num_train_epochs > 0:
        cfg["num_train_epochs"] = float(num_train_epochs)
    if max_steps is not None and max_steps > 0:
        cfg["max_steps"] = int(max_steps)
        cfg["save_strategy"] = "steps"
        cfg["save_steps"] = int(save_steps or max_steps)
        cfg["eval_strategy"] = "no"
    elif save_steps is not None and save_steps > 0:
        cfg["save_steps"] = int(save_steps)
        cfg["eval_steps"] = int(save_steps)
    if loss_type:
        cfg["loss_type"] = loss_type
    if use_liger_kernel is not None:
        cfg["use_liger_kernel"] = bool(use_liger_kernel)
    if attention_only:
        cfg["lora_target_modules"] = ATTN_ONLY_REGEX
        cfg["merge_expert_lora_on_save"] = False
    elif compact_targets:
        cfg["lora_target_modules"] = list(COMPACT_MIXED_TARGETS)

    run_cfg_path = Path(f"/tmp/sft_{run_name}.yaml")
    run_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return run_cfg_path, ckpt_dir


@app.function(image=halo_sft_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3600)
def run_sft_tokenization_dryrun(
    dataset_repo: str = DATASET_REPO,
    config_relpath: str = "projects/vloc_defender/configs/sft_inkling2_mini_stage1.yaml",
    hf_filename: str = "phase2_artifacts/stage1_sft_corpus_v2_selfreplay.jsonl",
) -> dict:
    corpus_path = _download_sft_corpus(dataset_repo, hf_filename)
    cfg_path, _ = _build_run_config(
        Path("/workspace") / config_relpath,
        corpus_local_path=corpus_path,
        run_name="dryrun",
    )

    transformers = importlib.import_module("transformers")
    trl = importlib.import_module("trl")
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
        args, sft_config, model_args, par_args = script_mod.parse_script_args(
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

    datasets_mod = importlib.import_module("datasets")
    raw_ds, _ = loading_mod.load_datasets_auto(args.dataset, args.test_size, args.dataset_ratio)
    train_split = (
        datasets_mod.concatenate_datasets([raw_ds[k] for k in ("train", "test") if k in raw_ds])
        if hasattr(raw_ds, "keys")
        else raw_ds
    )
    n_raw = len(train_split)

    eos_ids = turn_markers.resolve_eos_token_ids(tokenizer, hf_config, gen_config)
    render_kwargs = text_rows.text_render_kwargs(args)
    rendered_rows = [text_rows.tokenize_training_row(row, tokenizer, eos_ids, **render_kwargs) for row in train_split]

    kept = [r for r in rendered_rows if len(r["input_ids"]) <= sft_config.max_length]
    dropped = n_raw - len(kept)
    lengths = sorted(len(r["input_ids"]) for r in rendered_rows)

    collator = collator_factory.select_data_collator(
        tokenizer=tokenizer,
        packing=False,
        train_on_completions_only=args.train_on_completions_only,
        assistant_message_template=args.assistant_message_template,
        model_config=hf_config,
        generation_config=gen_config,
    )

    zero_label_rows = 0
    total_tokens = 0
    trained_tokens = 0
    thinking_rows = 0
    tool_decl_rows = 0
    tool_call_rows = 0
    system_leaked_to_labels = 0

    think_id = tokenizer.convert_tokens_to_ids("<|content_thinking|>")
    tool_inv_id = tokenizer.convert_tokens_to_ids("<|content_invoke_tool_json|>")
    user_id = tokenizer.convert_tokens_to_ids("<|message_user|>")
    tool_msg_id = tokenizer.convert_tokens_to_ids("<|message_tool|>")

    for raw_row, r in zip(train_split, rendered_rows, strict=True):
        ids = r["input_ids"]
        if think_id in ids:
            thinking_rows += 1
        if tool_inv_id in ids:
            tool_call_rows += 1
        if raw_row.get("tools"):
            decoded_head = tokenizer.decode(ids[:120], skip_special_tokens=False)
            if "tool_declare" in decoded_head:
                tool_decl_rows += 1

        batch = collator([{"input_ids": ids, "attention_mask": [1] * len(ids)}])
        labels = batch["labels"][0].tolist()
        active = sum(1 for lb in labels if lb != -100)
        if active == 0:
            zero_label_rows += 1
        total_tokens += len(ids)
        trained_tokens += active

        for tok, lb in zip(ids, labels, strict=True):
            if lb != -100 and tok in (user_id, tool_msg_id):
                system_leaked_to_labels += 1

    rows_with_tools = sum(1 for r in train_split if r.get("tools"))

    report = {
        "halo_image": HALO_IMAGE,
        "corpus": hf_filename,
        "config_validated": True,
        "lora_r": model_args.lora_r,
        "lora_alpha": model_args.lora_alpha,
        "lora_target_modules": model_args.lora_target_modules,
        "merge_expert_lora_on_save": par_args.merge_expert_lora_on_save,
        "pyarrow_loaded_rows": n_raw,
        "kept_within_max_length": len(kept),
        "dropped_over_max_length": dropped,
        "max_length": sft_config.max_length,
        "token_lengths": {
            "min": lengths[0] if lengths else 0,
            "p50": lengths[len(lengths) // 2] if lengths else 0,
            "p95": lengths[int(0.95 * (len(lengths) - 1))] if lengths else 0,
            "max": lengths[-1] if lengths else 0,
        },
        "thinking_rows_rendered": thinking_rows,
        "tool_declare_rows_rendered": tool_decl_rows,
        "rows_with_tools_expected": rows_with_tools,
        "tool_call_rows_rendered": tool_call_rows,
        "zero_label_rows": zero_label_rows,
        "non_assistant_role_tokens_unmasked": system_leaked_to_labels,
        "trained_token_fraction": round(trained_tokens / total_tokens, 4) if total_tokens else 0.0,
        "passed": (
            n_raw > 0
            and dropped == 0
            and zero_label_rows == 0
            and system_leaked_to_labels == 0
            and thinking_rows >= n_raw - 15
            and tool_decl_rows == rows_with_tools
        ),
    }
    volume.commit()
    return report


@app.function(image=halo_sft_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 3600)
def run_stage1_sft_train(
    run_name: str = "inkling2-mini-stage1-sft-exp1",
    dataset_repo: str = DATASET_REPO,
    config_relpath: str = "projects/vloc_defender/configs/sft_inkling2_mini_stage1.yaml",
    hf_filename: str = "phase2_artifacts/stage1_sft_corpus_v2_selfreplay.jsonl",
    learning_rate: float | None = None,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    max_steps: int | None = None,
    num_train_epochs: float | None = None,
    loss_type: str | None = None,
    use_liger_kernel: bool | None = None,
    compact_targets: bool = False,
    attention_only: bool = False,
    save_steps: int | None = None,
) -> dict:
    corpus_path = _download_sft_corpus(dataset_repo, hf_filename)
    run_cfg_path, ckpt_dir = _build_run_config(
        Path("/workspace") / config_relpath,
        corpus_local_path=corpus_path,
        run_name=run_name,
        learning_rate=learning_rate,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        max_steps=max_steps,
        num_train_epochs=num_train_epochs,
        loss_type=loss_type,
        use_liger_kernel=use_liger_kernel,
        compact_targets=compact_targets,
        attention_only=attention_only,
        save_steps=save_steps,
    )
    if run_name.startswith("smoke") and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    log_dir = Path("/mnt/halo/logs") / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "effective_sft_config.yaml").write_text(run_cfg_path.read_text(encoding="utf-8"), encoding="utf-8")

    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "--standalone",
        "/workspace/scripts/training/sft.py",
        str(run_cfg_path),
    ]
    log_path = log_dir / "train.log"
    exit_code = 0
    try:
        with open(log_path, "w", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(
                cmd,
                cwd="/workspace",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                log_fh.write(line)
            exit_code = proc.wait()
    finally:
        volume.commit()

    if exit_code != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:]
        raise RuntimeError(f"SFT run {run_name} failed with code {exit_code}:\n{tail}")

    saved = (
        sorted(
            (str(p) for p in ckpt_dir.glob("checkpoint-*") if p.is_dir()),
            key=lambda s: int(Path(s).name.split("-")[1]) if Path(s).name.split("-")[1].isdigit() else 0,
        )
        if ckpt_dir.is_dir()
        else []
    )
    merged_exports: dict[str, dict] = {}
    if attention_only:
        export_merged = importlib.import_module("projects.vloc_defender.scripts.export_merged")
        adapter_src = (
            ckpt_dir
            if (ckpt_dir / "adapter_model.safetensors").is_file()
            else (Path(saved[-1]) if saved else None)
        )
        if adapter_src is not None:
            export_name = "final_vllm" if adapter_src == ckpt_dir else f"{adapter_src.name}_vllm"
            merged_out = ckpt_dir / export_name
            merged_exports[export_name] = export_merged.export_streaming_merged(
                adapter_src, merged_out, base_model=BASE_MODEL, halo_root=Path("/workspace")
            )
            volume.commit()
    merged_files = sorted(p.name for p in ckpt_dir.glob("*.safetensors")) if ckpt_dir.is_dir() else []
    ckpt_merged = {
        Path(c).name: len(list(Path(c).glob("*.safetensors"))) for c in saved if Path(c).is_dir()
    }
    return {
        "run_name": run_name,
        "output_dir": str(ckpt_dir),
        "checkpoints": saved,
        "root_safetensors": len(merged_files),
        "checkpoint_safetensors": ckpt_merged,
        "streaming_merged_exports": merged_exports,
        "log_path": str(log_path),
    }


@app.function(image=halo_sft_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=1800)
def run_m1_token_forensics(
    dataset_repo: str = DATASET_REPO,
    config_relpath: str = "projects/vloc_defender/configs/sft_inkling2_mini_stage1.yaml",
    hf_filename: str = "phase2_artifacts/stage1_sft_corpus_v2_selfreplay.jsonl",
) -> dict:
    corpus_path = _download_sft_corpus(dataset_repo, hf_filename)
    run_cfg_path, _ = _build_run_config(
        Path("/workspace") / config_relpath,
        corpus_local_path=corpus_path,
        run_name="m1-forensics",
    )
    out_path = Path("/mnt/halo/logs/m1_token_forensics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "--standalone",
        "/workspace/projects/vloc_defender/scripts/sft_token_forensics.py",
        str(run_cfg_path),
        str(corpus_path),
        str(out_path),
    ]
    subprocess.run(cmd, cwd="/workspace", check=True)
    volume.commit()
    return json.loads(out_path.read_text(encoding="utf-8"))


@app.function(image=halo_sft_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=1800)
def run_m2_zero_step_export() -> dict:
    export_vllm = importlib.import_module("projects.vloc_defender.scripts.export_inkling2_vllm")
    hub_dir = export_vllm.find_hub_snapshot()
    bf16_tmp = Path("/tmp/m2_base_bf16")
    if bf16_tmp.exists():
        shutil.rmtree(bf16_tmp)
    subprocess.run(
        [
            sys.executable,
            "/workspace/scripts/after_training/convert_to_bf16.py",
            "--input_dir",
            str(hub_dir),
            "--output_dir",
            str(bf16_tmp),
            "--device_map",
            "auto",
        ],
        cwd="/workspace",
        check=True,
    )
    out_vllm = Path("/mnt/halo/checkpoints/m2-zero-step-base/vllm")
    out_vllm.parent.mkdir(parents=True, exist_ok=True)
    report = export_vllm.export_vllm_quantized_checkpoint(bf16_tmp, out_vllm, hub_dir=hub_dir)
    shutil.rmtree(bf16_tmp, ignore_errors=True)
    volume.commit()
    return report


@app.function(image=vllm_replay_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3600)
def refresh_replay_pool(
    dataset_repo: str = DATASET_REPO,
    hf_filename: str = "phase2_artifacts/general_replay_pool.jsonl",
    per_bucket: int = 70,
    out_filename: str = "general_replay_selfmini_v3.jsonl",
    workers: int = 16,
) -> dict:
    for sub in ("hf", "cache/flashinfer", "cache/triton", "cache/vllm", "datasets", "tmp"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    src_path = _download_sft_corpus(dataset_repo, hf_filename)
    rows = [json.loads(line) for line in src_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    buckets: dict[str, list[dict]] = {}
    for row in rows:
        src = str(row.get("source", ""))
        key = src.split(":")[1] if ":" in src else src
        buckets.setdefault(key, []).append(row)

    selected: list[dict] = []
    for key in sorted(buckets.keys()):
        selected.extend(buckets[key][:per_bucket])

    modal_probe = importlib.import_module("projects.vloc_defender.scripts.modal_probe")
    log_path = "/tmp/vllm_replay_pool.log"
    proc = modal_probe._start_vllm(BASE_MODEL, port=8000, max_model_len=32768, use_dspark=True, log_path=log_path)
    kept_rows: list[dict] = []
    stats = {"selected": len(selected), "fully_refreshed": 0, "dropped_partial": 0}
    try:
        modal_probe._wait_for_vllm(proc, port=8000, timeout_s=1200, log_path=log_path)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for new_row, st in pool.map(_refresh_single_replay_row, selected):
                if st["refreshed_turns"] > 0 and st["kept_orig_turns"] == 0:
                    kept_rows.append(new_row)
                    stats["fully_refreshed"] += 1
                else:
                    stats["dropped_partial"] += 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()

    vol_out = Path("/mnt/halo/datasets") / out_filename
    vol_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept_rows) + "\n", encoding="utf-8")
    volume.commit()
    return {"output_path": str(vol_out), **stats}


@app.local_entrypoint()
def main(
    action: str = "dry-run",
    run_name: str = "inkling2-mini-stage1-sft-exp1",
    dataset_repo: str = DATASET_REPO,
    config_relpath: str = "projects/vloc_defender/configs/sft_inkling2_mini_stage1.yaml",
    hf_filename: str = "phase2_artifacts/stage1_sft_corpus_v2_selfreplay.jsonl",
    learning_rate: float = 0.0,
    lora_r: int = 0,
    lora_alpha: int = 0,
    max_steps: int = 0,
    num_train_epochs: float = 0.0,
    loss_type: str = "",
    use_liger_kernel: str = "",
    compact_targets: bool = False,
    attention_only: bool = False,
    save_steps: int = 0,
    per_bucket: int = 70,
    out_filename: str = "general_replay_selfmini_v3.jsonl",
) -> None:
    if action == "refresh-replay":
        res = refresh_self_replay.remote(dataset_repo=dataset_repo)
    elif action == "refresh-replay-pool":
        res = refresh_replay_pool.remote(
            dataset_repo=dataset_repo,
            per_bucket=per_bucket,
            out_filename=out_filename,
        )
    elif action == "dry-run":
        res = run_sft_tokenization_dryrun.remote(
            dataset_repo=dataset_repo,
            config_relpath=config_relpath,
            hf_filename=hf_filename,
        )
    elif action == "m1-forensics":
        res = run_m1_token_forensics.remote(
            dataset_repo=dataset_repo,
            config_relpath=config_relpath,
            hf_filename=hf_filename,
        )
    elif action == "m2-zero-step-export":
        res = run_m2_zero_step_export.remote()
    elif action == "train":
        liger_flag: bool | None = None
        if use_liger_kernel.lower() in ("true", "1", "yes"):
            liger_flag = True
        elif use_liger_kernel.lower() in ("false", "0", "no"):
            liger_flag = False
        res = run_stage1_sft_train.remote(
            run_name=run_name,
            dataset_repo=dataset_repo,
            config_relpath=config_relpath,
            hf_filename=hf_filename,
            learning_rate=learning_rate if learning_rate > 0 else None,
            lora_r=lora_r if lora_r > 0 else None,
            lora_alpha=lora_alpha if lora_alpha > 0 else None,
            max_steps=max_steps if max_steps > 0 else None,
            num_train_epochs=num_train_epochs if num_train_epochs > 0 else None,
            loss_type=loss_type or None,
            use_liger_kernel=liger_flag,
            compact_targets=compact_targets,
            attention_only=attention_only,
            save_steps=save_steps if save_steps > 0 else None,
        )
    else:
        raise SystemExit(f"Unknown action: {action}")
    sys.stdout.write(json.dumps(res, indent=2) + "\n")
