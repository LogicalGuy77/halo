import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import modal

_PARENTS = Path(__file__).resolve().parents
REPO_ROOT = _PARENTS[3] if len(_PARENTS) > 3 and (_PARENTS[3] / "halo").is_dir() else Path("/workspace")
DATASET_REPO = "WhiteCircleHalo/vloc-defender-phase2"
VOLUME_NAME = "halo-runs"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"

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


def _download_sft_corpus(dataset_repo: str = DATASET_REPO) -> Path:
    hf_hub_download = importlib.import_module("huggingface_hub").hf_hub_download
    for sub in ("hf", "hf/datasets", "cache/flashinfer", "cache/triton", "checkpoints", "tmp"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    local_p = hf_hub_download(
        dataset_repo,
        "phase2_artifacts/stage1_sft_corpus.jsonl",
        repo_type="dataset",
        token=os.environ.get("HF_TOKEN") or None,
        cache_dir="/tmp/hf_sft",
    )
    dst = Path("/tmp/stage1_sft_corpus.jsonl")
    dst.write_bytes(Path(local_p).read_bytes())
    return dst


@app.function(image=halo_sft_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=3600)
def run_sft_tokenization_dryrun(
    dataset_repo: str = DATASET_REPO,
    config_relpath: str = "projects/vloc_defender/configs/sft_inkling2_mini_stage1.yaml",
) -> dict:
    _download_sft_corpus(dataset_repo)
    cfg_path = Path("/workspace") / config_relpath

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

    security_rows = sum(1 for r in train_split if r.get("phase") in ("a", "b", "stop_and_report"))
    rows_with_tools = sum(1 for r in train_split if r.get("tools"))

    report = {
        "halo_image": HALO_IMAGE,
        "config_validated": True,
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
        "security_rows_expected": security_rows,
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
            and thinking_rows >= security_rows
            and tool_decl_rows == rows_with_tools
        ),
    }
    volume.commit()
    return report


@app.function(image=halo_sft_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 3600)
def run_stage1_sft_train(
    dataset_repo: str = DATASET_REPO,
    config_relpath: str = "projects/vloc_defender/configs/sft_inkling2_mini_stage1.yaml",
) -> dict:
    _download_sft_corpus(dataset_repo)
    cfg_path = Path("/workspace") / config_relpath
    try:
        subprocess.run(
            [sys.executable, "/workspace/scripts/training/sft.py", str(cfg_path)],
            cwd="/workspace",
            check=True,
        )
    finally:
        volume.commit()
    ckpt_root = Path("/mnt/halo/checkpoints/inkling2-mini-stage1-sft")
    saved = sorted(str(p) for p in ckpt_root.glob("checkpoint-*")) if ckpt_root.is_dir() else []
    return {"output_dir": str(ckpt_root), "checkpoints": saved}


@app.local_entrypoint()
def main(
    action: str = "dry-run",
    dataset_repo: str = DATASET_REPO,
    config_relpath: str = "projects/vloc_defender/configs/sft_inkling2_mini_stage1.yaml",
) -> None:
    if action == "dry-run":
        res = run_sft_tokenization_dryrun.remote(dataset_repo=dataset_repo, config_relpath=config_relpath)
    elif action == "train":
        res = run_stage1_sft_train.remote(dataset_repo=dataset_repo, config_relpath=config_relpath)
    else:
        raise SystemExit(f"Unknown action: {action}")
    sys.stdout.write(json.dumps(res, indent=2) + "\n")
