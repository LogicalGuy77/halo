"""Upgraded Option A: group-shuffled, 70/30 PA/PB, PA max>=0.65, reinforce, accum=32, cosine 8e-6, kl=0.02."""

import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from projects.vloc_defender.scripts.phase1_grpo import (
    P0,
    _completion_count,
    _load_rows,
    sanitize_and_measure,
)

SOURCE_PARTIAL = Path("/mnt/halo/phase1/grpo_round1_partial.jsonl")
SOURCE_BALANCED = Path("/mnt/halo/phase1/grpo_round1.jsonl")
RUN = Path("/mnt/halo/grpo_runs/option_a_p0")


def _select_and_balance_70_30(rows: list[dict[str, Any]], seed: int = 42) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    # Deduplicate by (alpha_id, phase, kind) in case partial file has retries
    seen: set[tuple[str, str, str]] = set()
    pa_rows: list[dict[str, Any]] = []
    pb_rows: list[dict[str, Any]] = []
    for row in rows:
        phase = str(row.get("phase", "")).lower()
        key = (str(row.get("alpha_id", "")), phase, str(row.get("kind", "")))
        if key in seen:
            continue
        rews = [float(x) for x in row.get("rewards") or []]
        if len(rews) < 2 or max(rews) <= min(rews):
            continue
        if phase == "a":
            if max(rews) < 0.65:
                continue
            seen.add(key)
            pa_rows.append(row)
        elif phase == "b":
            if not (max(rews) >= 0.75 and min(rews) <= 0.0):
                continue
            seen.add(key)
            pb_rows.append(row)

    # Target 70% Phase A / 30% Phase B by group count
    target_pb = int(round(len(pa_rows) * 30.0 / 70.0))
    if len(pb_rows) > target_pb:
        pb_idx = list(range(len(pb_rows)))
        rng.shuffle(pb_idx)
        pb_kept = [pb_rows[i] for i in sorted(pb_idx[:target_pb])]
        pa_kept = list(pa_rows)
    else:
        target_pa = int(round(len(pb_rows) * 70.0 / 30.0))
        pa_idx = list(range(len(pa_rows)))
        rng.shuffle(pa_idx)
        pa_kept = [pa_rows[i] for i in sorted(pa_idx[: min(len(pa_rows), target_pa)])]
        pb_kept = list(pb_rows)

    combined = pa_kept + pb_kept
    rng.shuffle(combined)
    meta = {
        "pa_candidates_ge065": len(pa_rows),
        "pb_candidates": len(pb_rows),
        "pa_kept_groups": len(pa_kept),
        "pb_kept_groups": len(pb_kept),
        "pa_kept_rows": _completion_count(pa_kept),
        "pb_kept_rows": _completion_count(pb_kept),
        "pa_pct_groups": round(100.0 * len(pa_kept) / max(1, len(combined)), 2),
        "unique_alpha_ids": len({str(r.get("alpha_id", "")) for r in combined}),
    }
    return combined, meta


def fit_schedule_option_a(rows: list[dict[str, Any]], accum: int = 32) -> tuple[list[dict[str, Any]], int, int]:
    """Fit completion count to exact multiple of accum with steps_per_epoch divisible by 4 (saves at 0.25/0.50/0.75/1.00)."""
    fitted = []
    for row in rows:
        copied = dict(row)
        copied["completions"] = list(row["completions"])
        copied["rewards"] = list(row["rewards"])
        fitted.append(copied)

    # Target largest multiple of (accum * 4) <= total completions
    unit = accum * 4
    total = _completion_count(fitted)
    if total < unit:
        raise RuntimeError(f"Need at least {unit} completions for accum={accum} and 4 quarters, got {total}")
    target = (total // unit) * unit
    to_drop = total - target
    while to_drop > 0:
        # Pop from a group with >2 completions while preserving reward spread (never pop unique max or unique min)
        donors = [r for r in fitted if len(r["completions"]) > 2]
        if not donors:
            raise RuntimeError("No eligible donor group left to align step count")
        donors.sort(key=lambda r: len(r["completions"]), reverse=True)
        popped = False
        for donor in donors:
            rews = [float(x) for x in donor["rewards"]]
            mx, mn = max(rews), min(rews)
            for idx in range(len(rews) - 1, -1, -1):
                r = rews[idx]
                if (r == mx and rews.count(mx) == 1) or (r == mn and rews.count(mn) == 1):
                    continue
                donor["completions"].pop(idx)
                donor["rewards"].pop(idx)
                to_drop -= 1
                popped = True
                break
            if popped:
                break
        if not popped:
            # Fallback: remove smallest group (drops its whole length) and recompute target
            smallest = min(fitted, key=lambda r: len(r["completions"]))
            fitted.remove(smallest)
            total = _completion_count(fitted)
            target = (total // unit) * unit
            to_drop = total - target

    steps = _completion_count(fitted) // accum
    assert _completion_count(fitted) == steps * accum and steps % 4 == 0
    return fitted, accum, steps


def write_option_a_configs(
    rows: list[dict[str, Any]], accum: int, steps: int, max_completion_length: int, meta: dict[str, Any]
) -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    train_path = RUN / "train.jsonl"
    with train_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    save_steps = steps // 4
    warmup_steps = max(1, int(round(steps * 0.08)))
    base = {
        "model_name_or_path": P0,
        "pad_token": "<|endoftext|>",
        "moe_balancing": "none",
        "use_peft": True,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.0,
        "lora_target_modules": ["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear"],
        "merge_expert_lora_on_save": False,
        "dataset": [str(train_path)],
        "tools_field": "tools",
        "dataset_num_proc": 8,
        "generate_eval_examples": False,
        "remove_unused_columns": False,
        "dataloader_drop_last": True,
        "advantage_method": "z_norm",
        "best_completion_emphasis": 0.0,
        "drop_degenerate_groups": True,
        "loss_type": "dapo",
        "policy_gradient_formulation": "reinforce",
        "min_log_prob": -3.0,
        "kl_beta": 0.02,
        "use_chunked_grpo_logprobs": True,
        "max_prompt_length": 24576,
        "max_completion_length": int(max_completion_length),
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": int(accum),
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "learning_rate": 8.0e-6,
        "weight_decay": 0.0,
        "lr_scheduler_type": "cosine",
        "warmup_steps": int(warmup_steps),
        "num_train_epochs": 1.0,
        "max_grad_norm": 1.0,
        "seed": 42,
        "logging_steps": 1,
        "report_to": "none",
        "save_only_model": True,
        "save_total_limit": 5,
        "eval_strategy": "no",
    }
    smoke = dict(base)
    smoke["output_dir"] = str(RUN / "smoke")
    smoke["max_steps"] = 3
    smoke["save_strategy"] = "no"

    train = dict(base)
    train["output_dir"] = str(RUN / "ckpt")
    train["save_strategy"] = "steps"
    train["save_steps"] = int(save_steps)

    (RUN / "smoke.yaml").write_text(yaml.safe_dump(smoke, sort_keys=False), encoding="utf-8")
    (RUN / "train.yaml").write_text(yaml.safe_dump(train, sort_keys=False), encoding="utf-8")
    schedule = {
        **meta,
        "groups": len(rows),
        "completions": _completion_count(rows),
        "gradient_accumulation_steps": accum,
        "steps_per_epoch": steps,
        "save_steps": save_steps,
        "eval_checkpoints": [save_steps * 2, save_steps * 3, save_steps * 4],
        "max_completion_length": max_completion_length,
        "policy_gradient_formulation": "reinforce",
        "lr_scheduler_type": "cosine",
        "warmup_steps": int(warmup_steps),
        "learning_rate": 8.0e-6,
        "kl_beta": 0.02,
    }
    (RUN / "schedule.json").write_text(json.dumps(schedule, indent=2), encoding="utf-8")
    sys.stdout.write("OPTION_A_SCHEDULE " + json.dumps(schedule) + "\n")
    sys.stdout.flush()


def run_grpo(config: Path, log_path: Path, *, smoke: bool) -> int:
    env = os.environ.copy()
    if smoke:
        env["HALO_SMOKE_DECODE"] = "1"
    else:
        env.pop("HALO_SMOKE_DECODE", None)
    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "--standalone",
        "/app/scripts/training/grpo/offline.py",
        str(config),
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.Popen(
            cmd, cwd="/app", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            handle.write(line)
        return proc.wait()


def prepare_smoke_and_train() -> dict[str, Any]:
    src = SOURCE_PARTIAL if SOURCE_PARTIAL.is_file() else SOURCE_BALANCED
    raw_rows = _load_rows(src)
    balanced, meta = _select_and_balance_70_30(raw_rows, seed=42)
    clean_rows, cap = sanitize_and_measure(balanced, P0, max_total_tokens=22000)
    # Re-balance strictly after sanitization so PA/PB ratio stays ~70/30
    clean_rows, meta_after = _select_and_balance_70_30(clean_rows, seed=42)
    fitted, accum, steps = fit_schedule_option_a(clean_rows, accum=32)
    write_option_a_configs(fitted, accum, steps, cap, meta_after)

    smoke_code = run_grpo(RUN / "smoke.yaml", RUN / "smoke.log", smoke=True)
    smoke_text = (RUN / "smoke.log").read_text(encoding="utf-8", errors="replace")
    nan_in_smoke = bool(re.search(r"(loss|pg_objective_mean)['\"]?\s*[:=]\s*['\"]?nan\b", smoke_text, flags=re.I))
    if smoke_code != 0 or nan_in_smoke:
        raise RuntimeError(f"Option A smoke failed: code={smoke_code}, nan={nan_in_smoke}")

    train_code = run_grpo(RUN / "train.yaml", RUN / "train.log", smoke=False)
    if train_code != 0:
        raise RuntimeError(f"Option A training failed with exit code {train_code}")
    return json.loads((RUN / "schedule.json").read_text(encoding="utf-8"))
