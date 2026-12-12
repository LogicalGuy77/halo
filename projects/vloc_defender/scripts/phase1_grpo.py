"""Round-1 offline GRPO config, the 10-step smoke run, and the full epoch."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from projects.vloc_defender.scripts.grpo_smoke_decode import _render_row

P0 = "/mnt/halo/warp_runs/phase0_m50_50/merged"
JSONL = Path("/mnt/halo/phase1/grpo_round1.jsonl")
RUN = Path("/mnt/halo/grpo_runs/round1_p0")


def _load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _completion_count(rows: list[dict[str, Any]]) -> int:
    return sum(len(row["completions"]) for row in rows)


def fit_schedule(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int, int]:
    """One optimizer step per few completions, with the step count divisible by 3."""
    fitted = []
    for row in rows:
        copied = dict(row)
        copied["completions"] = list(row["completions"])
        copied["rewards"] = list(row["rewards"])
        fitted.append(copied)
    for _ in range(40):
        total = _completion_count(fitted)
        for accum in range(4, 17):
            steps = total // accum
            if total % accum == 0 and steps >= 3 and steps % 3 == 0:
                return fitted, accum, steps
        donor = max(fitted, key=lambda row: len(row["completions"]))
        if len(donor["completions"]) <= 2:
            fitted.remove(donor)
            if len(fitted) < 2:
                break
            continue
        donor["completions"].pop()
        donor["rewards"].pop()
    raise RuntimeError("could not place checkpoints at 0.33, 0.67 and 1.0 epoch")


def max_rendered_completion_tokens(rows: list[dict[str, Any]], model: str) -> int:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    longest = 1
    for row in rows:
        rendered = _render_row(
            {
                "prompt": row["prompt"],
                "completions": row["completions"],
                "rewards": row["rewards"],
                "tools": row.get("tools"),
            },
            tokenizer,
        )
        for text in rendered["completions"]:
            longest = max(longest, len(tokenizer(text, add_special_tokens=False)["input_ids"]))
    return longest


def write_configs(rows: list[dict[str, Any]], accum: int, steps: int, max_completion_length: int) -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    train_path = RUN / "train.jsonl"
    with train_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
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
        "policy_gradient_formulation": "prob_weighted",
        "min_log_prob": -3.0,
        "kl_beta": 0.03,
        "use_chunked_grpo_logprobs": True,
        "max_prompt_length": 24576,
        "max_completion_length": int(max_completion_length),
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": int(accum),
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "learning_rate": 5.0e-6,
        "weight_decay": 0.0,
        "lr_scheduler_type": "constant_with_warmup",
        "warmup_steps": 2,
        "num_train_epochs": 1.0,
        "max_grad_norm": 1.0,
        "seed": 42,
        "logging_steps": 1,
        "report_to": "none",
        "save_only_model": True,
        "save_total_limit": 4,
        "eval_strategy": "no",
    }
    smoke = dict(base)
    smoke["output_dir"] = str(RUN / "smoke")
    smoke["max_steps"] = 10
    smoke["save_strategy"] = "no"
    train = dict(base)
    train["output_dir"] = str(RUN / "ckpt")
    train["save_strategy"] = "steps"
    train["save_steps"] = steps // 3
    (RUN / "smoke.yaml").write_text(yaml.safe_dump(smoke, sort_keys=False), encoding="utf-8")
    (RUN / "train.yaml").write_text(yaml.safe_dump(train, sort_keys=False), encoding="utf-8")
    (RUN / "schedule.json").write_text(
        json.dumps(
            {
                "groups": len(rows),
                "completions": _completion_count(rows),
                "gradient_accumulation_steps": accum,
                "steps_per_epoch": steps,
                "save_steps": steps // 3,
                "max_completion_length": max_completion_length,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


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


def smoke_report(log_path: Path, exit_code: int) -> dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    values = [
        float(match)
        for match in re.findall(r"positive/pg_objective_mean['\"]?\s*[:=]\s*['\"]?([-+0-9.eE]+|nan)", text, flags=re.I)
    ]
    finite = [value for value in values if value == value]
    prompt = _section(text, "SMOKE_PAIR_PROMPT:\n", "\nSMOKE_PAIR_COMPLETION:\n")
    completion = _section(text, "SMOKE_PAIR_COMPLETION:\n", "\nSMOKE_CHECKS ")
    checks = {}
    matched = re.search(r"SMOKE_CHECKS (\{.*\})", text)
    if matched:
        checks = json.loads(matched.group(1))
    nan_in_log = bool(re.search(r"(loss|pg_objective_mean)['\"]?\s*[:=]\s*['\"]?nan\b", text, flags=re.I))
    passed = (
        exit_code == 0
        and bool(finite)
        and sum(finite) / len(finite) > 0
        and not nan_in_log
        and checks.get("tool_role_in_completion") == 0
        and checks.get("missing_eos") == 0
        and checks.get("truncated_completions") == 0
        and checks.get("rendered_source_keeps_reasoning_and_tool_call") is True
        and int(checks.get("completions_containing_reasoning_snippet") or 0) > 0
    )
    report = {
        "exit_code": exit_code,
        "passed": passed,
        "pg_objective_mean_values": finite,
        "pg_objective_mean": round(sum(finite) / len(finite), 6) if finite else None,
        "nan_in_log": nan_in_log,
        "checks": checks,
        "prompt": prompt,
        "completion": completion,
    }
    (RUN / "smoke_report.json").write_text(json.dumps(report), encoding="utf-8")
    sys.stdout.write("SMOKE_REPORT " + json.dumps({k: v for k, v in report.items() if k not in ("prompt", "completion")}) + "\n")
    return report


def _section(text: str, start: str, end: str) -> str:
    begin = text.find(start)
    if begin < 0:
        return ""
    begin += len(start)
    stop = text.find(end, begin)
    return text[begin:] if stop < 0 else text[begin:stop]


def prepare_and_smoke() -> dict[str, Any]:
    rows = _load_rows(JSONL)
    fitted, accum, steps = fit_schedule(rows)
    cap = max_rendered_completion_tokens(fitted, P0) + 8
    write_configs(fitted, accum, steps, cap)
    code = run_grpo(RUN / "smoke.yaml", RUN / "smoke.log", smoke=True)
    report = smoke_report(RUN / "smoke.log", code)
    if not report["passed"]:
        sys.stdout.write("SMOKE_STOPPED\n")
        if report.get("completion"):
            sys.stdout.write("SMOKE_DECODED_COMPLETION:\n" + report["completion"] + "\n")
    return report
