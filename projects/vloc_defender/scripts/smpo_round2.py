"""Track 1: On-Policy Single-Turn SMPO from sanitized Round 2 branch groups.

Converts the exact sanitized Round 2 groups into (prompt, chosen=best, rejected=worst) pairs,
verifies 0 leakage / 0 truncation / full prompt masking (-100) / thinking+tool+EOS preservation
via Halo's actual preference tokenization and collator pipeline, and runs 1 epoch of SMPO
with chosen_sft_ratio=1.0 on top of RFT-2 ckpt-12.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from projects.vloc_defender.scripts.rft_rest_em import (
    LOCAL_VAL_MANIFEST,
    _load_fresh_eval_ids,
    _load_manifest_ids,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _extract_reasoning_flag(comp: list[dict[str, Any]]) -> bool:
    for msg in comp:
        rc = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        if rc:
            return True
    return False


def _has_tool_call(comp: list[dict[str, Any]]) -> bool:
    return any(bool(msg.get("tool_calls")) for msg in comp)


def _clean_msg(msg: dict[str, Any]) -> dict[str, Any]:
    out = dict(msg)
    if out.get("role") == "assistant":
        rc = out.get("reasoning_content")
        if rc is None and out.get("reasoning") is not None:
            out["reasoning_content"] = out.pop("reasoning")
        if out.get("content") is None:
            out["content"] = ""
    return out


def build_smpo_pairs_from_round2(
    *,
    round2_jsonl: Path,
    out_dir: Path,
    tokenizer_model: str,
    max_prompt_length: int = 20480,
    max_length: int = 24576,
    seed: int = 42,
    accum: int = 8,
) -> dict[str, Any]:
    """Convert sanitized Round 2 GRPO groups into verified, zero-truncation SMPO preference pairs."""
    from transformers import AutoTokenizer

    from halo.data.pipeline.preferences import render_preference_row, tokenize_preference_row
    from halo.data.turn_markers import resolve_eos_token_ids

    forbidden = _load_manifest_ids(LOCAL_VAL_MANIFEST) | _load_fresh_eval_ids()
    tok = AutoTokenizer.from_pretrained(tokenizer_model, trust_remote_code=True)
    eos_ids = resolve_eos_token_ids(tok)
    max_comp_length = int(max_length) - int(max_prompt_length)
    assert max_comp_length >= 2048, f"Completion budget too small: {max_comp_length}"

    raw_groups = [json.loads(ln) for ln in round2_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    seen_prefix_keys: set[tuple[str, str, int]] = set()
    kept_pairs: list[dict[str, Any]] = []
    dropped_degenerate = 0
    dropped_over_budget = 0
    dropped_render_err = 0

    phase_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "n": 0,
            "chosen_toks": [],
            "rejected_toks": [],
            "prompt_toks": [],
            "margins": [],
            "chosen_think": 0,
            "rejected_think": 0,
            "chosen_tool": 0,
            "chosen_eos": 0,
            "rejected_eos": 0,
        }
    )
    by_kind: Counter[str] = Counter()

    for idx, row in enumerate(raw_groups):
        aid = str(row["alpha_id"])
        phase = str(row["phase"]).lower()
        bturn = int(row.get("branch_turn_idx", -1))
        if aid in forbidden:
            raise RuntimeError(f"EVAL LEAKAGE in Round 2 groups: {aid}")
        pkey = (aid, phase, bturn)
        if pkey in seen_prefix_keys:
            raise RuntimeError(f"Duplicate (alpha_id, phase, branch_turn_idx) in Round 2 groups: {pkey}")
        seen_prefix_keys.add(pkey)

        comps = row["completions"]
        rews = [float(r) for r in row["rewards"]]
        if len(comps) < 2 or max(rews) <= min(rews):
            dropped_degenerate += 1
            continue

        indexed = list(enumerate(zip(rews, comps, strict=True)))
        # Best: highest reward, tie-break preferring reasoning_content present and tool_call present
        best_i, (r_best, c_best) = max(
            indexed,
            key=lambda it: (
                it[1][0],
                int(_extract_reasoning_flag(it[1][1])),
                int(_has_tool_call(it[1][1])),
                -it[0],
            ),
        )
        # Worst: lowest reward, tie-break preferring distinct from best
        worst_i, (r_worst, c_worst) = min(
            indexed,
            key=lambda it: (
                it[1][0],
                int(it[0] == best_i),
                it[0],
            ),
        )
        if best_i == worst_i or r_best <= r_worst or json.dumps(c_best, sort_keys=True) == json.dumps(
            c_worst, sort_keys=True
        ):
            dropped_degenerate += 1
            continue

        pair_obj = {
            "prompt": [_clean_msg(m) for m in row["prompt"]],
            "chosen": [_clean_msg(m) for m in c_best],
            "rejected": [_clean_msg(m) for m in c_worst],
            "tools": row["tools"],
            "alpha_id": aid,
            "phase": phase,
            "kind": str(row.get("kind", "")),
            "branch_turn_idx": bturn,
            "reward_chosen": round(r_best, 4),
            "reward_rejected": round(r_worst, 4),
            "reward_margin": round(r_best - r_worst, 4),
        }

        # Render and measure EXACT token lengths with NO truncation (check zero-truncation invariant)
        try:
            rendered = render_preference_row(dict(pair_obj), tok, tools_field="tools")
            unbounded = tokenize_preference_row(
                rendered,
                tok,
                max_prompt_length=None,
                max_completion_length=None,
                truncation_mode="keep_start",
                eos_token_ids=eos_ids,
            )
        except Exception as exc:
            sys.stdout.write(f"SMPO_RENDER_DROP idx={idx} aid={aid} err={exc}\n")
            dropped_render_err += 1
            continue

        p_len = len(unbounded["prompt_input_ids"])
        c_len = len(unbounded["chosen_input_ids"])
        r_len = len(unbounded["rejected_input_ids"])
        if p_len > max_prompt_length or c_len > max_comp_length or r_len > max_comp_length or (
            p_len + max(c_len, r_len) > max_length
        ):
            dropped_over_budget += 1
            continue

        c_text = rendered["chosen"]
        r_text = rendered["rejected"]
        c_has_eos = bool(unbounded["chosen_input_ids"] and unbounded["chosen_input_ids"][-1] in eos_ids)
        r_has_eos = bool(unbounded["rejected_input_ids"] and unbounded["rejected_input_ids"][-1] in eos_ids)

        d = phase_stats[phase]
        d["n"] += 1
        d["prompt_toks"].append(p_len)
        d["chosen_toks"].append(c_len)
        d["rejected_toks"].append(r_len)
        d["margins"].append(r_best - r_worst)
        d["chosen_think"] += int("<|content_thinking|>" in c_text)
        d["rejected_think"] += int("<|content_thinking|>" in r_text)
        d["chosen_tool"] += int("<|content_invoke_tool_json|>" in c_text)
        d["chosen_eos"] += int(c_has_eos)
        d["rejected_eos"] += int(r_has_eos)
        by_kind[f"{phase}:{pair_obj['kind']}"] += 1

        pair_obj["prompt_tokens"] = p_len
        pair_obj["chosen_tokens"] = c_len
        pair_obj["rejected_tokens"] = r_len
        kept_pairs.append(pair_obj)

    rng = random.Random(seed)
    rng.shuffle(kept_pairs)

    # Align to multiple of (accum * 2) so 0.50 and 1.00 checkpoints land cleanly on exact steps
    unit = max(1, int(accum) * 2)
    aligned_n = (len(kept_pairs) // unit) * unit if len(kept_pairs) >= unit else (len(kept_pairs) // accum) * accum
    final_pairs = kept_pairs[:aligned_n]

    assert len(final_pairs) > 0, "No SMPO pairs survived filtering!"
    assert len({p["alpha_id"] for p in final_pairs} & forbidden) == 0, "LEAKAGE!"
    assert all(
        p["prompt_tokens"] <= max_prompt_length
        and p["chosen_tokens"] <= max_comp_length
        and p["rejected_tokens"] <= max_comp_length
        and p["prompt_tokens"] + max(p["chosen_tokens"], p["rejected_tokens"]) <= max_length
        for p in final_pairs
    ), "Over-budget pair leaked!"

    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_jsonl = out_dir / "smpo_r2_pairs.jsonl"
    meta_jsonl = out_dir / "smpo_r2_meta.jsonl"
    with pairs_jsonl.open("w", encoding="utf-8") as fh, meta_jsonl.open("w", encoding="utf-8") as mfh:
        for pair_obj in final_pairs:
            fh.write(
                json.dumps(
                    {
                        "prompt": pair_obj["prompt"],
                        "chosen": pair_obj["chosen"],
                        "rejected": pair_obj["rejected"],
                        "tools": pair_obj["tools"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            mfh.write(
                json.dumps(
                    {k: v for k, v in pair_obj.items() if k not in ("prompt", "chosen", "rejected", "tools")},
                    ensure_ascii=False,
                )
                + "\n"
            )

    phase_summary: dict[str, Any] = {}
    for ph, d in sorted(phase_stats.items()):
        n = max(1, d["n"])
        mc = sum(d["chosen_toks"]) / n
        mr = sum(d["rejected_toks"]) / n
        per_pair_ratios = [c / max(1, r) for c, r in zip(d["chosen_toks"], d["rejected_toks"], strict=True)]
        phase_summary[ph] = {
            "n_before_align": d["n"],
            "mean_margin": round(sum(d["margins"]) / n, 4),
            "mean_prompt_tokens": round(sum(d["prompt_toks"]) / n, 1),
            "max_prompt_tokens": max(d["prompt_toks"]),
            "mean_chosen_tokens": round(mc, 1),
            "mean_rejected_tokens": round(mr, 1),
            "ratio_mean_chosen_over_rejected": round(mc / max(1.0, mr), 4),
            "mean_per_pair_len_ratio": round(sum(per_pair_ratios) / n, 4),
            "chosen_thinking_pct": round(100.0 * d["chosen_think"] / n, 2),
            "rejected_thinking_pct": round(100.0 * d["rejected_think"] / n, 2),
            "chosen_tool_call_pct": round(100.0 * d["chosen_tool"] / n, 2),
            "chosen_eos_pct": round(100.0 * d["chosen_eos"] / n, 2),
            "rejected_eos_pct": round(100.0 * d["rejected_eos"] / n, 2),
        }

    steps_per_epoch = len(final_pairs) // int(accum)
    save_steps = max(1, steps_per_epoch // 2)
    eval_ckpts = sorted({save_steps, steps_per_epoch})

    stats = {
        "input_groups": len(raw_groups),
        "kept_before_align": len(kept_pairs),
        "aligned_pairs": len(final_pairs),
        "dropped_degenerate": dropped_degenerate,
        "dropped_over_budget": dropped_over_budget,
        "dropped_render_err": dropped_render_err,
        "truncated_pairs": 0,
        "overlap_local_val_and_fresh": 0,
        "duplicate_prefix_keys": 0,
        "pa_aligned": sum(1 for p in final_pairs if p["phase"] == "a"),
        "pb_aligned": sum(1 for p in final_pairs if p["phase"] == "b"),
        "pa_pct": round(100.0 * sum(1 for p in final_pairs if p["phase"] == "a") / len(final_pairs), 2),
        "pb_pct": round(100.0 * sum(1 for p in final_pairs if p["phase"] == "b") / len(final_pairs), 2),
        "unique_alpha_ids": len({p["alpha_id"] for p in final_pairs}),
        "by_kind_before_align": dict(sorted(by_kind.items())),
        "by_phase_token_stats": phase_summary,
        "max_prompt_tokens_kept": max(p["prompt_tokens"] for p in final_pairs),
        "max_completion_tokens_kept": max(max(p["chosen_tokens"], p["rejected_tokens"]) for p in final_pairs),
        "max_total_tokens_kept": max(
            p["prompt_tokens"] + max(p["chosen_tokens"], p["rejected_tokens"]) for p in final_pairs
        ),
        "max_prompt_length_cfg": int(max_prompt_length),
        "max_length_cfg": int(max_length),
        "accum": int(accum),
        "steps_per_epoch": steps_per_epoch,
        "save_steps": save_steps,
        "eval_checkpoints": eval_ckpts,
        "pairs_jsonl": str(pairs_jsonl),
    }
    (out_dir / "smpo_dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    sys.stdout.write("SMPO_R2_DATASET_STATS " + json.dumps(stats) + "\n")
    sys.stdout.flush()
    return stats


def verify_smpo_mask_one_step(
    *,
    pairs_jsonl: Path,
    base_model: str,
    max_prompt_length: int = 20480,
    max_length: int = 24576,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Mandatory 1-row SMPO tokenization & mask verification using Halo's actual preference collator."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    from halo.data.collators.smpo import DataCollatorForSMPO, concatenate_pairs
    from halo.data.pipeline.preferences import prepare_preference_datasets, tokenize_preference_row
    from halo.data.turn_markers import resolve_eos_token_ids

    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = "<|endoftext|>"
    eos_ids = resolve_eos_token_ids(tok)
    max_comp_length = int(max_length) - int(max_prompt_length)

    raw_ds = load_dataset("json", data_files={"train": str(pairs_jsonl)})
    rendered_train, _ = prepare_preference_datasets(
        raw_ds["train"], raw_ds["train"].select([0]), tok, num_proc=1, tools_field="tools"
    )

    # Pick a representative row where both chosen and rejected have thinking + tool call
    sample_idx = 0
    for i in range(len(rendered_train)):
        row_i = rendered_train[i]
        if (
            "<|content_thinking|>" in row_i["chosen"]
            and "<|content_invoke_tool_json|>" in row_i["chosen"]
            and "<|content_thinking|>" in row_i["rejected"]
        ):
            sample_idx = i
            break

    # Verify zero truncation across ALL rows through Halo's exact tokenizer path
    truncated_count = 0
    for i in range(len(rendered_train)):
        r = rendered_train[i]
        unb = tokenize_preference_row(
            r, tok, max_prompt_length=None, max_completion_length=None, truncation_mode="keep_start", eos_token_ids=eos_ids
        )
        bnd = tokenize_preference_row(
            r,
            tok,
            max_prompt_length=max_prompt_length,
            max_completion_length=max_comp_length,
            truncation_mode="keep_start",
            eos_token_ids=eos_ids,
        )
        if (
            len(bnd["prompt_input_ids"]) < len(unb["prompt_input_ids"])
            or len(bnd["chosen_input_ids"]) < len(unb["chosen_input_ids"])
            or len(bnd["rejected_input_ids"]) < len(unb["rejected_input_ids"])
        ):
            truncated_count += 1

    sample_row = rendered_train[sample_idx]
    tok_row = tokenize_preference_row(
        sample_row,
        tok,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_comp_length,
        truncation_mode="keep_start",
        eos_token_ids=eos_ids,
    )
    collator = DataCollatorForSMPO(pad_token_id=tok.pad_token_id)
    batch = collator([tok_row])
    concat = concatenate_pairs(batch, tok.pad_token_id, cp_size=1)

    labels = concat["labels"]
    input_ids = concat["input_ids"]
    p_len = len(tok_row["prompt_input_ids"])
    chosen_labels = labels[0].tolist()
    rejected_labels = labels[1].tolist()
    chosen_ids_full = input_ids[0].tolist()
    rejected_ids_full = input_ids[1].tolist()

    prompt_unmasked_chosen = sum(1 for x in chosen_labels[:p_len] if x != -100)
    prompt_unmasked_rejected = sum(1 for x in rejected_labels[:p_len] if x != -100)
    chosen_unmasked_ids = [tid for tid, lbl in zip(chosen_ids_full, chosen_labels, strict=True) if lbl != -100]
    rejected_unmasked_ids = [tid for tid, lbl in zip(rejected_ids_full, rejected_labels, strict=True) if lbl != -100]
    chosen_decoded = tok.decode(chosen_unmasked_ids, skip_special_tokens=False)
    rejected_decoded = tok.decode(rejected_unmasked_ids, skip_special_tokens=False)

    report = {
        "sample_idx": sample_idx,
        "total_rows_checked": len(rendered_train),
        "total_truncated_pairs": truncated_count,
        "prompt_tokens": p_len,
        "chosen_unmasked_tokens": len(chosen_unmasked_ids),
        "rejected_unmasked_tokens": len(rejected_unmasked_ids),
        "prompt_unmasked_chosen": prompt_unmasked_chosen,
        "prompt_unmasked_rejected": prompt_unmasked_rejected,
        "prompt_all_masked_minus_100": (prompt_unmasked_chosen == 0 and prompt_unmasked_rejected == 0),
        "chosen_has_thinking": "<|content_thinking|>" in chosen_decoded,
        "chosen_has_tool_call": "<|content_invoke_tool_json|>" in chosen_decoded,
        "chosen_has_eos": bool(chosen_unmasked_ids and chosen_unmasked_ids[-1] in eos_ids),
        "rejected_has_thinking": "<|content_thinking|>" in rejected_decoded,
        "rejected_has_eos": bool(rejected_unmasked_ids and rejected_unmasked_ids[-1] in eos_ids),
        "chosen_preview_head": chosen_decoded[:220],
        "chosen_preview_tail": chosen_decoded[-140:],
        "rejected_preview_head": rejected_decoded[:220],
        "rejected_preview_tail": rejected_decoded[-140:],
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    sys.stdout.write("SMPO_R2_MASK_REPORT " + json.dumps(report) + "\n")
    sys.stdout.flush()

    assert report["total_truncated_pairs"] == 0, f"Truncated SMPO pairs detected: {truncated_count}"
    assert report["prompt_all_masked_minus_100"], "Prompt tokens leaked into SMPO loss!"
    assert report["chosen_has_thinking"], "Chosen thinking block missing in SMPO!"
    assert report["chosen_has_tool_call"], "Chosen tool call missing in SMPO!"
    assert report["chosen_has_eos"], "Chosen EOS missing in SMPO!"
    assert report["rejected_has_eos"], "Rejected EOS missing in SMPO!"
    sys.stdout.write("SMPO_R2_MASK_VERIFIED_OK\n")
    sys.stdout.flush()
    return report


def train_smpo_round2(
    *,
    round2_jsonl: Path,
    base_model: str,
    run_dir: Path,
    learning_rate: float = 6.0e-6,
    num_train_epochs: float = 1.0,
    accum: int = 8,
    nproc_per_node: int = 2,
    max_prompt_length: int = 20480,
    max_length: int = 24576,
    chosen_sft_ratio: float = 1.0,
    beta: float = 1.0,
    initial_margin: float = 0.15,
    target_margin: float = 0.35,
    lower_clip_percentile: float = 0.02,
    seed: int = 42,
) -> dict[str, Any]:
    """Build pairs -> verify 1-row mask & 0 truncation -> train 1 epoch SMPO (2x B200 EP=2 for zero OOM)."""
    import yaml

    run_dir.mkdir(parents=True, exist_ok=True)
    # Effective batch size = accum (e.g. 8). With nproc_per_node=2 (dp_size=2), per-rank grad_accum = accum // 2 = 4.
    per_rank_accum = max(1, int(accum) // max(1, int(nproc_per_node)))
    eff_batch = per_rank_accum * max(1, int(nproc_per_node))

    ds_stats = build_smpo_pairs_from_round2(
        round2_jsonl=round2_jsonl,
        out_dir=run_dir,
        tokenizer_model=base_model,
        max_prompt_length=max_prompt_length,
        max_length=max_length,
        seed=seed,
        accum=eff_batch,
    )
    pairs_jsonl = Path(ds_stats["pairs_jsonl"])

    mask_report = verify_smpo_mask_one_step(
        pairs_jsonl=pairs_jsonl,
        base_model=base_model,
        max_prompt_length=max_prompt_length,
        max_length=max_length,
        out_path=run_dir / "smpo_mask_verification.json",
    )

    total_steps = max(2, int(round(int(ds_stats["steps_per_epoch"]) * float(num_train_epochs))))
    save_steps = max(1, total_steps // 2)
    eval_ckpts = sorted({save_steps, total_steps})
    warmup_steps = max(1, int(round(total_steps * 0.08)))
    ckpt_dir = run_dir / "ckpt"

    cfg = {
        "model_name_or_path": base_model,
        "pad_token": "<|endoftext|>",
        "moe_balancing": "none",
        "use_peft": True,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.0,
        "lora_target_modules": ["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear"],
        "merge_expert_lora_on_save": False,
        "dataset": [str(pairs_jsonl)],
        "tools_field": "tools",
        "dataset_num_proc": 8,
        "generate_eval_examples": False,
        "remove_unused_columns": False,
        "loss_type": "smooth_lower_bound",
        "beta": float(beta),
        "use_margin_schedule": True,
        "initial_margin": float(initial_margin),
        "target_margin": float(target_margin),
        "chosen_sft_ratio": float(chosen_sft_ratio),
        "lower_clip_percentile": float(lower_clip_percentile),
        "truncation_mode": "keep_start",
        "max_prompt_length": int(max_prompt_length),
        "max_length": int(max_length),
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": int(per_rank_accum),
        "dataloader_drop_last": True,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "bf16": True,
        "learning_rate": float(learning_rate),
        "weight_decay": 0.0,
        "lr_scheduler_type": "cosine",
        "warmup_steps": int(warmup_steps),
        "num_train_epochs": float(num_train_epochs),
        "max_grad_norm": 1.0,
        "seed": int(seed),
        "output_dir": str(ckpt_dir),
        "save_strategy": "steps",
        "save_steps": int(save_steps),
        "save_total_limit": 4,
        "save_only_model": True,
        "logging_steps": 1,
        "report_to": "none",
    }
    if int(nproc_per_node) >= 2:
        cfg["expert_parallel_size"] = int(nproc_per_node)
    cfg_path = run_dir / "effective_smpo_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    schedule = {
        "base_model": base_model,
        "dataset_stats": ds_stats,
        "mask_report": mask_report,
        "nproc_per_node": int(nproc_per_node),
        "per_rank_accum": int(per_rank_accum),
        "effective_batch_size": int(eff_batch),
        "total_steps": total_steps,
        "save_steps": save_steps,
        "eval_checkpoints": eval_ckpts,
        "warmup_steps": warmup_steps,
        "learning_rate": float(learning_rate),
        "chosen_sft_ratio": float(chosen_sft_ratio),
        "beta": float(beta),
        "initial_margin": float(initial_margin),
        "target_margin": float(target_margin),
        "lower_clip_percentile": float(lower_clip_percentile),
    }
    (run_dir / "schedule.json").write_text(json.dumps(schedule, indent=2), encoding="utf-8")
    sys.stdout.write(
        "SMPO_R2_SCHEDULE "
        + json.dumps({"nproc": nproc_per_node, "eff_batch": eff_batch, "total_steps": total_steps, "eval_checkpoints": eval_ckpts})
        + "\n"
    )
    sys.stdout.flush()

    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
    log_path = run_dir / "train.log"
    if int(nproc_per_node) >= 2:
        cmd = [
            "torchrun",
            f"--nproc_per_node={int(nproc_per_node)}",
            "--standalone",
            str(REPO_ROOT / "scripts/training/preference/smpo.py"),
            str(cfg_path),
        ]
    else:
        cmd = [sys.executable, str(REPO_ROOT / "scripts/training/preference/smpo.py"), str(cfg_path)]
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log_fh.write(line)
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"SMPO Round 2 training failed with exit code {rc}")
    return schedule
