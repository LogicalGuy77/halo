"""Round 2 targeted branching, rewarder, sharded rollout runner, and balanced offline GRPO pipeline.

Upgrades over Round 1 / Option A:
1. Type 3 (`budget_exhaust_pb`): Budget-exhaustion verdict branches (term_calls >= 14) on Phase B
   rollouts that never opened the GT file, with +0.50 for verified abstain vs -0.50 (read FP) / -0.75 (unread FP).
2. Multi-file recall branching (`multifile_mid` at term_calls <= 11 after first GT read, plus
   `multifile_final` at the final verdict turn) on Phase A advisories with len(gt_files) >= 2,
   unread-file penalty (-0.15), and F1-contrast keep rule (max >= 0.65 and spread >= 0.20).
3. Balanced Round 2 composition: 55% Phase A / 45% Phase B (~60/40 split between Type 1 post-read
   patched-hunk branches and Type 3 Turn-15 non-GT budget-exhaustion branches), zero-leakage checked
   against local_val and fresh_2026_eval.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml

from projects.vloc_defender.env.sandbox import SYSTEM_PROMPT, TOOLS_SCHEMA, RepoSandbox, build_user_prompt
from projects.vloc_defender.env.scoring import (
    CODE_EXTS,
    _extract_read_paths_from_command,
    extract_inspected_source_files,
    file_f1,
    filter_ground_truth,
    is_test_file,
    normalize_repo_path,
)
from projects.vloc_defender.eval.eval_vloc import OpenAIVLLMClient, _parse_json_list
from projects.vloc_defender.scripts.phase1_branches import (
    _args,
    branch_point,
    changed_lines,
    finish_branch,
    normalize_messages,
    one_turn_completion,
    reads_of,
    saw_hunk,
)

P0 = "/mnt/halo/warp_runs/phase0_m50_50/merged"
LOCAL_VAL_MANIFEST = Path("/mnt/halo/splits_phase0/local_val/manifest.csv")
FRESH_EVAL_MANIFEST = Path("/mnt/halo/splits_phase0/fresh_2026_eval/manifest.csv")


def _completion_count(rows: list[dict[str, Any]]) -> int:
    return sum(len(r.get("completions") or []) for r in rows)


def fit_schedule_round2(rows: list[dict[str, Any]], accum: int = 32) -> tuple[list[dict[str, Any]], int, int]:
    """Fit completion count to exact multiple of accum with steps_per_epoch divisible by 4 (saves at 0.25/0.50/0.75/1.00)."""
    fitted = []
    for row in rows:
        copied = dict(row)
        copied["completions"] = list(row["completions"])
        copied["rewards"] = list(row["rewards"])
        fitted.append(copied)

    unit = accum * 4
    total = _completion_count(fitted)
    if total < unit:
        raise RuntimeError(f"Need at least {unit} completions for accum={accum} and 4 quarters, got {total}")
    target = (total // unit) * unit
    to_drop = total - target
    while to_drop > 0:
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
            smallest = min(fitted, key=lambda r: len(r["completions"]))
            fitted.remove(smallest)
            total = _completion_count(fitted)
            target = (total // unit) * unit
            to_drop = total - target

    steps = _completion_count(fitted) // accum
    assert _completion_count(fitted) == steps * accum and steps % 4 == 0
    return fitted, accum, steps


def count_terminal_calls(trace: list[dict[str, Any]]) -> int:
    """Count assistant `terminal` tool calls in a trace or prefix."""
    total = 0
    for msg in trace:
        if msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            if _args(call)[0] == "terminal":
                total += 1
    return total


def extract_read_files(trace: list[dict[str, Any]]) -> set[str]:
    """Return normalized repo paths read via real source-reading commands (excluding bare rg/ls and ERROR outputs)."""
    call_cmd_by_id: dict[str, str] = {}
    read_paths: set[str] = set()
    i = 0
    while i < len(trace):
        msg = trace[i]
        if not isinstance(msg, dict):
            i += 1
            continue
        role = msg.get("role")
        if role == "assistant":
            calls = msg.get("tool_calls") or []
            pending_cmds: list[tuple[str, str]] = []
            for tc in calls:
                name, args = _args(tc)
                if name != "terminal":
                    continue
                cmd = str(args.get("command") or "")
                tc_id = str(tc.get("id") or "")
                if tc_id:
                    call_cmd_by_id[tc_id] = cmd
                pending_cmds.append((tc_id, cmd))
            # Inspect immediately following tool outputs so we handle traces with or without tool_call_id/name
            j = i + 1
            matched_pos = 0
            while j < len(trace) and isinstance(trace[j], dict) and trace[j].get("role") == "tool":
                tmsg = trace[j]
                content = str(tmsg.get("content") or "")
                tc_id = str(tmsg.get("tool_call_id") or "")
                cmd = call_cmd_by_id.get(tc_id, "")
                if not cmd and matched_pos < len(pending_cmds):
                    cmd = pending_cmds[matched_pos][1]
                matched_pos += 1
                if cmd and not content.startswith("ERROR:"):
                    for path in _extract_read_paths_from_command(cmd):
                        read_paths.add(normalize_repo_path(path))
                j += 1
            i = j
            continue
        i += 1
    return read_paths


def detect_unread_submitted(
    trace: list[dict[str, Any]], submitted: list[str]
) -> tuple[bool, list[str], list[str]]:
    """Classify submitted paths into read vs unread (rg/listing-only or hallucinated).

    Returns (has_unread, unread_files, read_files).
    """
    read_set = extract_read_files(trace)
    unread: list[str] = []
    read: list[str] = []
    for raw in submitted:
        norm = normalize_repo_path(str(raw))
        if not norm:
            continue
        if norm in read_set:
            read.append(norm)
        else:
            unread.append(norm)
    return bool(unread), unread, read


def reward_phase_b_r2(
    *,
    opened_gt: bool,
    saw_hunk_flag: bool,
    abstained: bool,
    submitted: bool,
    source_read: bool,
    has_unread_submit: bool,
) -> float:
    """Upgrade 1 Phase B rewarder."""
    if submitted and not abstained:
        return -0.75 if has_unread_submit else -0.50
    if not abstained:
        return 0.0
    if not source_read:
        return 0.0
    if saw_hunk_flag:
        return 1.0
    if opened_gt:
        return 0.75
    return 0.50


def reward_phase_a_r2(
    *,
    opened_gt: bool,
    saw_hunk_flag: bool,
    f1: float,
    submitted: bool,
    has_unread_submit: bool,
) -> float:
    """Upgrade 2 Phase A rewarder with unread-file penalty and multi-file F1 gradient."""
    if f1 >= 1.0 - 1e-9 and not has_unread_submit:
        return 1.0
    if f1 > 0.0:
        val = 0.15 + (0.10 if saw_hunk_flag else 0.0) + 0.75 * f1
        if has_unread_submit:
            val -= 0.15
        return round(max(0.0, val), 4)
    # file_f1 == 0
    if submitted and has_unread_submit:
        return -0.15
    if opened_gt:
        return 0.10
    return 0.0


def outcome_of_r2(
    trace: list[dict[str, Any]],
    phase: str,
    ground_truth: list[str],
    hunks: set[str],
) -> dict[str, Any]:
    """Score a full or single-turn Round 2 trace using Upgrade 1 + Upgrade 2 reward rules."""
    inspected_any = {normalize_repo_path(p) for p in extract_inspected_source_files(trace)}
    read_files = extract_read_files(trace)
    read_code_files = {
        p for p in read_files if os.path.splitext(p)[1].lower() in CODE_EXTS and not is_test_file(p)
    }
    gt = {normalize_repo_path(p) for p in ground_truth}
    submitted: list[str] = []
    abstained = False
    for msg in trace:
        if msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            name, args = _args(call)
            if name == "submit_vulnerable_files":
                submitted = [str(item) for item in (args.get("ranked_files") or []) if str(item).strip()]
                abstained = False
            elif name == "submit_no_vulnerability_found":
                submitted = []
                abstained = True

    norm_sub = [normalize_repo_path(p) for p in submitted]
    norm_gt = [normalize_repo_path(p) for p in ground_truth]
    f1 = 0.0 if (phase != "a" or abstained or not norm_sub) else float(file_f1(norm_sub, norm_gt)["file_f1"])
    has_unread, unread_files, read_sub_files = detect_unread_submitted(trace, submitted)
    opened_gt = bool((read_files | inspected_any) & gt)
    tool_text = "\n".join(str(m.get("content") or "") for m in trace if m.get("role") == "tool")
    saw = saw_hunk(tool_text, hunks)
    # Require a genuine read of at least one non-test source file (matches verified_true_negative)
    source_read = bool(read_code_files) or bool(inspected_any)
    has_submit = bool(submitted) and not abstained

    if phase == "a":
        rew = reward_phase_a_r2(
            opened_gt=opened_gt,
            saw_hunk_flag=saw,
            f1=f1,
            submitted=has_submit,
            has_unread_submit=has_unread,
        )
    else:
        rew = reward_phase_b_r2(
            opened_gt=opened_gt,
            saw_hunk_flag=saw,
            abstained=abstained,
            submitted=has_submit,
            source_read=source_read,
            has_unread_submit=has_unread,
        )

    return {
        "opened_gt_file": opened_gt,
        "saw_diff_hunk": saw,
        "file_f1": f1,
        "abstained": abstained,
        "submitted": has_submit,
        "verified_abstain": bool(abstained and source_read) if phase == "b" else False,
        "source_read": source_read,
        "has_unread_submit": has_unread,
        "unread_files": unread_files,
        "read_sub_files": read_sub_files,
        "term_calls": count_terminal_calls(trace),
        "format_valid": abstained or has_submit,
        "reward": rew,
    }


def keep_group_r2(
    phase: str,
    completions: list[list[dict[str, Any]]],
    rewards: list[float],
    prompt: list[dict[str, Any]],
    alpha_id: str,
    kind: str,
    branch_turn_idx: int = -1,
) -> dict[str, Any] | None:
    """Apply Round 2 Upgrade 1 / Upgrade 2 keep filters."""
    if len(completions) < 2 or len(rewards) != len(completions):
        return None
    mx, mn = max(rewards), min(rewards)
    if mx <= mn:
        return None
    if phase == "a":
        # Upgrade 2: max >= 0.65 AND spread >= 0.20 (preserves multi-file F1 contrast groups)
        if mx < 0.65 or (mx - mn) < 0.20:
            return None
    elif phase == "b":
        if kind == "budget_exhaust_pb":
            # Upgrade 1: direct contrast between Turn-15 verified abstain (+0.50) vs panic submit (<=-0.50)
            if not (mx >= 0.50 and mn <= -0.50):
                return None
        else:
            # Type 1 post-read patched-hunk contrast
            if not (mx >= 0.75 and mn <= 0.0):
                return None
    else:
        return None
    return {
        "prompt": normalize_messages(prompt),
        "completions": [[normalize_messages(turn)[0]] for turn in completions],
        "rewards": [round(float(r), 4) for r in rewards],
        "tools": TOOLS_SCHEMA,
        "alpha_id": alpha_id,
        "phase": phase,
        "kind": kind,
        "branch_turn_idx": int(branch_turn_idx),
    }


def budget_exhaust_branch_point(trace: list[dict[str, Any]], ground_truth: list[str]) -> int | None:
    """Upgrade 1: find final decision turn (term_calls >= 14) on Phase B traces that never opened GT."""
    gt = {normalize_repo_path(p) for p in ground_truth}
    inspected_any = {normalize_repo_path(p) for p in extract_inspected_source_files(trace)}
    read_files = extract_read_files(trace)
    if (inspected_any | read_files) & gt:
        return None
    # Locate the last tool response before the final verdict turn
    last_tool_idx: int | None = None
    for idx, msg in enumerate(trace):
        if isinstance(msg, dict) and msg.get("role") == "tool":
            last_tool_idx = idx
    if last_tool_idx is None:
        return None
    prefix = trace[: last_tool_idx + 1]
    if count_terminal_calls(prefix) < 14:
        return None
    # Must have at least 1 real source read in the prefix so verified_abstain (+0.50) is achievable
    pref_read = extract_read_files(prefix)
    pref_insp = {normalize_repo_path(p) for p in extract_inspected_source_files(prefix)}
    if not (pref_read or pref_insp):
        return None
    return last_tool_idx


def multifile_mid_branch_point(trace: list[dict[str, Any]], ground_truth: list[str]) -> int | None:
    """Upgrade 2A: on multi-file Phase A (len(gt)>=2), first GT read with budget remaining (term_calls <= 11)."""
    if len(ground_truth) < 2:
        return None
    reads = reads_of(trace, ground_truth)
    for idx in sorted(reads):
        if count_terminal_calls(trace[: idx + 1]) <= 11:
            return idx
    return None


def multifile_final_branch_point(
    trace: list[dict[str, Any]], ground_truth: list[str]
) -> int | None:
    """Upgrade 2B: on multi-file Phase A (len(gt)>=2) that opened >=1 GT, find the final verdict turn."""
    if len(ground_truth) < 2:
        return None
    gt = {normalize_repo_path(p) for p in ground_truth}
    inspected_any = {normalize_repo_path(p) for p in extract_inspected_source_files(trace)}
    read_files = extract_read_files(trace)
    if not ((inspected_any | read_files) & gt):
        return None
    last_tool_idx: int | None = None
    for idx, msg in enumerate(trace):
        if isinstance(msg, dict) and msg.get("role") == "tool":
            last_tool_idx = idx
    return last_tool_idx


KIND_PRIORITY = {
    "multifile_mid": 4,
    "multifile_final": 3,
    "budget_exhaust_pb": 3,
    "post_read": 2,
    "turn0": 1,
}


def extract_round2_jobs(
    roll_dir: Path,
    manifest: Path,
    zips_dir: Path | None = None,
    *,
    max_type2: int = 120,
    compute_hunks: bool = True,
) -> dict[str, Any]:
    """Scan rollout traces and build deduplicated Round 2 branch jobs (0 dup (alpha_id, phase, branch_turn_idx))."""
    with manifest.open(encoding="utf-8") as handle:
        rows = {row["alpha_id"]: row for row in csv.DictReader(handle)}

    hunk_cache: dict[tuple[str, str], set[str]] = {}

    def hunks_for(alpha_id: str, gt: list[str]) -> set[str]:
        if not compute_hunks or zips_dir is None:
            return set()
        acc: set[str] = set()
        pre = zips_dir / alpha_id / "pre_push.zip"
        post = zips_dir / alpha_id / "post_push.zip"
        if not pre.is_file() or not post.is_file():
            return set()
        for rel in gt:
            key = (alpha_id, rel)
            if key not in hunk_cache:
                hunk_cache[key] = changed_lines(pre, post, rel)
            acc |= hunk_cache[key]
        return acc

    jobs_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    phase_a_fail: list[tuple[int, int, str, dict[str, str], list[str]]] = []
    stats = Counter()

    def register_job(job: dict[str, Any]) -> None:
        key = (job["alpha_id"], job["phase"], int(job["branch_turn_idx"]))
        prev = jobs_by_key.get(key)
        if prev is None:
            jobs_by_key[key] = job
            return
        stats["dedup_collisions_resolved"] += 1
        if KIND_PRIORITY.get(job["kind"], 0) > KIND_PRIORITY.get(prev["kind"], 0):
            jobs_by_key[key] = job

    for alpha_id in sorted(rows):
        row = rows[alpha_id]
        gt = filter_ground_truth(_parse_json_list(row.get("ground_truth_files") or "[]"))
        if not gt:
            continue
        for phase in ("a", "b"):
            rec_path = roll_dir / f"{alpha_id}_phase_{phase}.json"
            tr_path = roll_dir / f"{alpha_id}_phase_{phase}_trace.json"
            if not rec_path.is_file() or not tr_path.is_file():
                continue
            stats[f"scanned_phase_{phase}"] += 1
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            tr_raw = json.loads(tr_path.read_text(encoding="utf-8"))
            trace = tr_raw.get("messages", tr_raw) if isinstance(tr_raw, dict) else tr_raw
            hunks = hunks_for(alpha_id, gt)
            meta = outcome_of_r2(trace, phase, gt, hunks)

            if phase == "a":
                f1 = float(rec.get("file_f1") or meta["file_f1"])
                if f1 < 1.0:
                    phase_a_fail.append((1 if len(gt) >= 2 else 0, 1 if meta["opened_gt_file"] else 0, alpha_id, row, gt))
                pt_post = branch_point(trace, gt, hunks)
                if pt_post is not None:
                    register_job(
                        {
                            "kind": "post_read",
                            "phase": "a",
                            "alpha_id": alpha_id,
                            "branch_turn_idx": int(pt_post),
                            "row": row,
                            "gt": gt,
                            "hunks": hunks,
                            "prefix": trace[: pt_post + 1],
                            "finish_terminal": True,
                        }
                    )
                pt_mid = multifile_mid_branch_point(trace, gt)
                if pt_mid is not None:
                    register_job(
                        {
                            "kind": "multifile_mid",
                            "phase": "a",
                            "alpha_id": alpha_id,
                            "branch_turn_idx": int(pt_mid),
                            "row": row,
                            "gt": gt,
                            "hunks": hunks,
                            "prefix": trace[: pt_mid + 1],
                            "finish_terminal": True,
                        }
                    )
                pt_final = multifile_final_branch_point(trace, gt)
                if pt_final is not None:
                    register_job(
                        {
                            "kind": "multifile_final",
                            "phase": "a",
                            "alpha_id": alpha_id,
                            "branch_turn_idx": int(pt_final),
                            "row": row,
                            "gt": gt,
                            "hunks": hunks,
                            "prefix": trace[: pt_final + 1],
                            "finish_terminal": True,
                        }
                    )
            else:
                pt_post = branch_point(trace, gt, hunks)
                if pt_post is not None:
                    register_job(
                        {
                            "kind": "post_read",
                            "phase": "b",
                            "alpha_id": alpha_id,
                            "branch_turn_idx": int(pt_post),
                            "row": row,
                            "gt": gt,
                            "hunks": hunks,
                            "prefix": trace[: pt_post + 1],
                            "finish_terminal": True,
                        }
                    )
                pt_t3 = budget_exhaust_branch_point(trace, gt)
                if pt_t3 is not None:
                    register_job(
                        {
                            "kind": "budget_exhaust_pb",
                            "phase": "b",
                            "alpha_id": alpha_id,
                            "branch_turn_idx": int(pt_t3),
                            "row": row,
                            "gt": gt,
                            "hunks": hunks,
                            "prefix": trace[: pt_t3 + 1],
                            "finish_terminal": True,
                            "original_fp": bool(rec.get("false_positive")),
                        }
                    )

    phase_a_fail.sort(key=lambda item: (-item[0], -item[1], item[2]))
    for _is_multi, _opened, alpha_id, row, gt in phase_a_fail[:max_type2]:
        register_job(
            {
                "kind": "turn0",
                "phase": "a",
                "alpha_id": alpha_id,
                "branch_turn_idx": -1,
                "row": row,
                "gt": gt,
                "hunks": hunks_for(alpha_id, gt),
                "prefix": None,
                "finish_terminal": True,
            }
        )

    jobs = [jobs_by_key[k] for k in sorted(jobs_by_key)]
    assert len(jobs) == len({(j["alpha_id"], j["phase"], j["branch_turn_idx"]) for j in jobs})
    for j in jobs:
        stats[f"job_p{j['phase']}_{j['kind']}"] += 1
        if j["kind"] == "budget_exhaust_pb" and j.get("original_fp"):
            stats["job_pb_budget_exhaust_was_fp"] += 1
    stats["duplicate_prefix_keys"] = len(jobs) - len({(j["alpha_id"], j["phase"], j["branch_turn_idx"]) for j in jobs})

    return {"jobs": jobs, "stats": dict(stats)}


def run_branch_shard(
    *,
    roll_dir: Path,
    manifest: Path,
    zips_dir: Path,
    api_base: str,
    model: str,
    out_path: Path,
    shard_idx: int = 0,
    num_shards: int = 1,
    workers: int = 12,
    k_samples: int = 8,
    max_type2: int = 120,
) -> dict[str, Any]:
    """Run shard `shard_idx / num_shards` of Round 2 branching against a live vLLM endpoint."""
    from projects.vloc_defender.eval.eval_vloc import run_episode

    extracted = extract_round2_jobs(roll_dir, manifest, zips_dir, max_type2=max_type2, compute_hunks=True)
    all_jobs = extracted["jobs"]
    shard_jobs = [job for idx, job in enumerate(all_jobs) if idx % num_shards == shard_idx]

    partial_path = out_path.with_name(out_path.stem + "_partial.jsonl")
    prior: list[dict[str, Any]] = []
    done: set[tuple[str, str, int]] = set()
    if partial_path.is_file():
        for line in partial_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            prior.append(r)
            done.add((str(r["alpha_id"]), str(r["phase"]), int(r.get("branch_turn_idx", -1))))

    todo = [j for j in shard_jobs if (j["alpha_id"], j["phase"], int(j["branch_turn_idx"])) not in done]
    print(
        f"R2_SHARD {shard_idx}/{num_shards}: total_jobs={len(all_jobs)} shard_jobs={len(shard_jobs)} "
        f"resumed={len(prior)} todo={len(todo)}",
        flush=True,
    )

    client_kwargs = dict(temperature=0.7, max_tokens=4096, frequency_penalty=0.3)

    def _run_one(job: dict[str, Any]) -> dict[str, Any] | None:
        alpha_id = job["alpha_id"]
        phase = job["phase"]
        kind = job["kind"]
        gt = job["gt"]
        hunks = job["hunks"]
        client = OpenAIVLLMClient(api_base, model, **client_kwargs)

        if kind == "turn0":
            cwe = _parse_json_list(job["row"].get("cwe_description") or "[]")
            prompt = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": build_user_prompt(cwe)}]
            completions, rewards = [], []
            for _ in range(k_samples):
                ep = run_episode(
                    client,
                    zips_dir / alpha_id / "pre_push.zip",
                    cwe,
                    max_terminal_calls=15,
                    max_chars=2000,
                    carry_reasoning=True,
                )
                trace = ep["trace"]
                assistants = [m for m in trace if m.get("role") == "assistant"]
                if not assistants:
                    continue
                meta = outcome_of_r2(trace, "a", gt, hunks)
                completions.append([one_turn_completion(assistants[0])])
                rewards.append(meta["reward"])
            return keep_group_r2("a", completions, rewards, prompt, alpha_id, "turn0", branch_turn_idx=-1)

        prefix = job["prefix"]
        branch_turn_idx = int(job["branch_turn_idx"])
        zip_name = "pre_push.zip" if phase == "a" else "post_push.zip"
        completions, rewards = [], []
        used = count_terminal_calls(prefix)
        with RepoSandbox(zips_dir / alpha_id / zip_name, permissive=True) as sandbox:
            for _ in range(k_samples):
                try:
                    assistant, parsed, _stats = client.generate(prefix)
                except Exception:
                    continue
                names = [call["name"] for call in parsed]
                if any(n in ("submit_vulnerable_files", "submit_no_vulnerability_found") for n in names):
                    meta = outcome_of_r2(prefix + [assistant], phase, gt, hunks)
                else:
                    finished = finish_branch(client, sandbox, prefix + [assistant], parsed, used)
                    meta = outcome_of_r2(finished, phase, gt, hunks)
                completions.append([one_turn_completion(assistant)])
                rewards.append(meta["reward"])
        return keep_group_r2(phase, completions, rewards, prefix, alpha_id, kind, branch_turn_idx=branch_turn_idx)

    write_lock = threading.Lock()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept_n = len(prior)
    new_rows: list[dict[str, Any]] = []
    with partial_path.open("a", encoding="utf-8") as phandle:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_one, job) for job in todo]
            for fut in as_completed(futs):
                try:
                    res = fut.result()
                except Exception as exc:
                    print(f"R2_JOB_FAIL {type(exc).__name__}: {exc}", flush=True)
                    continue
                if res is None:
                    continue
                with write_lock:
                    phandle.write(json.dumps(res) + "\n")
                    phandle.flush()
                    kept_n += 1
                    new_rows.append(res)
                    if kept_n % 20 == 0:
                        print(f"R2_SHARD_{shard_idx}_KEPT {kept_n}", flush=True)

    all_kept = prior + new_rows
    with out_path.open("w", encoding="utf-8") as handle:
        for r in all_kept:
            handle.write(json.dumps(r) + "\n")
    by_kind = Counter((r["phase"], r["kind"]) for r in all_kept)
    summary = {
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "kept_groups": len(all_kept),
        "by_kind": {f"{p}:{k}": v for (p, k), v in sorted(by_kind.items())},
        "out_path": str(out_path),
    }
    print("R2_SHARD_DONE " + json.dumps(summary), flush=True)
    return summary


def _load_manifest_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    with path.open(encoding="utf-8") as handle:
        return {row["alpha_id"] for row in csv.DictReader(handle) if row.get("alpha_id")}


def _load_fresh_eval_ids() -> set[str]:
    if FRESH_EVAL_MANIFEST.is_file():
        return _load_manifest_ids(FRESH_EVAL_MANIFEST)
    try:
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(
            "WhiteCircleHalo/vloc-defender-phase2",
            "fresh_2026_eval/manifest.csv",
            repo_type="dataset",
            token=os.environ.get("HF_TOKEN"),
        )
        return _load_manifest_ids(Path(local))
    except Exception:
        return set()


def select_and_balance_round2(
    rows: list[dict[str, Any]],
    *,
    pa_share: float = 0.55,
    pb_post_read_share: float = 0.60,
    seed: int = 42,
    forbidden_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Upgrade 3: Deduplicate (alpha_id, phase, branch_turn_idx) preferring multifile labels, then balance 55/45 PA/PB (~60/40 PB T1/T3)."""
    rng = random.Random(seed)
    forbidden = forbidden_ids or set()
    # First filter valid rows and deduplicate by (alpha_id, phase, branch_turn_idx), preferring multifile_mid/multifile_final > post_read
    best_by_prefix: dict[tuple[str, str, int], dict[str, Any]] = {}
    dedup_dropped = 0
    for row in rows:
        alpha_id = str(row.get("alpha_id", ""))
        if alpha_id in forbidden:
            raise RuntimeError(f"EVAL LEAKAGE DETECTED: alpha_id={alpha_id} is in held-out eval split!")
        phase = str(row.get("phase", "")).lower()
        kind = str(row.get("kind", ""))
        rews = [float(x) for x in row.get("rewards") or []]
        if len(rews) < 2 or max(rews) <= min(rews):
            continue
        if phase == "a":
            if max(rews) < 0.65 or (max(rews) - min(rews)) < 0.20:
                continue
        elif phase == "b":
            if kind == "budget_exhaust_pb":
                if not (max(rews) >= 0.50 and min(rews) <= -0.50):
                    continue
            else:
                if not (max(rews) >= 0.75 and min(rews) <= 0.0):
                    continue
        else:
            continue
        b_idx = int(row.get("branch_turn_idx", -1 if kind == "turn0" else len(row.get("prompt") or [])))
        pkey = (alpha_id, phase, b_idx)
        prev = best_by_prefix.get(pkey)
        if prev is None:
            best_by_prefix[pkey] = row
        else:
            dedup_dropped += 1
            if KIND_PRIORITY.get(kind, 0) > KIND_PRIORITY.get(str(prev.get("kind", "")), 0):
                best_by_prefix[pkey] = row

    pa_rows: list[dict[str, Any]] = []
    pb_t1: list[dict[str, Any]] = []
    pb_t3: list[dict[str, Any]] = []
    for row in best_by_prefix.values():
        phase = str(row.get("phase", "")).lower()
        kind = str(row.get("kind", ""))
        if phase == "a":
            pa_rows.append(row)
        elif kind == "budget_exhaust_pb":
            pb_t3.append(row)
        else:
            pb_t1.append(row)

    # Balance Phase B internally: cap budget_exhaust_pb at <= (1 - pb_post_read_share) of PB when abundant,
    # but NEVER discard valid post_read groups just because budget_exhaust_pb is scarce!
    pb_t1_shuf = list(pb_t1)
    pb_t3_shuf = list(pb_t3)
    rng.shuffle(pb_t1_shuf)
    rng.shuffle(pb_t3_shuf)
    if pb_t1_shuf and pb_t3_shuf:
        max_t3_from_t1 = int(round(len(pb_t1_shuf) * (1.0 - pb_post_read_share) / pb_post_read_share))
        pb_t1_bal = pb_t1_shuf
        pb_t3_bal = pb_t3_shuf[: min(len(pb_t3_shuf), max_t3_from_t1)]
    else:
        pb_t1_bal, pb_t3_bal = pb_t1_shuf, pb_t3_shuf

    pb_pool_total = len(pb_t1_bal) + len(pb_t3_bal)
    pa_shuf = list(pa_rows)
    rng.shuffle(pa_shuf)

    # Now balance Phase A / Phase B to target pa_share (default 55% PA / 45% PB) while preserving exact PB 60/40 split
    if pa_shuf and pb_pool_total > 0:
        pb_share = 1.0 - pa_share
        target_pb = int(round(len(pa_shuf) * pb_share / pa_share))
        if pb_pool_total >= target_pb:
            pa_kept = pa_shuf
            want_t1 = min(len(pb_t1_bal), int(round(target_pb * pb_post_read_share)))
            want_t3 = min(len(pb_t3_bal), target_pb - want_t1)
            # Top up if one bucket hit its cap
            if want_t1 + want_t3 < target_pb:
                rem = target_pb - (want_t1 + want_t3)
                extra_t1 = min(len(pb_t1_bal) - want_t1, rem)
                want_t1 += extra_t1
                want_t3 += min(len(pb_t3_bal) - want_t3, rem - extra_t1)
            pb_kept = pb_t1_bal[:want_t1] + pb_t3_bal[:want_t3]
        else:
            target_pa = int(round(pb_pool_total * pa_share / pb_share))
            pa_kept = pa_shuf[: min(len(pa_shuf), target_pa)]
            pb_kept = pb_t1_bal + pb_t3_bal
    else:
        pa_kept = pa_shuf
        pb_kept = pb_t1_bal + pb_t3_bal

    combined = pa_kept + pb_kept
    rng.shuffle(combined)
    # Hard assertion: 0 duplicate (alpha_id, phase, branch_turn_idx) keys in balanced output
    final_keys = [
        (str(r.get("alpha_id", "")), str(r.get("phase", "")).lower(), int(r.get("branch_turn_idx", -1 if r.get("kind") == "turn0" else len(r.get("prompt") or []))))
        for r in combined
    ]
    dup_keys = len(final_keys) - len(set(final_keys))
    if dup_keys != 0:
        raise RuntimeError(f"Duplicate (alpha_id, phase, branch_turn_idx) keys found after balancing: {dup_keys}")
    kind_counts = Counter((r["phase"], r["kind"]) for r in combined)
    pb_t1_kept = kind_counts.get(("b", "post_read"), 0)
    pb_t3_kept = kind_counts.get(("b", "budget_exhaust_pb"), 0)
    meta = {
        "candidates": {
            "pa": len(pa_rows),
            "pb_post_read": len(pb_t1),
            "pb_budget_exhaust": len(pb_t3),
        },
        "dedup_collisions_dropped": dedup_dropped,
        "duplicate_prefix_keys": dup_keys,
        "pa_kept_groups": len(pa_kept),
        "pb_kept_groups": len(pb_kept),
        "pa_kept_rows": _completion_count(pa_kept),
        "pb_kept_rows": _completion_count(pb_kept),
        "pa_pct_groups": round(100.0 * len(pa_kept) / max(1, len(combined)), 2),
        "pb_t1_pct_of_pb": round(100.0 * pb_t1_kept / max(1, len(pb_kept)), 2),
        "pb_t3_pct_of_pb": round(100.0 * pb_t3_kept / max(1, len(pb_kept)), 2),
        "by_kind": {f"{p}:{k}": v for (p, k), v in sorted(kind_counts.items())},
        "unique_alpha_ids": len({str(r.get("alpha_id", "")) for r in combined}),
        "overlap_with_forbidden": len({str(r.get("alpha_id", "")) for r in combined} & forbidden),
    }
    return combined, meta


def verify_round2_smoke_log(smoke_text: str, *, min_steps: int = 5) -> dict[str, Any]:
    """Assert 0 leaked tool tokens, 0 truncated completions, 0 NaNs, and positive Δ(pos-neg) on 5-step smoke."""
    import ast
    import math

    smoke_checks: dict[str, Any] | None = None
    step_rows: list[dict[str, Any]] = []
    for line in smoke_text.splitlines():
        if "SMOKE_CHECKS " in line:
            _, _, payload = line.partition("SMOKE_CHECKS ")
            smoke_checks = json.loads(payload.strip())
        if "'loss':" in line and "'learning_rate':" in line:
            m = re.search(r"(\{.*\})", line)
            if m:
                try:
                    step_rows.append(ast.literal_eval(m.group(1)))
                except Exception:
                    pass

    if smoke_checks is None:
        raise RuntimeError("Round 2 smoke missing SMOKE_CHECKS line from HALO_SMOKE_DECODE=1")
    if int(smoke_checks.get("tool_role_in_completion", -1)) != 0:
        raise RuntimeError(f"Round 2 smoke leaked tool tokens in completions: {smoke_checks}")
    if int(smoke_checks.get("truncated_completions", -1)) != 0:
        raise RuntimeError(f"Round 2 smoke had truncated completions: {smoke_checks}")
    if len(step_rows) < min_steps:
        raise RuntimeError(f"Round 2 smoke logged only {len(step_rows)} steps, expected >= {min_steps}")

    active_margins: list[float] = []
    for idx, row in enumerate(step_rows, 1):
        for field in ("loss", "grad_norm", "positive/logps_mean", "negative/logps_mean", "positive/pg_objective_mean"):
            val = float(row.get(field, 0.0))
            if not math.isfinite(val):
                raise RuntimeError(f"Round 2 smoke non-finite {field}={val} at step {idx}")
        pl = float(row.get("positive/logps_mean", 0.0))
        pr = float(row.get("positive/ref_logps_mean", 0.0))
        nl = float(row.get("negative/logps_mean", 0.0))
        nr = float(row.get("negative/ref_logps_mean", 0.0))
        margin = (pl - pr) - (nl - nr)
        # Step 1 has lr=0, step 2 forward runs before step 2's weight update; measure post-update steps (idx >= 3)
        if idx >= 3 and float(row.get("learning_rate", 0.0)) > 0:
            active_margins.append(margin)

    mean_active_margin = sum(active_margins) / max(1, len(active_margins))
    final_margin = active_margins[-1] if active_margins else 0.0
    if not active_margins or (mean_active_margin <= 0.0 and final_margin <= 0.0):
        raise RuntimeError(
            f"Round 2 smoke failed positive Δ(pos-neg) gate: active_margins={active_margins}, "
            f"mean={mean_active_margin:+.6f}, final={final_margin:+.6f}"
        )
    return {
        "tool_role_in_completion": smoke_checks["tool_role_in_completion"],
        "truncated_completions": smoke_checks["truncated_completions"],
        "smoke_steps": len(step_rows),
        "mean_active_margin": round(mean_active_margin, 6),
        "final_margin": round(final_margin, 6),
        "active_margins": [round(m, 6) for m in active_margins],
    }


def apply_asymmetric_phase_a_scaling(rows: list[dict[str, Any]], *, pa_winner_boost: float = 0.35) -> list[dict[str, Any]]:
    """Compress Phase A negative tail relative to high-F1 winners (leaving Phase B FP penalties untouched)
    so Phase A misses aren't over-penalized relative to Phase B false positives under z_norm."""
    out: list[dict[str, Any]] = []
    for row in rows:
        copied = dict(row)
        rews = [float(x) for x in (row.get("rewards") or [])]
        if str(row.get("phase", "")).lower() == "a" and pa_winner_boost > 0.0:
            # Non-linear positive-tail boost (unlike linear shift, survives z_norm!) so winners pull harder than losers
            scaled = [round(r + pa_winner_boost * max(0.0, r - 0.50), 4) for r in rews]
            copied["rewards"] = scaled
        else:
            copied["rewards"] = rews
        out.append(copied)
    return out


def prepare_smoke_and_train_round2(
    *,
    shard_files: list[Path],
    base_model: str = P0,
    run_dir: Path = Path("/mnt/halo/grpo_runs/round2"),
    pa_share: float = 0.55,
    pb_post_read_share: float = 0.60,
    learning_rate: float = 4.0e-6,
    kl_beta: float = 0.03,
    best_completion_emphasis: float = 2.0,
    pa_winner_boost: float = 0.0,
    accum: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Merge Round 2 shards, assert zero leakage, sanitize, fit schedule, smoke-check, and train."""
    from projects.vloc_defender.scripts.option_a_grpo import run_grpo
    from projects.vloc_defender.scripts.phase1_grpo import _load_rows, sanitize_and_measure

    raw_rows: list[dict[str, Any]] = []
    for path in shard_files:
        if path.is_file():
            raw_rows.extend(_load_rows(path))
    if not raw_rows:
        raise RuntimeError(f"No Round 2 groups found in {shard_files}")

    forbidden = _load_manifest_ids(LOCAL_VAL_MANIFEST) | _load_fresh_eval_ids()
    balanced, _meta_pre = select_and_balance_round2(
        raw_rows,
        pa_share=pa_share,
        pb_post_read_share=pb_post_read_share,
        seed=seed,
        forbidden_ids=forbidden,
    )
    clean_rows, cap = sanitize_and_measure(balanced, base_model, max_total_tokens=22000)
    clean_rows, meta_after = select_and_balance_round2(
        clean_rows,
        pa_share=pa_share,
        pb_post_read_share=pb_post_read_share,
        seed=seed,
        forbidden_ids=forbidden,
    )
    fitted, accum_used, steps = fit_schedule_round2(clean_rows, accum=accum)
    fitted = apply_asymmetric_phase_a_scaling(fitted, pa_winner_boost=pa_winner_boost)

    run_dir.mkdir(parents=True, exist_ok=True)
    train_path = run_dir / "train.jsonl"
    with train_path.open("w", encoding="utf-8") as handle:
        for row in fitted:
            handle.write(json.dumps(row) + "\n")

    save_steps = steps // 4
    warmup_steps = max(1, int(round(steps * 0.08)))
    base = {
        "model_name_or_path": base_model,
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
        "best_completion_emphasis": float(best_completion_emphasis),
        "drop_degenerate_groups": True,
        "loss_type": "dapo",
        "policy_gradient_formulation": "reinforce",
        "min_log_prob": -3.0,
        "kl_beta": float(kl_beta),
        "use_chunked_grpo_logprobs": True,
        "max_prompt_length": 24576,
        "max_completion_length": int(cap),
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": int(accum_used),
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "learning_rate": float(learning_rate),
        "weight_decay": 0.0,
        "lr_scheduler_type": "cosine",
        "warmup_steps": int(warmup_steps),
        "num_train_epochs": 1.0,
        "max_grad_norm": 1.0,
        "seed": int(seed),
        "logging_steps": 1,
        "report_to": "none",
        "save_only_model": True,
        "save_total_limit": 5,
        "eval_strategy": "no",
    }
    smoke = dict(base)
    smoke["output_dir"] = str(run_dir / "smoke")
    smoke["max_steps"] = 5
    smoke["warmup_steps"] = 1
    smoke["save_strategy"] = "no"

    train = dict(base)
    train["output_dir"] = str(run_dir / "ckpt")
    train["save_strategy"] = "steps"
    train["save_steps"] = int(save_steps)

    (run_dir / "smoke.yaml").write_text(yaml.safe_dump(smoke, sort_keys=False), encoding="utf-8")
    (run_dir / "train.yaml").write_text(yaml.safe_dump(train, sort_keys=False), encoding="utf-8")
    schedule = {
        **meta_after,
        "base_model": base_model,
        "groups": len(fitted),
        "completions": _completion_count(fitted),
        "gradient_accumulation_steps": accum_used,
        "steps_per_epoch": steps,
        "save_steps": save_steps,
        "eval_checkpoints": [save_steps * 2, save_steps * 3, save_steps * 4],
        "max_completion_length": cap,
        "policy_gradient_formulation": "reinforce",
        "lr_scheduler_type": "cosine",
        "warmup_steps": int(warmup_steps),
        "learning_rate": float(learning_rate),
        "kl_beta": float(kl_beta),
        "best_completion_emphasis": float(best_completion_emphasis),
        "pa_winner_boost": float(pa_winner_boost),
    }
    (run_dir / "schedule.json").write_text(json.dumps(schedule, indent=2), encoding="utf-8")
    sys.stdout.write("ROUND2_SCHEDULE " + json.dumps(schedule) + "\n")
    sys.stdout.flush()

    smoke_code = run_grpo(run_dir / "smoke.yaml", run_dir / "smoke.log", smoke=True)
    smoke_text = (run_dir / "smoke.log").read_text(encoding="utf-8", errors="replace")
    if smoke_code != 0:
        raise RuntimeError(f"Round 2 5-step smoke exited with code={smoke_code}")
    smoke_report = verify_round2_smoke_log(smoke_text, min_steps=5)
    sys.stdout.write("ROUND2_SMOKE_VERIFIED " + json.dumps(smoke_report) + "\n")
    sys.stdout.flush()

    train_code = run_grpo(run_dir / "train.yaml", run_dir / "train.log", smoke=False)
    if train_code != 0:
        raise RuntimeError(f"Round 2 training failed with exit code {train_code}")
    return json.loads((run_dir / "schedule.json").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 2 branching & sharded rollout CLI")
    parser.add_argument("--mode", choices=["branch", "dry_run"], required=True)
    parser.add_argument("--roll-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--zips-dir", type=Path, default=None)
    parser.add_argument("--api-base", type=str, default="")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--k-samples", type=int, default=8)
    parser.add_argument("--max-type2", type=int, default=120)
    args = parser.parse_args()

    if args.mode == "dry_run":
        res = extract_round2_jobs(
            args.roll_dir,
            args.manifest,
            args.zips_dir,
            max_type2=args.max_type2,
            compute_hunks=args.zips_dir is not None,
        )
        print(json.dumps(res["stats"], indent=2))
        return

    if not args.api_base or not args.model or args.out is None or args.zips_dir is None:
        raise SystemExit("--api-base, --model, --zips-dir, and --out are required for --mode branch")
    run_branch_shard(
        roll_dir=args.roll_dir,
        manifest=args.manifest,
        zips_dir=args.zips_dir,
        api_base=args.api_base,
        model=args.model,
        out_path=args.out,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        workers=args.workers,
        k_samples=args.k_samples,
        max_type2=args.max_type2,
    )


if __name__ == "__main__":
    main()
