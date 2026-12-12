import argparse
import csv
import importlib
import json
import os
import random
import sys
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

from projects.vloc_defender.data_pipeline.reward_stage2 import (
    apply_efficiency_bonus,
    compute_dhm_phase_ratio,
    extract_stdout_grep_files,
    has_real_contrast,
    has_repetition_loop,
    is_viable_group,
    score_phase_a_abstain,
    score_phase_a_grpo,
    score_phase_b_grpo,
    score_tier1_search_pivot,
)
from projects.vloc_defender.env.sandbox import TOOLS_SCHEMA, RepoSandbox
from projects.vloc_defender.env.scoring import (
    extract_inspected_repo_files,
    extract_inspected_source_files,
    filter_ground_truth,
    normalize_repo_path,
)
from projects.vloc_defender.eval.eval_vloc import OpenAIVLLMClient, run_episode

SIZE_BUCKETS: tuple[tuple[str, int, int, float], ...] = (
    ("le_150", 0, 150, 0.25),
    ("151_800", 151, 800, 0.65),
    ("801_plus", 801, 10**9, 0.10),
)
MAX_TERMINAL_CALLS = 15


def size_bucket(n_files: int) -> str:
    for name, lo, hi, _ in SIZE_BUCKETS:
        if lo <= n_files <= hi:
            return name
    return "801_plus"


def canonicalize_tool_calls(tool_calls: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not tool_calls:
        return []
    out: list[dict[str, Any]] = []
    for idx, tc in enumerate(tool_calls):
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
            except Exception:
                parsed = {}
        elif isinstance(raw_args, dict):
            parsed = raw_args
        else:
            parsed = {}
        if not isinstance(parsed, dict):
            parsed = {}
        out.append(
            {
                "id": tc.get("id") or f"call_{idx}",
                "type": "function",
                "function": {
                    "name": str(fn.get("name") or ""),
                    "arguments": json.dumps(parsed, separators=(",", ":"), ensure_ascii=False),
                },
            }
        )
    return out


def format_assistant_turn(msg: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "role": "assistant",
        "content": str(msg.get("content") or ""),
        "reasoning_content": str(msg.get("reasoning_content") or msg.get("reasoning") or ""),
    }
    tcs = canonicalize_tool_calls(msg.get("tool_calls"))
    if tcs:
        out["tool_calls"] = tcs
    return out


def normalize_prefix(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") == "assistant":
            out.append(format_assistant_turn(m))
        else:
            out.append(dict(m))
    return out


def _for_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rendered: list[dict[str, Any]] = []
    for m in messages:
        mc = dict(m)
        tcs = mc.get("tool_calls")
        if tcs:
            parsed_tcs: list[dict[str, Any]] = []
            for tc in tcs:
                tcc = dict(tc)
                fn = dict(tcc.get("function") or {})
                raw = fn.get("arguments")
                if isinstance(raw, str):
                    try:
                        val = json.loads(raw)
                        fn["arguments"] = val if isinstance(val, dict) else {}
                    except Exception:
                        fn["arguments"] = {}
                elif not isinstance(raw, dict):
                    fn["arguments"] = {}
                tcc["function"] = fn
                parsed_tcs.append(tcc)
            mc["tool_calls"] = parsed_tcs
        rendered.append(mc)
    return rendered


def count_prompt_tokens(tokenizer: Any, prefix: list[dict[str, Any]]) -> int:
    ids = tokenizer.apply_chat_template(
        _for_template(prefix),
        tools=TOOLS_SCHEMA,
        add_generation_prompt=True,
        tokenize=True,
    )
    if hasattr(ids, "get"):
        ids = ids.get("input_ids", [])
    return len(ids)


def _count_terminal_calls(messages: list[dict[str, Any]]) -> int:
    return sum(
        1
        for m in messages
        if m.get("role") == "tool"
        and m.get("name") == "terminal"
        and not str(m.get("content") or "").startswith("ERROR: Terminal call budget exhausted")
    )


def _parse_json_list(raw: str) -> list[str]:
    if not raw:
        return []
    try:
        val = json.loads(raw)
        return [str(x) for x in val] if isinstance(val, list) else []
    except Exception:
        return []


def _count_zip_files(zip_path: Path) -> int:
    with zipfile.ZipFile(zip_path) as zf:
        return sum(1 for info in zf.infolist() if not info.is_dir())


def load_disjoint_train_pairs(
    train_manifest: Path,
    zips_dir: Path,
    exclude_manifests: list[Path],
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    excl_repos: set[str] = set()
    excl_aids: set[str] = set()
    for mp in exclude_manifests:
        if not mp.is_file():
            continue
        with open(mp, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("repo_full_name"):
                    excl_repos.add(row["repo_full_name"].strip().lower())
                if row.get("alpha_id"):
                    excl_aids.add(row["alpha_id"].strip().lower())

    pairs: list[dict[str, Any]] = []
    with open(train_manifest, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            repo = (row.get("repo_full_name") or "").strip().lower()
            aid = (row.get("alpha_id") or "").strip()
            if not aid or repo in excl_repos or aid.lower() in excl_aids:
                continue
            pre_zip = zips_dir / aid / "pre_push.zip"
            post_zip = zips_dir / aid / "post_push.zip"
            if not (pre_zip.is_file() and post_zip.is_file()):
                continue
            gt = filter_ground_truth(_parse_json_list(row.get("ground_truth_files", "[]")))
            if not gt:
                continue
            cwes = _parse_json_list(row.get("cwe_description", "[]"))
            if not cwes:
                continue
            n_files = _count_zip_files(pre_zip)
            pairs.append(
                {
                    "alpha_id": aid,
                    "repo_full_name": repo,
                    "ecosystem": row.get("ecosystem", ""),
                    "n_files": n_files,
                    "bucket": size_bucket(n_files),
                    "ground_truth_files": gt,
                    "cwe_descriptions": cwes,
                    "pre_zip": pre_zip,
                    "post_zip": post_zip,
                }
            )

    rng = random.Random(seed)
    by_bucket: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _, _ in SIZE_BUCKETS}
    for p in pairs:
        by_bucket[p["bucket"]].append(p)
    for items in by_bucket.values():
        rng.shuffle(items)

    ordered: list[dict[str, Any]] = []
    idx = dict.fromkeys(by_bucket, 0)
    weights = [("151_800", 4), ("le_150", 2), ("801_plus", 1)]
    while any(idx[k] < len(by_bucket[k]) for k in by_bucket):
        for k, count in weights:
            for _ in range(count):
                if idx[k] < len(by_bucket[k]):
                    ordered.append(by_bucket[k][idx[k]])
                    idx[k] += 1
    return ordered


def _extract_tier2_anchors(trace: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    asst_indices = [i for i, m in enumerate(trace) if m.get("role") == "assistant"]
    if len(asst_indices) < 2:
        return []
    last_idx = asst_indices[-1]
    if last_idx < 2:
        return []
    return [("presubmit", normalize_prefix(trace[:last_idx]))]


def _extract_mid_prefix(trace: list[dict[str, Any]], target_turn: int = 4) -> list[dict[str, Any]] | None:
    asst_indices = [i for i, m in enumerate(trace) if m.get("role") == "assistant"]
    if len(asst_indices) <= target_turn:
        return None
    return normalize_prefix(trace[: asst_indices[target_turn]])


def _prefix_passes_phase_b_fix_check(prefix: list[dict[str, Any]], gt_files: list[str]) -> bool:
    inspected_src = {normalize_repo_path(p) for p in extract_inspected_source_files(prefix) if p.strip()}
    if len(inspected_src) < 2:
        return False
    norm_fix = {normalize_repo_path(p) for p in gt_files if p.strip()}
    return not norm_fix or bool(inspected_src & norm_fix)


def _sample_single_turn(
    client: OpenAIVLLMClient,
    prompt_msgs: list[dict[str, Any]],
    *,
    temperature: float,
    max_tokens: int,
    seed: int,
    frequency_penalty: float = 0.0,
) -> tuple[dict[str, Any], int, int, bool]:
    payload = {
        "model": client.model,
        "messages": prompt_msgs,
        "tools": TOOLS_SCHEMA,
        "tool_choice": "auto",
        "temperature": temperature,
        "frequency_penalty": frequency_penalty,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    resp = requests.post(client.endpoint, headers=client.headers, json=payload, timeout=300)
    resp.raise_for_status()
    data = resp.json()
    choice = data["choices"][0]
    msg = format_assistant_turn(choice["message"])
    usage = data.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens") or 0)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    truncated = str(choice.get("finish_reason") or "") == "length"
    return msg, comp_toks, prompt_toks, truncated


def _action_name(msg: dict[str, Any]) -> str:
    tcs = msg.get("tool_calls") or []
    if not tcs:
        return "NO_TOOL"
    return str((tcs[0].get("function") or {}).get("name") or "NO_TOOL")


def _rollout_from_prefix(
    client: OpenAIVLLMClient,
    zip_path: Path,
    prefix: list[dict[str, Any]],
    first_msg: dict[str, Any],
    *,
    phase: str,
    gt_files: list[str],
    tier: str,
    max_followup_steps: int = 12,
    max_chars: int = 2000,
    seed: int = 42,
) -> tuple[float, int, str]:
    rc0 = first_msg.get("reasoning_content") or ""
    ct0 = first_msg.get("content") or ""
    act0 = _action_name(first_msg)
    if has_repetition_loop(rc0) or has_repetition_loop(ct0) or len(rc0) > 8000:
        return 0.0, 0, act0
    tcs0 = first_msg.get("tool_calls") or []
    if not tcs0:
        return 0.0, 0, "NO_TOOL"

    calls_total = _count_terminal_calls(prefix)
    conv = [dict(m) for m in prefix] + [dict(first_msg)]
    calls_added = 0
    rejected = 0
    submitted: list[str] = []
    explicit_clear = False
    final_action = act0

    with RepoSandbox(zip_path, default_max_chars=max_chars, permissive=True) as sb:
        cur_tcs = tcs0
        for step in range(max_followup_steps):
            done = False
            for tc in cur_tcs:
                fn = tc.get("function") or {}
                tname = fn.get("name", "")
                try:
                    targs = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    targs = {}
                if tname == "submit_vulnerable_files":
                    submitted = [str(x) for x in (targs.get("ranked_files") or []) if isinstance(x, str)]
                    final_action = "submit_vulnerable_files"
                    done = True
                    break
                if tname == "submit_no_vulnerability_found":
                    explicit_clear = True
                    final_action = "submit_no_vulnerability_found"
                    done = True
                    break
                if tname == "terminal":
                    if calls_total >= MAX_TERMINAL_CALLS:
                        out_txt = (
                            f"ERROR: Terminal call budget exhausted ({MAX_TERMINAL_CALLS}/{MAX_TERMINAL_CALLS}). "
                            "Please submit your answer now."
                        )
                    else:
                        calls_total += 1
                        calls_added += 1
                        req_chars = targs.get("max_chars", max_chars)
                        raw_out = sb.exec(str(targs.get("command") or ""), max_chars=req_chars)
                        remaining = MAX_TERMINAL_CALLS - calls_total
                        out_txt = f"{raw_out}\n[{remaining} tool-calls remaining]"
                    conv.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id") or f"call_{step}",
                            "name": "terminal",
                            "content": out_txt,
                        }
                    )
            if done or step == max_followup_steps - 1:
                break
            next_msg, _, _, trunc = _sample_single_turn(
                client,
                conv,
                temperature=0.3,
                frequency_penalty=0.3,
                max_tokens=2048,
                seed=seed + step + 1,
            )
            if trunc:
                return 0.0, calls_added, final_action
            conv.append(next_msg)
            cur_tcs = next_msg.get("tool_calls") or []
            if not cur_tcs:
                break
        rejected = sb.rejected_calls

    inspected_repo = extract_inspected_repo_files(conv) | extract_stdout_grep_files(conv)
    inspected_src = extract_inspected_source_files(conv)
    if phase == "a":
        if tier == "tier1":
            r = score_tier1_search_pivot(
                submitted,
                gt_files,
                inspected_repo,
                rejected_calls=rejected,
                reasoning_chars=len(rc0),
            )
        elif explicit_clear:
            r = score_phase_a_abstain(inspected_repo, gt_files)
        else:
            r = score_phase_a_grpo(
                submitted,
                gt_files,
                inspected_repo,
                rejected_calls=rejected,
                reasoning_chars=len(rc0),
            )
    else:
        r = score_phase_b_grpo(
            explicit_clear,
            inspected_src,
            gt_files,
            rejected_calls=rejected,
            reasoning_chars=len(rc0),
        )
    return r, calls_added, final_action


def _grade_tier2_branch(
    client: OpenAIVLLMClient,
    zip_path: Path,
    branch_msg: dict[str, Any],
    prefix: list[dict[str, Any]],
    *,
    phase: str,
    gt_files: list[str],
    truncated: bool,
    seed: int,
) -> tuple[float, str]:
    rc = branch_msg.get("reasoning_content") or ""
    ct = branch_msg.get("content") or ""
    loop_flag = has_repetition_loop(rc) or has_repetition_loop(ct)
    tcs = branch_msg.get("tool_calls") or []
    if not tcs:
        return 0.0, "NO_TOOL"
    fn = tcs[0].get("function") or {}
    name = str(fn.get("name") or "")
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except Exception:
        args = {}

    if name == "terminal":
        if _count_terminal_calls(prefix) >= MAX_TERMINAL_CALLS or truncated or loop_flag:
            return 0.0, "terminal"
        r, _, final_act = _rollout_from_prefix(
            client,
            zip_path,
            prefix,
            branch_msg,
            phase=phase,
            gt_files=gt_files,
            tier="tier2",
            max_followup_steps=3,
            seed=seed,
        )
        return r, final_act

    inspected_repo = extract_inspected_repo_files(prefix) | extract_stdout_grep_files(prefix)
    inspected_src = extract_inspected_source_files(prefix)

    if phase == "a":
        if name == "submit_no_vulnerability_found":
            if truncated or loop_flag or len(rc) > 8000:
                return 0.0, name
            return score_phase_a_abstain(inspected_repo, gt_files), name
        if name != "submit_vulnerable_files":
            return 0.0, name
        submitted = [str(x) for x in (args.get("ranked_files") or []) if isinstance(x, str)]
        return (
            score_phase_a_grpo(
                submitted,
                gt_files,
                inspected_repo,
                truncated=truncated,
                rejected_calls=0,
                reasoning_chars=len(rc),
                has_loop=loop_flag,
            ),
            name,
        )

    if name != "submit_no_vulnerability_found":
        return 0.0, name
    return (
        score_phase_b_grpo(
            True,
            inspected_src,
            gt_files,
            truncated=truncated,
            rejected_calls=0,
            reasoning_chars=len(rc),
            has_loop=loop_flag,
        ),
        name,
    )


def _build_anchor_group(
    pair: dict[str, Any],
    prefix: list[dict[str, Any]],
    *,
    anchor_tag: str,
    phase: str,
    tier: str,
    ep_calls: int,
    client: OpenAIVLLMClient,
    tokenizer: Any,
    max_prompt_tokens: int,
    group_size: int,
    branch_temp: float,
    max_tokens: int,
    use_efficiency_bonus: bool,
    seed: int,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    info: dict[str, Any] = {
        "alpha_id": pair["alpha_id"],
        "phase": phase,
        "tier": tier,
        "anchor": anchor_tag,
        "n_files": pair["n_files"],
        "bucket": pair["bucket"],
    }
    tok_count = count_prompt_tokens(tokenizer, prefix)
    info["tokenizer_prompt_tokens"] = tok_count
    if tok_count > max_prompt_tokens - 64:
        info["drop"] = "over_prompt_token_cap"
        return None, info

    if phase == "b" and tier == "tier2" and not _prefix_passes_phase_b_fix_check(prefix, pair["ground_truth_files"]):
        info["drop"] = "pb_prefix_missed_fix_file"
        return None, info

    zip_path = pair["pre_zip"] if phase == "a" else pair["post_zip"]
    completions: list[list[dict[str, Any]]] = []
    rewards: list[float] = []
    actions: list[str] = []
    calls_list: list[int] = []
    comp_toks_list: list[int] = []
    vllm_prompt_toks: list[int] = []

    for g in range(group_size):
        msg, ctok, ptok, trunc = _sample_single_turn(
            client, prefix, temperature=branch_temp, max_tokens=max_tokens, seed=seed + g * 17
        )
        vllm_prompt_toks.append(ptok)
        if tier == "tier1":
            r, c_used, final_act = _rollout_from_prefix(
                client,
                zip_path,
                prefix,
                msg,
                phase=phase,
                gt_files=pair["ground_truth_files"],
                tier="tier1",
                max_followup_steps=14,
                seed=seed + g * 101,
            )
            calls_list.append(_count_terminal_calls(prefix) + c_used)
            actions.append(final_act)
        else:
            r, final_act = _grade_tier2_branch(
                client,
                zip_path,
                msg,
                prefix,
                phase=phase,
                gt_files=pair["ground_truth_files"],
                truncated=trunc,
                seed=seed + g * 101,
            )
            calls_list.append(ep_calls)
            actions.append(final_act)
        completions.append([msg])
        rewards.append(r)
        comp_toks_list.append(ctok)

    if vllm_prompt_toks:
        info["vllm_prompt_tokens"] = vllm_prompt_toks[0]
        info["prompt_token_delta"] = vllm_prompt_toks[0] - tok_count

    info["raw_rewards"] = rewards
    info["actions"] = actions
    if not is_viable_group(rewards) or (max(rewards) - min(rewards)) < 0.15:
        info["drop"] = "all_tied"
        return None, info
    call_sigs = {
        (
            (c[0].get("tool_calls") or [{}])[0].get("function", {}).get("name", "NO_TOOL"),
            (c[0].get("tool_calls") or [{}])[0].get("function", {}).get("arguments", ""),
        )
        for c in completions
    }
    if len(call_sigs) < 2 or not has_real_contrast(phase, tier, actions, rewards):
        info["drop"] = "no_real_contrast"
        return None, info

    final_rewards = (
        apply_efficiency_bonus(rewards, calls_list, comp_toks_list, max_completion_tokens=max_tokens)
        if use_efficiency_bonus
        else rewards
    )
    if not is_viable_group(final_rewards):
        info["drop"] = "all_tied_after_bonus"
        return None, info

    info["drop"] = None
    return {
        "task_id": f"{pair['alpha_id']}_phase_{phase}_{tier}_{anchor_tag}",
        "alpha_id": pair["alpha_id"],
        "repo_full_name": pair["repo_full_name"],
        "n_files": pair["n_files"],
        "bucket": pair["bucket"],
        "phase": phase,
        "tier": tier,
        "anchor": anchor_tag,
        "prompt": prefix,
        "completions": completions,
        "rewards": final_rewards,
        "tools": json.dumps(TOOLS_SCHEMA, separators=(",", ":"), ensure_ascii=False),
    }, info


def build_groups_for_task(
    pair: dict[str, Any],
    *,
    phase: str,
    tier: str,
    client: OpenAIVLLMClient,
    tokenizer: Any,
    max_prompt_tokens: int = 15360,
    group_size: int = 6,
    tier1_temperature: float = 0.65,
    tier2_temperature: float = 0.85,
    max_tokens: int = 2048,
    use_efficiency_bonus: bool = False,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    zip_path = pair["pre_zip"] if phase == "a" else pair["post_zip"]
    ep = run_episode(
        client,
        zip_path,
        pair["cwe_descriptions"],
        max_turns=20,
        max_terminal_calls=MAX_TERMINAL_CALLS,
        max_chars=2000,
        permissive=True,
        carry_reasoning=True,
    )
    trace = ep.get("trace") or []
    ep_calls = int(ep.get("n_terminal_calls", MAX_TERMINAL_CALLS))

    anchors: list[tuple[str, list[dict[str, Any]]]] = []
    if tier == "tier1":
        mid = _extract_mid_prefix(trace, target_turn=4)
        if mid is not None:
            anchors.append(("mid4", mid))
    else:
        anchors = _extract_tier2_anchors(trace)

    if not anchors:
        return [], [
            {
                "alpha_id": pair["alpha_id"],
                "phase": phase,
                "tier": tier,
                "anchor": "none",
                "n_files": pair["n_files"],
                "bucket": pair["bucket"],
                "drop": "prefix_unavailable",
            }
        ]

    rows: list[dict[str, Any]] = []
    infos: list[dict[str, Any]] = []
    branch_temp = tier1_temperature if tier == "tier1" else tier2_temperature
    for a_idx, (anchor_tag, prefix) in enumerate(anchors):
        row, info = _build_anchor_group(
            pair,
            prefix,
            anchor_tag=anchor_tag,
            phase=phase,
            tier=tier,
            ep_calls=ep_calls,
            client=client,
            tokenizer=tokenizer,
            max_prompt_tokens=max_prompt_tokens,
            group_size=group_size,
            branch_temp=branch_temp,
            max_tokens=max_tokens,
            use_efficiency_bonus=use_efficiency_bonus,
            seed=seed + a_idx * 1009,
        )
        infos.append(info)
        if row is not None:
            rows.append(row)
    return rows, infos


def compute_bucket_quotas(total: int) -> dict[str, int]:
    quotas: dict[str, int] = {}
    rem = total
    for idx, (name, _, _, share) in enumerate(SIZE_BUCKETS):
        if idx == len(SIZE_BUCKETS) - 1:
            quotas[name] = max(0, rem)
        else:
            q = int(round(total * share))
            quotas[name] = q
            rem -= q
    return quotas


def summarize_attempts(infos: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"attempted": len(infos)}
    for key in ("phase", "tier"):
        for val in sorted({str(i.get(key)) for i in infos}):
            sub = [i for i in infos if str(i.get(key)) == val]
            out[f"{key}_{val}"] = {
                "attempted": len(sub),
                "viable": sum(1 for i in sub if i.get("drop") is None),
                "drops": dict(Counter(str(i.get("drop")) for i in sub if i.get("drop") is not None)),
            }
    for name, _, _, _ in SIZE_BUCKETS:
        sub = [i for i in infos if i.get("bucket") == name]
        out[f"nfiles_{name}"] = {
            "attempted": len(sub),
            "viable": sum(1 for i in sub if i.get("drop") is None),
            "prompt_cap_drops": sum(1 for i in sub if i.get("drop") == "over_prompt_token_cap"),
            "pb_missed_fix_drops": sum(1 for i in sub if i.get("drop") == "pb_prefix_missed_fix_file"),
            "no_real_contrast_drops": sum(1 for i in sub if i.get("drop") == "no_real_contrast"),
        }
    deltas = [abs(int(i["prompt_token_delta"])) for i in infos if "prompt_token_delta" in i]
    out["max_abs_prompt_token_delta"] = max(deltas) if deltas else 0
    out["viable_total"] = sum(1 for i in infos if i.get("drop") is None)
    out["viable_rate"] = round(out["viable_total"] / len(infos), 4) if infos else 0.0
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--zips-dir", type=Path, required=True)
    parser.add_argument("--exclude-manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--api-base", type=str, default=os.environ.get("VLLM_SERVER_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--model", type=str, default="WhiteCircleHalo/inkling2-mini-vloc-grpo-r1")
    parser.add_argument("--api-key", type=str, default=os.environ.get("VLLM_API_KEY"))
    parser.add_argument("--target-groups", type=int, default=140)
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--max-prompt-tokens", type=int, default=15360)
    parser.add_argument("--tier-mode", choices=("tier2_only", "mixed"), default="mixed")
    parser.add_argument("--efficiency-bonus", action="store_true")
    parser.add_argument("--f-dev", type=float, default=0.1497)
    parser.add_argument("--t-dev", type=float, default=0.4400)
    parser.add_argument("--pa-share", type=float, default=0.55)
    parser.add_argument("--max-801-attempts", type=int, default=30)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    auto_tokenizer = importlib.import_module("transformers").AutoTokenizer
    tokenizer = auto_tokenizer.from_pretrained(args.model, trust_remote_code=True)
    probe_prefix = normalize_prefix(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "plan",
                "tool_calls": [
                    {"id": "call_0", "type": "function", "function": {"name": "terminal", "arguments": '{"command":"ls"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_0", "name": "terminal", "content": "README.md"},
        ]
    )
    probe_toks = count_prompt_tokens(tokenizer, probe_prefix)
    if probe_toks <= 20:
        raise RuntimeError(f"Tokenizer probe returned implausible token count: {probe_toks}")
    sys.stdout.write(f"TOKENIZER_PROBE_OK: {probe_toks} tokens\n")
    sys.stdout.flush()

    pairs = load_disjoint_train_pairs(args.train_manifest, args.zips_dir, args.exclude_manifests, seed=args.seed)
    if args.num_shards > 1:
        pairs = pairs[args.shard_index :: args.num_shards]
    if args.max_tasks > 0:
        pairs = pairs[: args.max_tasks]
    ratio = compute_dhm_phase_ratio(args.f_dev, args.t_dev)
    eff_pa_share = args.pa_share if 0.0 < args.pa_share < 1.0 else ratio["pa_share"]
    pa_target = int(round(args.target_groups * eff_pa_share))
    pb_target = args.target_groups - pa_target
    quotas = {"a": compute_bucket_quotas(pa_target), "b": compute_bucket_quotas(pb_target)}

    client = OpenAIVLLMClient(
        args.api_base,
        args.model,
        api_key=args.api_key,
        temperature=0.3,
        max_tokens=4096,
        frequency_penalty=0.3,
        seed=args.seed,
        timeout=300,
    )

    jobs: list[tuple[dict[str, Any], str, str]] = []
    for idx, p in enumerate(pairs):
        tier_a = "tier1" if (args.tier_mode == "mixed" and idx % 2 == 0 and p["n_files"] >= 151) else "tier2"
        jobs.append((p, "a", tier_a))
        jobs.append((p, "b", "tier2"))

    collected: dict[str, dict[str, list[dict[str, Any]]]] = {
        ph: {name: [] for name, _, _, _ in SIZE_BUCKETS} for ph in ("a", "b")
    }
    attempts_by_bucket: dict[str, dict[str, int]] = {
        ph: {name: 0 for name, _, _, _ in SIZE_BUCKETS} for ph in ("a", "b")
    }
    infos: list[dict[str, Any]] = []

    def bucket_done(ph: str, b: str) -> bool:
        if len(collected[ph][b]) >= quotas[ph][b]:
            return True
        return bool(b == "801_plus" and attempts_by_bucket[ph][b] >= args.max_801_attempts)

    def quotas_met() -> bool:
        return all(bucket_done(ph, b) for ph in ("a", "b") for b in quotas[ph])

    def run_if_needed(
        p: dict[str, Any], ph: str, tr: str, task_seed: int
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if bucket_done(ph, p["bucket"]):
            return [], []
        return build_groups_for_task(
            p,
            phase=ph,
            tier=tr,
            client=client,
            tokenizer=tokenizer,
            max_prompt_tokens=args.max_prompt_tokens,
            group_size=args.group_size,
            use_efficiency_bonus=args.efficiency_bonus,
            seed=task_seed,
        )

    pool = ThreadPoolExecutor(max_workers=args.workers)
    futs = [pool.submit(run_if_needed, p, ph, tr, args.seed + i * 31) for i, (p, ph, tr) in enumerate(jobs)]
    consec_errors = 0
    done_tasks = 0
    try:
        for fut in as_completed(futs):
            done_tasks += 1
            try:
                rows, task_infos = fut.result()
                consec_errors = 0
            except Exception as exc:
                consec_errors += 1
                infos.append(
                    {
                        "alpha_id": "?",
                        "phase": "?",
                        "tier": "?",
                        "anchor": "?",
                        "n_files": 0,
                        "bucket": "le_150",
                        "drop": f"error:{type(exc).__name__}",
                    }
                )
                if consec_errors >= 5 and done_tasks == consec_errors:
                    raise RuntimeError(f"Aborting after {consec_errors} consecutive startup errors") from exc
                continue
            infos.extend(task_infos)
            for ti in task_infos:
                tph = ti.get("phase")
                tb = ti.get("bucket")
                if tph in attempts_by_bucket and tb in attempts_by_bucket[tph]:
                    attempts_by_bucket[tph][tb] += 1
            for row in rows:
                ph = row["phase"]
                b = row["bucket"]
                if len(collected[ph][b]) < quotas[ph][b]:
                    collected[ph][b].append(row)
            if done_tasks % 10 == 0:
                pa_c = {b: len(collected["a"][b]) for b in collected["a"]}
                pb_c = {b: len(collected["b"][b]) for b in collected["b"]}
                sys.stdout.write(f"PROGRESS: done={done_tasks} pa={pa_c} pb={pb_c}\n")
                sys.stdout.flush()
            if quotas_met():
                break
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    all_rows = [r for ph in ("a", "b") for b in collected[ph] for r in collected[ph][b]]
    rng = random.Random(args.seed)
    rng.shuffle(all_rows)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_jsonl, "w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    bucket_counts = {ph: {b: len(collected[ph][b]) for b in collected[ph]} for ph in ("a", "b")}
    stats = {
        "written": len(all_rows),
        "pa": sum(bucket_counts["a"].values()),
        "pb": sum(bucket_counts["b"].values()),
        "quotas": quotas,
        "collected_by_bucket": bucket_counts,
        "dhm": ratio,
        "attempts": summarize_attempts(infos),
    }
    args.output_jsonl.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    args.output_jsonl.with_suffix(".attempts.jsonl").write_text(
        "\n".join(json.dumps(i) for i in infos) + "\n", encoding="utf-8"
    )
    sys.stdout.write("ROLLOUT_STATS: " + json.dumps(stats) + "\n")


if __name__ == "__main__":
    main()
