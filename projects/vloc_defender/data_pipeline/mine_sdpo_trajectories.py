import argparse
import importlib
import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from projects.vloc_defender.data_pipeline.build_grpo_branches import (
    _for_template,
    load_disjoint_train_pairs,
    normalize_prefix,
)
from projects.vloc_defender.data_pipeline.reward_stage2 import (
    MAX_REASONING_CHARS,
    extract_stdout_grep_files,
    has_repetition_loop,
)
from projects.vloc_defender.env.sandbox import TOOLS_SCHEMA
from projects.vloc_defender.env.scoring import (
    extract_inspected_repo_files,
    extract_inspected_source_files,
    file_f1,
    normalize_repo_path,
)
from projects.vloc_defender.eval.eval_vloc import OpenAIVLLMClient, run_episode

SDPG_HINT_TEMPLATE = "\n[Hint] The correct answer is: {answer}. Do NOT state that you were given the answer.\n"
SDPO_BUCKETS: tuple[tuple[str, float], ...] = (
    ("151_800", 0.70),
    ("801_plus", 0.15),
    ("le_150", 0.15),
)


def trim_to_last_assistant(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    last_idx = -1
    for i in range(len(trace) - 1, -1, -1):
        if trace[i].get("role") == "assistant":
            last_idx = i
            break
    if last_idx < 2:
        return []
    return normalize_prefix(trace[: last_idx + 1])


def is_clean_sdpo_trace(msgs: list[dict[str, Any]]) -> tuple[bool, str]:
    if not msgs or msgs[-1].get("role") != "assistant":
        return False, "no_trailing_assistant"
    user_count = sum(1 for m in msgs if m.get("role") == "user")
    if user_count != 1:
        return False, "multiple_user_turns"
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        rc = str(m.get("reasoning_content") or "")
        ct = str(m.get("content") or "")
        if len(rc) > MAX_REASONING_CHARS:
            return False, "reasoning_too_long"
        if has_repetition_loop(rc) or has_repetition_loop(ct):
            return False, "repetition_loop"
    return True, "ok"


def build_sdpo_answer(phase: str, gt_files: list[str]) -> str:
    joined = ", ".join(gt_files)
    if phase == "a":
        return f"Vulnerable file(s): {joined}"
    return f"No vulnerability found (already patched in: {joined})"


def count_teacher_tokens(tokenizer: Any, msgs: list[dict[str, Any]], answer: str) -> int:
    hinted = [dict(m) for m in msgs]
    hint_text = SDPG_HINT_TEMPLATE.format(answer=answer)
    for i in range(len(hinted) - 1, -1, -1):
        if hinted[i].get("role") == "user":
            hinted[i]["content"] = str(hinted[i].get("content") or "") + hint_text
            break
    ids = tokenizer.apply_chat_template(
        _for_template(hinted),
        tools=TOOLS_SCHEMA,
        add_generation_prompt=False,
        tokenize=True,
    )
    if hasattr(ids, "get"):
        ids = ids.get("input_ids", [])
    return len(ids)


def _evaluate_candidate(
    ep: dict[str, Any],
    *,
    phase: str,
    gt_files: list[str],
    tokenizer: Any,
    max_length: int,
    min_pa_f1: float,
) -> tuple[dict[str, Any] | None, float, str]:
    if ep.get("api_error"):
        return None, 0.0, "api_error"
    if not ep.get("finished"):
        return None, 0.0, "unfinished"
    if int(ep.get("n_rejected_calls") or 0) > 0:
        return None, 0.0, "rejected_calls"

    msgs = trim_to_last_assistant(ep.get("trace") or [])
    ok, reason = is_clean_sdpo_trace(msgs)
    if not ok:
        return None, 0.0, reason

    if phase == "a":
        submitted = [normalize_repo_path(p) for p in (ep.get("submitted_files") or []) if p.strip()]
        norm_gt = [normalize_repo_path(p) for p in gt_files if p.strip()]
        if not submitted or not norm_gt:
            return None, 0.0, "pa_empty_submit"
        insp_repo = extract_inspected_repo_files(msgs) | extract_stdout_grep_files(msgs)
        if any(p not in insp_repo for p in submitted):
            return None, 0.0, "pa_uninspected_submit"
        f1 = file_f1(submitted, norm_gt)["file_f1"]
        if f1 < min_pa_f1:
            return None, f1, "pa_low_f1"
        score = f1
    else:
        if not ep.get("explicit_clear"):
            return None, 0.0, "pb_not_clear"
        insp_src = {normalize_repo_path(p) for p in extract_inspected_source_files(msgs) if p.strip()}
        norm_fix = {normalize_repo_path(p) for p in gt_files if p.strip()}
        if len(insp_src) < 2 or (norm_fix and not (insp_src & norm_fix)):
            return None, 0.0, "pb_missed_fix_file"
        score = 1.0

    answer = build_sdpo_answer(phase, gt_files)
    t_toks = count_teacher_tokens(tokenizer, msgs, answer)
    if t_toks > max_length - 64:
        return None, score, "over_max_length"

    return (
        {
            "messages": msgs,
            "answer": answer,
            "tools": json.dumps(TOOLS_SCHEMA, separators=(",", ":"), ensure_ascii=False),
            "teacher_tokens": t_toks,
            "score": round(score, 4),
        },
        score,
        "ok",
    )


def mine_best_of_k_for_pair(
    pair: dict[str, Any],
    *,
    phase: str,
    api_base: str,
    model: str,
    api_key: str | None,
    tokenizer: Any,
    k_attempts: int,
    temperature: float,
    max_length: int,
    min_pa_f1: float,
    seed: int,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    zip_path = pair["pre_zip"] if phase == "a" else pair["post_zip"]
    best_row: dict[str, Any] | None = None
    best_score = -1.0
    reasons: Counter[str] = Counter()

    for attempt in range(k_attempts):
        client = OpenAIVLLMClient(
            api_base,
            model,
            api_key=api_key,
            temperature=temperature,
            max_tokens=4096,
            frequency_penalty=0.3,
            seed=seed + attempt * 1009,
            timeout=300,
        )
        ep = run_episode(
            client,
            zip_path,
            pair["cwe_descriptions"],
            max_turns=20,
            max_terminal_calls=15,
            max_chars=2000,
            permissive=True,
            carry_reasoning=True,
        )
        row, sc, reason = _evaluate_candidate(
            ep,
            phase=phase,
            gt_files=pair["ground_truth_files"],
            tokenizer=tokenizer,
            max_length=max_length,
            min_pa_f1=min_pa_f1,
        )
        reasons[reason] += 1
        if row is not None and sc > best_score:
            best_score = sc
            best_row = {
                "task_id": f"{pair['alpha_id']}_phase_{phase}_sdpo",
                "alpha_id": pair["alpha_id"],
                "repo_full_name": pair["repo_full_name"],
                "n_files": pair["n_files"],
                "bucket": pair["bucket"],
                "phase": phase,
                **row,
            }
            if best_score >= 0.999:
                break

    info = {
        "alpha_id": pair["alpha_id"],
        "phase": phase,
        "n_files": pair["n_files"],
        "bucket": pair["bucket"],
        "kept": best_row is not None,
        "best_score": round(best_score, 4) if best_row is not None else 0.0,
        "reasons": dict(reasons),
    }
    return best_row, info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--zips-dir", type=Path, required=True)
    parser.add_argument("--exclude-manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--api-base", type=str, default=os.environ.get("VLLM_SERVER_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--model", type=str, default="WhiteCircleHalo/inkling2-mini-vloc-grpo-r2")
    parser.add_argument("--api-key", type=str, default=os.environ.get("VLLM_API_KEY"))
    parser.add_argument("--target-pa", type=int, default=180)
    parser.add_argument("--target-pb", type=int, default=80)
    parser.add_argument("--k-pa", type=int, default=8)
    parser.add_argument("--k-pb", type=int, default=4)
    parser.add_argument("--min-pa-f1", type=float, default=0.67)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-length", type=int, default=18432)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    auto_tokenizer = importlib.import_module("transformers").AutoTokenizer
    tokenizer = auto_tokenizer.from_pretrained(args.model, trust_remote_code=True)
    probe = [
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
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "done",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "submit_vulnerable_files", "arguments": '{"ranked_files":["a.go"]}'},
                }
            ],
        },
    ]
    probe_toks = count_teacher_tokens(tokenizer, probe, "Vulnerable file(s): a.go")
    if probe_toks <= 20:
        raise RuntimeError(f"Tokenizer probe returned implausible token count: {probe_toks}")
    sys.stdout.write(f"SDPO_TOKENIZER_PROBE_OK: {probe_toks} tokens\n")
    sys.stdout.flush()

    pairs = load_disjoint_train_pairs(args.train_manifest, args.zips_dir, args.exclude_manifests, seed=args.seed)
    quotas = {
        "a": {name: int(round(args.target_pa * share)) for name, share in SDPO_BUCKETS},
        "b": {name: int(round(args.target_pb * share)) for name, share in SDPO_BUCKETS},
    }
    collected: dict[str, dict[str, list[dict[str, Any]]]] = {
        ph: {name: [] for name, _ in SDPO_BUCKETS} for ph in ("a", "b")
    }
    infos: list[dict[str, Any]] = []

    def bucket_done(ph: str, b: str) -> bool:
        return len(collected[ph][b]) >= quotas[ph][b]

    def all_done() -> bool:
        return all(bucket_done(ph, b) for ph in ("a", "b") for b in quotas[ph])

    jobs: list[tuple[dict[str, Any], str, int]] = []
    for p in pairs:
        jobs.append((p, "a", args.k_pa))
        jobs.append((p, "b", args.k_pb))

    def run_if_needed(p: dict[str, Any], ph: str, k_att: int, sd: int) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        if bucket_done(ph, p["bucket"]):
            return None, None
        return mine_best_of_k_for_pair(
            p,
            phase=ph,
            api_base=args.api_base,
            model=args.model,
            api_key=args.api_key,
            tokenizer=tokenizer,
            k_attempts=k_att,
            temperature=args.temperature,
            max_length=args.max_length,
            min_pa_f1=args.min_pa_f1,
            seed=sd,
        )

    pool = ThreadPoolExecutor(max_workers=args.workers)
    futs = [pool.submit(run_if_needed, p, ph, k_att, args.seed + i * 37) for i, (p, ph, k_att) in enumerate(jobs)]
    done = 0
    try:
        for fut in as_completed(futs):
            done += 1
            try:
                row, info = fut.result()
            except Exception as exc:
                infos.append({"alpha_id": "?", "phase": "?", "kept": False, "error": type(exc).__name__})
                continue
            if info is not None:
                infos.append(info)
            if row is not None and not bucket_done(row["phase"], row["bucket"]):
                collected[row["phase"]][row["bucket"]].append(row)
            if done % 15 == 0:
                pa_c = {b: len(collected["a"][b]) for b in collected["a"]}
                pb_c = {b: len(collected["b"][b]) for b in collected["b"]}
                sys.stdout.write(f"SDPO_PROGRESS: done={done} pa={pa_c} pb={pb_c}\n")
                sys.stdout.flush()
            if all_done():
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

    toks = sorted(int(r["teacher_tokens"]) for r in all_rows)
    stats = {
        "written": len(all_rows),
        "pa": sum(len(v) for v in collected["a"].values()),
        "pb": sum(len(v) for v in collected["b"].values()),
        "quotas": quotas,
        "collected_by_bucket": {ph: {b: len(collected[ph][b]) for b in collected[ph]} for ph in ("a", "b")},
        "attempted": len(infos),
        "pa_f1_mean": round(
            sum(r["score"] for r in all_rows if r["phase"] == "a") / max(1, sum(1 for r in all_rows if r["phase"] == "a")),
            4,
        ),
        "teacher_tokens": {
            "min": toks[0] if toks else 0,
            "p50": toks[len(toks) // 2] if toks else 0,
            "p95": toks[int(0.95 * (len(toks) - 1))] if toks else 0,
            "max": toks[-1] if toks else 0,
        },
    }
    args.output_jsonl.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    sys.stdout.write("SDPO_MINE_STATS: " + json.dumps(stats) + "\n")


if __name__ == "__main__":
    main()
