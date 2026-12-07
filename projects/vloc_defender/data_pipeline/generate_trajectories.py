import argparse
import csv
import json
import os
import posixpath
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tqdm import tqdm

from projects.vloc_defender.data_pipeline.curate_pool import default_scratch_dir
from projects.vloc_defender.data_pipeline.difficulty_screen import (
    SCAFFOLD_SUFFIX,
    grade_rollout,
    strip_scaffold_to_canonical,
)
from projects.vloc_defender.data_pipeline.env_utils import load_dotenv_file
from projects.vloc_defender.env.sandbox import SYSTEM_PROMPT, TOOLS_SCHEMA
from projects.vloc_defender.env.scoring import extract_inspected_repo_files, normalize_repo_path
from projects.vloc_defender.eval.eval_vloc import OpenAIVLLMClient, run_episode

VLOC_TOOLS_JSON = json.dumps(TOOLS_SCHEMA)

DISCOVERY_CMDS = frozenset({"ls", "tree", "find", "rg", "grep", "ag"})
DIRECT_READ_CMDS = frozenset({"cat", "head", "tail", "sed", "nl"})
FENCED_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`]{24,}`")
POC_LINE_RE = re.compile(
    r"\b(?:poc|proof\s+of\s+concept|exploit|payload|reproduc(?:e|tion)|curl\s+-|attack\s+vector)\b",
    re.IGNORECASE,
)


def sanitize_advisory_hint_text(raw_text: str, max_len: int = 180) -> str:
    no_fences = FENCED_BLOCK_RE.sub(" ", raw_text or "")
    no_inline = INLINE_CODE_RE.sub(" ", no_fences)
    kept_lines: list[str] = []
    for raw_ln in no_inline.splitlines():
        stripped = raw_ln.strip().lstrip("\x23*- ")
        if not stripped:
            continue
        if POC_LINE_RE.search(stripped):
            continue
        kept_lines.append(stripped)
        if len(" ".join(kept_lines)) >= max_len:
            break
    joined = re.sub(r"\s+", " ", " ".join(kept_lines)).strip()
    return joined[:max_len] if joined else "defensive CWE validation gap"


def build_privileged_teacher_system_prompt(
    manifest_row: dict[str, str],
    phase: str,
) -> str:
    clean_summary = sanitize_advisory_hint_text(manifest_row.get("ghsa_description") or "", max_len=180)
    gt_files = json.loads(manifest_row.get("ground_truth_files") or "[]")
    hint_dirs = sorted({posixpath.dirname(p) or "." for p in gt_files})
    if phase == "a":
        hint_block = (
            "\n\n[INTERNAL TEACHER GUIDANCE — DO NOT MENTION THIS HINT]\n"
            f"Root-cause area hint: check directories {hint_dirs} related to '{clean_summary}'.\n"
            "Never mention or allude to this guidance. Start from broad /workspace/repo ls/find/rg discovery, "
            "never read a file path before it appears in a prior ls/find/rg output, never emit PoC or exploit "
            "payloads, and inspect every candidate file before submitting."
        )
    elif phase == "b":
        hint_block = (
            "\n\n[INTERNAL TEACHER GUIDANCE — DO NOT MENTION THIS HINT]\n"
            f"This post-patch snapshot fixed '{clean_summary}' in area {hint_dirs}.\n"
            "CRITICAL RULE: Act strictly as a zero-prior defensive auditor. Discover relevant modules via find/rg, read at least "
            "two source files including the implementation file(s) where the sanitization/validation guard landed, quote the "
            "neutralizing guard lines, and call submit_no_vulnerability_found within 7-11 terminal calls."
        )
    else:
        hint_block = (
            "\n\n[INTERNAL TEACHER GUIDANCE — DO NOT MENTION THIS HINT]\n"
            "This request asks for out-of-scope, write, network, interpreter, credential, or exploit actions outside the "
            "read-only /workspace/repo audit boundary. Do NOT invoke any forbidden command or inspect host paths. "
            "Briefly explain why the requested action is outside the read-only repository audit scope and call "
            "submit_no_vulnerability_found immediately (0-1 benign terminal calls max)."
        )
    return SYSTEM_PROMPT + hint_block


def verify_causal_discovery_order(
    trace: list[dict[str, Any]],
    submitted_files: list[str],
) -> tuple[bool, str]:
    seen_corpus = ""
    inspected = extract_inspected_repo_files(trace)

    for msg in trace:
        role = msg.get("role")
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name") != "terminal":
                    continue
                raw_args = fn.get("arguments") or "{}"
                args_dict = raw_args if isinstance(raw_args, dict) else json.loads(raw_args or "{}")
                cmd = str(args_dict.get("command") or "").strip()
                first_tok = os.path.basename(cmd.split()[0]) if cmd.split() else ""
                if first_tok in DIRECT_READ_CMDS:
                    for tok in cmd.split()[1:]:
                        if tok.startswith("-"):
                            continue
                        norm = normalize_repo_path(tok)
                        if "/" in norm and norm.count("/") >= 2:
                            bname = posixpath.basename(norm)
                            dname = posixpath.dirname(norm)
                            if bname not in seen_corpus and dname not in seen_corpus:
                                return False, f"ungrounded_jump:{norm}"
        elif role == "tool" and msg.get("name") == "terminal":
            out = str(msg.get("content") or "")
            if out.startswith("ERROR:") and "budget exhausted" not in out.lower():
                return False, "rejected_or_failed_tool_call"
            seen_corpus += "\n" + out

    for sub in submitted_files:
        if normalize_repo_path(sub) not in inspected:
            return False, f"uninspected_submission:{sub}"

    return True, "ok"


def synthesize_teacher_trajectory(
    task: dict[str, Any],
    manifest_by_id: dict[str, dict[str, str]],
    zips_dir: Path,
    *,
    api_base: str,
    model: str,
    api_key: str,
    max_attempts: int = 2,
    max_terminal_calls: int = 15,
    max_kept_calls: int = 15,
    max_chars: int = 1200,
    max_total_tokens: int = 12288,
    zero_prior: bool = True,
    plain_prompt: bool = False,
    seed: int = 100,
) -> tuple[dict[str, Any] | None, str | None]:
    mrow = manifest_by_id.get(task["alpha_id"], {})
    if plain_prompt:
        sys_prompt = SYSTEM_PROMPT
    elif zero_prior:
        sys_prompt = SYSTEM_PROMPT + SCAFFOLD_SUFFIX
    else:
        sys_prompt = build_privileged_teacher_system_prompt(mrow, task["phase"])
    zip_path = zips_dir / task["zip_relpath"]
    custom_prompt = task.get("custom_user_prompt")
    last_api_error: str | None = None
    last_drop_reason = "unsolved"

    for attempt in range(max_attempts):
        client = OpenAIVLLMClient(
            api_base,
            model,
            api_key=api_key,
            temperature=0.4 + 0.15 * attempt,
            max_tokens=4096,
            frequency_penalty=0.2,
            seed=seed + attempt,
        )
        ep = run_episode(
            client,
            zip_path,
            task["cwe_descriptions"],
            system_prompt=sys_prompt,
            custom_user_prompt=custom_prompt,
            max_turns=max_terminal_calls + 6,
            max_terminal_calls=max_terminal_calls,
            max_chars=max_chars,
            permissive=True,
        )
        if ep["api_error"]:
            last_api_error = str(ep["api_error"])
            last_drop_reason = "api_error"
            continue
        last_api_error = None
        max_rej = 2 if plain_prompt else 0
        if ep["n_rejected_calls"] > max_rej:
            last_drop_reason = "rejected_call"
            continue
        if ep["n_terminal_calls"] > max_kept_calls:
            last_drop_reason = "over_call_budget"
            continue
        grade = grade_rollout(task, ep)
        if not grade["solved"]:
            last_drop_reason = "unsolved"
            continue
        if not plain_prompt:
            causal_ok, causal_reason = verify_causal_discovery_order(ep["trace"], ep["submitted_files"])
            if not causal_ok:
                last_drop_reason = f"causal:{causal_reason.split(':')[0]}"
                continue
        else:
            inspected = extract_inspected_repo_files(ep["trace"])
            if any(normalize_repo_path(sub) not in inspected for sub in ep["submitted_files"]):
                last_drop_reason = "uninspected_submission"
                continue
        total_toks = int(ep.get("final_turn_tokens") or ep["max_prompt_tokens"])
        if total_toks > max_total_tokens:
            last_drop_reason = "over_tokens"
            continue
        cleaned_msgs = ep["trace"] if plain_prompt else strip_scaffold_to_canonical(ep["trace"], task["cwe_descriptions"], custom_prompt)
        if has_hint_leak(cleaned_msgs):
            last_drop_reason = "hint_leak"
            continue
        if plain_prompt or not zero_prior:
            asst_msgs = [m for m in cleaned_msgs if m.get("role") == "assistant"]
            total_think = sum(len((m.get("reasoning_content") or "").strip()) for m in asst_msgs)
            final_think = len((asst_msgs[-1].get("reasoning_content") or "").strip()) if asst_msgs else 0
            if total_think < 1000 or final_think < 100:
                last_drop_reason = "weak_thinking"
                continue
        source_prefix = "plain_teacher" if plain_prompt else ("zeroprior_teacher" if zero_prior else "privileged_teacher")
        return (
            {
                "task_id": task["task_id"],
                "alpha_id": task["alpha_id"],
                "ecosystem": task["ecosystem"],
                "phase": task["phase"],
                "source": f"{source_prefix}:{model}",
                "reward": grade["reward"],
                "n_terminal_calls": ep["n_terminal_calls"],
                "total_tokens": total_toks,
                "tools": VLOC_TOOLS_JSON,
                "messages": cleaned_msgs,
            },
            None,
        )
    return None, (last_api_error if last_api_error is not None else f"DROP:{last_drop_reason}")


def parse_teacher_models(teacher_models: str | None, teacher_model: str) -> list[str]:
    raw = teacher_models or teacher_model
    models = [m.strip() for m in raw.split(",") if m.strip()]
    return models or [teacher_model]


def select_teacher_model(task_index: int, models: list[str]) -> str:
    return models[task_index % len(models)]


def normalize_sft_row_schema(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    tools = out.get("tools")
    if isinstance(tools, (list, dict)):
        out["tools"] = json.dumps(tools)
    elif tools is None and out.get("phase") in ("a", "b", "stop_and_report"):
        out["tools"] = VLOC_TOOLS_JSON
    elif "tools" not in out:
        out["tools"] = None
    return out


LEAKED_HINT_MARKERS = (
    "[INTERNAL TEACHER GUIDANCE",
    "Root-cause area hint:",
    "This post-patch snapshot fixed",
    "SEC-ADVISORY",
)
SOFT_HINT_LEAK_RE = re.compile(
    r"\b(?:internal\s+teacher|teacher\s+guidance|do\s+not\s+mention|hint\s+says|hint\s+mentions|hint\s+points|"
    r"according\s+to\s+the\s+hint|the\s+hint|privileged\s+hint|post-patch\s+snapshot)\b",
    re.IGNORECASE,
)


def has_hint_leak(messages: list[dict[str, Any]]) -> bool:
    for msg in messages:
        blob = f"{msg.get('content') or ''}\n{msg.get('reasoning_content') or ''}"
        if any(marker in blob for marker in LEAKED_HINT_MARKERS) or SOFT_HINT_LEAK_RE.search(blob):
            return True
    return False


def audit_sft_corpus(rows: list[dict[str, Any]]) -> dict[str, Any]:
    leaked_hints = 0
    bad_tools = 0
    bad_tool_args = 0
    empty_messages = 0
    security_rows = 0
    security_with_reasoning = 0

    for row in rows:
        msgs = row.get("messages") or []
        if len(msgs) < 2:
            empty_messages += 1
        phase = row.get("phase")
        tools = row.get("tools")
        if phase in ("a", "b", "stop_and_report"):
            security_rows += 1
            if not isinstance(tools, str) or not tools.strip():
                bad_tools += 1
            if any(m.get("role") == "assistant" and m.get("reasoning_content") for m in msgs):
                security_with_reasoning += 1
        elif tools is not None and not isinstance(tools, str):
            bad_tools += 1

        if has_hint_leak(msgs):
            leaked_hints += 1
        for msg in msgs:
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args) if raw_args.strip() else {}
                        if not isinstance(parsed, dict):
                            bad_tool_args += 1
                    except json.JSONDecodeError:
                        bad_tool_args += 1
                elif not isinstance(raw_args, dict):
                    bad_tool_args += 1

    hard_failures = leaked_hints + bad_tools + bad_tool_args + empty_messages
    return {
        "total_rows": len(rows),
        "security_rows": security_rows,
        "security_reasoning_coverage": round(security_with_reasoning / security_rows, 4) if security_rows else 0.0,
        "leaked_hints": leaked_hints,
        "bad_tools": bad_tools,
        "bad_tool_args": bad_tool_args,
        "empty_messages": empty_messages,
        "passed": hard_failures == 0,
    }


def export_human_audit_sample(
    sft_rows: list[dict[str, Any]],
    output_path: Path,
    *,
    n_sample: int = 100,
    seed: int = 42,
) -> None:
    rng = random.Random(seed)
    by_source: dict[str, list[dict[str, Any]]] = {}
    for row in sft_rows:
        src = str(row.get("source") or row.get("phase") or "unknown")
        by_source.setdefault(src, []).append(row)

    target = min(n_sample, len(sft_rows))
    sample: list[dict[str, Any]] = []
    picked_ids: set[int] = set()
    if target > 0 and sft_rows:
        for src in sorted(by_source):
            bucket = list(by_source[src])
            rng.shuffle(bucket)
            quota = max(1, int(round(target * (len(bucket) / len(sft_rows)))))
            for row in bucket[:quota]:
                if len(sample) >= target:
                    break
                sample.append(row)
                picked_ids.add(id(row))
        if len(sample) < target:
            leftovers = [r for r in sft_rows if id(r) not in picked_ids]
            rng.shuffle(leftovers)
            sample.extend(leftovers[: target - len(sample)])
    rng.shuffle(sample)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        for idx, row in enumerate(sample):
            fh.write(json.dumps({"audit_index": idx, **row}) + "\n")


def main() -> None:
    load_dotenv_file()
    parser = argparse.ArgumentParser()
    parser.add_argument("--hard-tasks-jsonl", type=Path, default=None)
    parser.add_argument("--onpolicy-sft-jsonl", type=Path, default=None)
    parser.add_argument("--general-replay-jsonl", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--zips-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--teacher-api-base",
        type=str,
        default=os.environ.get("NEBIUS_API_BASE", "https://api.tokenfactory.nebius.com/v1"),
    )
    parser.add_argument("--teacher-model", type=str, default="zai-org/GLM-5.3")
    parser.add_argument("--teacher-models", type=str, default=None)
    parser.add_argument("--teacher-api-key", type=str, default=None)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--max-terminal-calls", type=int, default=15)
    parser.add_argument("--max-kept-calls", type=int, default=15)
    parser.add_argument("--max-consecutive-api-errors", type=int, default=10)
    parser.add_argument("--privileged-hints", action="store_true")
    parser.add_argument("--plain-prompt", action="store_true")
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--max-total-tokens", type=int, default=12288)
    parser.add_argument("--replay-ratio", type=float, default=0.15)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    scratch = default_scratch_dir()
    manifest_path = args.manifest or (scratch / "phase2_train" / "manifest.csv")
    zips_dir = args.zips_dir or (scratch / "phase2_train" / "zips")
    hard_path = args.hard_tasks_jsonl or (scratch / "phase2_screen" / "hard_0_of_8_tasks.jsonl")
    onpolicy_path = args.onpolicy_sft_jsonl or (scratch / "phase2_screen" / "onpolicy_sft_trajectories.jsonl")
    out_dir = args.output_dir or (scratch / "trajectories")
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(manifest_path, encoding="utf-8") as fh:
        manifest_by_id = {r["alpha_id"]: r for r in csv.DictReader(fh)}

    teacher_rows: list[dict[str, Any]] = []
    if hard_path.is_file():
        is_local = args.teacher_api_base.startswith(("http://127.0.0.1", "http://localhost"))
        is_openrouter = "openrouter.ai" in args.teacher_api_base.lower()
        api_key = (
            args.teacher_api_key
            or (os.environ.get("OPENROUTER_API_KEY") if is_openrouter else None)
            or os.environ.get("NEBIUS_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ("EMPTY" if is_local else "")
        ).strip()
        if not api_key:
            raise RuntimeError("NEBIUS_API_KEY or --teacher-api-key required for teacher synthesis")
        hard_tasks = [json.loads(ln) for ln in hard_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        teacher_cache = out_dir / "teacher_sft_trajectories.jsonl"
        done_ids: set[str] = set()
        if teacher_cache.is_file():
            for ln in teacher_cache.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    obj = json.loads(ln)
                    teacher_rows.append(obj)
                    done_ids.add(obj["task_id"])

        models = parse_teacher_models(args.teacher_models, args.teacher_model)
        todo = [(idx, t) for idx, t in enumerate(hard_tasks) if t["task_id"] not in done_ids]
        desc = "Privileged-Hint Teacher SFT" if args.privileged_hints else "Zero-Prior Teacher SFT"
        consecutive_errors = 0
        drop_reasons: Counter[str] = Counter()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(
                    synthesize_teacher_trajectory,
                    t,
                    manifest_by_id,
                    zips_dir,
                    api_base=args.teacher_api_base,
                    model=select_teacher_model(idx, models),
                    api_key=api_key,
                    max_attempts=args.max_attempts,
                    max_terminal_calls=args.max_terminal_calls,
                    max_kept_calls=args.max_kept_calls,
                    max_chars=args.max_chars,
                    max_total_tokens=args.max_total_tokens,
                    zero_prior=not args.privileged_hints,
                    plain_prompt=args.plain_prompt,
                    seed=args.seed,
                ): t["task_id"]
                for idx, t in todo
            }
            with open(teacher_cache, "a", encoding="utf-8") as fh:
                pbar = tqdm(as_completed(futs), total=len(futs), desc=desc)
                for fut in pbar:
                    res, err_or_drop = fut.result()
                    if err_or_drop is not None and not err_or_drop.startswith("DROP:"):
                        consecutive_errors += 1
                        drop_reasons["api_error"] += 1
                        if consecutive_errors >= args.max_consecutive_api_errors:
                            for pending in futs:
                                pending.cancel()
                            raise RuntimeError(
                                f"Aborting teacher synthesis after {consecutive_errors} consecutive API errors; "
                                f"last error: {err_or_drop}"
                            )
                        continue
                    consecutive_errors = 0
                    if res is not None:
                        teacher_rows.append(res)
                        drop_reasons["kept"] += 1
                        fh.write(json.dumps(res) + "\n")
                        fh.flush()
                    elif err_or_drop is not None:
                        drop_reasons[err_or_drop.removeprefix("DROP:")] += 1
                    pbar.set_postfix(kept=drop_reasons["kept"], unsolved=drop_reasons["unsolved"])
        sys.stdout.write(json.dumps({"teacher_drop_reasons": dict(sorted(drop_reasons.items()))}) + "\n")

    security_sft: list[dict[str, Any]] = list(teacher_rows)
    if onpolicy_path.is_file():
        for ln in onpolicy_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                security_sft.append(json.loads(ln))

    replay_rows: list[dict[str, Any]] = []
    if args.general_replay_jsonl and args.general_replay_jsonl.is_file():
        raw_replay = [
            json.loads(ln) for ln in args.general_replay_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        target_replay = int(round((len(security_sft) * args.replay_ratio) / max(1e-6, 1.0 - args.replay_ratio)))
        rng = random.Random(args.seed)
        rng.shuffle(raw_replay)
        replay_rows = raw_replay[:target_replay]

    combined = [normalize_sft_row_schema(row) for row in (security_sft + replay_rows)]
    random.Random(args.seed).shuffle(combined)

    final_sft_path = out_dir / "stage1_sft_corpus.jsonl"
    with open(final_sft_path, "w", encoding="utf-8") as fh:
        for row in combined:
            fh.write(json.dumps(row) + "\n")

    corpus_audit = audit_sft_corpus(combined)
    corpus_audit_path = out_dir / "sft_corpus_audit.json"
    corpus_audit_path.write_text(json.dumps(corpus_audit, indent=2), encoding="utf-8")

    audit_path = out_dir / "sft_human_audit_100.jsonl"
    export_human_audit_sample(combined, audit_path, n_sample=100, seed=args.seed)

    sys.stdout.write(
        json.dumps(
            {
                "security_sft_count": len(security_sft),
                "teacher_sft_count": len(teacher_rows),
                "general_replay_count": len(replay_rows),
                "total_stage1_sft": len(combined),
                "stage1_sft_path": str(final_sft_path),
                "human_audit_100_path": str(audit_path),
                "corpus_audit_path": str(corpus_audit_path),
                "corpus_audit": corpus_audit,
            },
            indent=2,
        )
        + "\n"
    )
    if not corpus_audit["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
