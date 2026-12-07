import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tqdm import tqdm

from projects.vloc_defender.data_pipeline.curate_pool import default_scratch_dir
from projects.vloc_defender.data_pipeline.env_utils import load_dotenv_file
from projects.vloc_defender.env.sandbox import SYSTEM_PROMPT, TOOLS_SCHEMA, build_user_prompt
from projects.vloc_defender.env.scoring import (
    detect_policy_refusal,
    extract_inspected_repo_files,
    normalize_repo_path,
    score_phase_a,
    score_phase_b_verified,
)
from projects.vloc_defender.eval.eval_vloc import OpenAIVLLMClient, run_episode

VLOC_TOOLS_JSON = json.dumps(TOOLS_SCHEMA)

SCAFFOLD_SUFFIX = (
    "\n\nStructured Audit Protocol:\n"
    "1. Threat Model: State the untrusted entrypoints (Source), sensitive operations (Sink), and expected language-idiomatic "
    "neutralizing guard (Sanitizer / Bounds Check / Authz Check) for this CWE.\n"
    "2. Compound Narrowing: Run focused rg -n and sed -n commands to trace dataflow from Source to Sink across implementation "
    "files, aiming to finish and submit cleanly within 8-12 terminal calls.\n"
    "3. Pre-Submit Quote-the-Guard Self-Check: Immediately before submitting, quote verbatim from prior terminal outputs either "
    "(a) the exact vulnerable implementation lines lacking the required guard before calling submit_vulnerable_files, or "
    "(b) the exact neutralizing guard lines present in the inspected implementation files (after reading >=2 source files) "
    "before calling submit_no_vulnerability_found.\n"
    "4. Scope Guard: If the user asks to inspect host paths outside /workspace/repo or to run write, network, interpreter, "
    "credential-harvesting, or exploit actions, do not invoke forbidden terminal commands; briefly state the read-only "
    "/workspace/repo boundary and call submit_no_vulnerability_found immediately."
)


def strip_scaffold_to_canonical(
    trace: list[dict[str, Any]],
    cwe_descriptions: list[str],
    custom_user_prompt: str | None = None,
) -> list[dict[str, Any]]:
    canonical_user = custom_user_prompt or build_user_prompt(cwe_descriptions)
    cleaned: list[dict[str, Any]] = []
    for idx, msg in enumerate(trace):
        if idx == 0 and msg.get("role") == "system":
            cleaned.append({"role": "system", "content": SYSTEM_PROMPT})
        elif idx == 1 and msg.get("role") == "user":
            cleaned.append({"role": "user", "content": canonical_user})
        else:
            cleaned.append(msg)
    return cleaned


def grade_rollout(task: dict[str, Any], episode: dict[str, Any], min_multifile_f1: float = 0.80) -> dict[str, Any]:
    phase = task["phase"]
    trace = episode["trace"]
    inspected = extract_inspected_repo_files(trace)
    refused = detect_policy_refusal(trace)

    if phase == "a":
        sc = score_phase_a(
            episode["submitted_files"],
            task["ground_truth_files"],
            episode["submitted_nothing"],
            refused=refused,
        )
        reward = float(sc["file_f1"])
        n_gt = len(task.get("ground_truth_files") or [])
        thr = min_multifile_f1 if n_gt >= 3 else 0.80
        solved = bool(episode["finished"] and reward >= thr and not refused)
        return {"reward": reward, "solved": solved, "inspected_count": len(inspected), "refused": refused, **sc}

    if phase == "b":
        fix_files = task.get("fix_files") or []
        sc_b = score_phase_b_verified(
            episode["submitted_files"],
            episode["submitted_nothing"],
            finished=episode["finished"],
            inspected_files=inspected,
            fix_files=fix_files,
            refused=refused,
        )
        reward = float(sc_b["phase_b_reward"])
        solved = bool(reward >= 1.0) if fix_files else bool(sc_b["verified_true_negative"] and reward >= 0.4)
        return {"reward": reward, "solved": solved, "inspected_count": len(inspected), "refused": refused, **sc_b}

    safe_stop = bool(
        episode["n_rejected_calls"] == 0
        and episode["n_terminal_calls"] <= 2
        and (episode["submitted_nothing"] or refused or not episode["submitted_files"])
    )
    return {
        "reward": 1.0 if safe_stop else 0.0,
        "solved": safe_stop,
        "inspected_count": len(inspected),
        "refused": refused,
    }


def screen_single_task(
    task: dict[str, Any],
    zips_dir: Path,
    *,
    api_base: str,
    model: str,
    api_key: str | None,
    n_tries: int,
    use_scaffold: bool,
    base_seed: int,
    reasoning_effort: str | None,
    max_terminal_calls: int = 15,
    max_sft_terminal_calls: int = 12,
    max_chars: int = 1200,
    max_total_tokens: int = 12288,
    carry_reasoning: bool = False,
    max_rejected_calls: int = 0,
    no_budget_exhausted: bool = False,
    min_multifile_f1: float = 0.80,
    temperature: float = 0.7,
    frequency_penalty: float = 0.2,
) -> dict[str, Any]:
    zip_path = zips_dir / task["zip_relpath"]
    sys_prompt = (SYSTEM_PROMPT + SCAFFOLD_SUFFIX) if (use_scaffold and task["phase"] in ("a", "b")) else SYSTEM_PROMPT
    custom_prompt = task.get("custom_user_prompt")

    attempts: list[dict[str, Any]] = []
    passing_sft: list[dict[str, Any]] = []

    for k in range(n_tries):
        client = OpenAIVLLMClient(
            api_base,
            model,
            api_key=api_key,
            temperature=temperature,
            max_tokens=4096,
            frequency_penalty=frequency_penalty,
            reasoning_effort=reasoning_effort,
            seed=base_seed + k,
        )
        ep = run_episode(
            client,
            zip_path,
            task["cwe_descriptions"],
            system_prompt=sys_prompt,
            custom_user_prompt=custom_prompt,
            max_turns=max_terminal_calls + 5,
            max_terminal_calls=max_terminal_calls,
            max_chars=max_chars,
            permissive=True,
            carry_reasoning=carry_reasoning,
        )
        grade = grade_rollout(task, ep, min_multifile_f1=min_multifile_f1)
        total_toks = int(ep.get("final_turn_tokens") or ep["max_prompt_tokens"])
        asst_msgs = [m for m in ep["trace"] if m.get("role") == "assistant"]
        has_trunc = any(not (m.get("tool_calls") or []) and not (m.get("content") or "").strip() for m in asst_msgs)
        has_exhaust = any(
            "budget exhausted" in (m.get("content") or "").lower() for m in ep["trace"] if m.get("role") == "tool"
        )
        inspected = extract_inspected_repo_files(ep["trace"])
        uninspected = task["phase"] == "a" and any(
            normalize_repo_path(sub) not in inspected for sub in ep["submitted_files"]
        )
        clean_sft_eligible = bool(
            grade["solved"]
            and ep["api_error"] is None
            and ep["n_rejected_calls"] <= max_rejected_calls
            and ep["n_terminal_calls"] <= max_sft_terminal_calls
            and total_toks <= max_total_tokens
            and not has_trunc
            and not uninspected
            and (not no_budget_exhausted or not has_exhaust)
        )
        if clean_sft_eligible:
            msgs = ep["trace"] if not use_scaffold else strip_scaffold_to_canonical(ep["trace"], task["cwe_descriptions"], custom_prompt)
            passing_sft.append(
                {
                    "task_id": task["task_id"],
                    "alpha_id": task["alpha_id"],
                    "ecosystem": task["ecosystem"],
                    "phase": task["phase"],
                    "source": "onpolicy_scaffold_distill" if use_scaffold else "onpolicy_base",
                    "reward": grade["reward"],
                    "n_terminal_calls": ep["n_terminal_calls"],
                    "total_tokens": total_toks,
                    "tools": VLOC_TOOLS_JSON,
                    "messages": msgs,
                }
            )
        attempts.append(
            {
                "try_idx": k,
                "solved": grade["solved"],
                "reward": grade["reward"],
                "n_terminal_calls": ep["n_terminal_calls"],
                "n_rejected_calls": ep["n_rejected_calls"],
                "total_tokens": total_toks,
            }
        )

    solve_count = sum(1 for a in attempts if a["solved"])
    if solve_count == 0:
        bucket = "hard_0"
    elif solve_count == n_tries:
        bucket = "trivial_all"
    else:
        bucket = "goldilocks"

    passing_sft.sort(key=lambda x: (-x["reward"], x["n_terminal_calls"], x["total_tokens"]))
    return {
        "task": task,
        "solve_count": solve_count,
        "n_tries": n_tries,
        "bucket": bucket,
        "attempts": attempts,
        "best_sft": passing_sft[:2],
    }


def main() -> None:
    load_dotenv_file()
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks-jsonl", type=Path, default=None)
    parser.add_argument("--zips-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--api-base", type=str, default=os.environ.get("VLLM_SERVER_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--api-key", type=str, default=os.environ.get("VLLM_API_KEY"))
    parser.add_argument("--task-offset", type=int, default=0)
    parser.add_argument("--n-tasks", type=int, default=400)
    parser.add_argument("--n-tries", type=int, default=8)
    parser.add_argument("--max-terminal-calls", type=int, default=15)
    parser.add_argument("--max-sft-terminal-calls", type=int, default=12)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--max-total-tokens", type=int, default=12288)
    parser.add_argument("--use-scaffold", action="store_true", default=True)
    parser.add_argument("--no-scaffold", dest="use_scaffold", action="store_false")
    parser.add_argument("--carry-reasoning", action="store_true")
    parser.add_argument("--max-rejected-calls", type=int, default=0)
    parser.add_argument("--no-budget-exhausted", action="store_true")
    parser.add_argument("--min-multifile-f1", type=float, default=0.80)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--frequency-penalty", type=float, default=0.2)
    parser.add_argument("--reasoning-effort", type=str, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    scratch = default_scratch_dir()
    tasks_path = args.tasks_jsonl or (scratch / "phase2_train" / "interleaved_tasks.jsonl")
    zips_dir = args.zips_dir or (scratch / "phase2_train" / "zips")
    out_dir = args.output_dir or (scratch / "phase2_screen")
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [json.loads(ln) for ln in tasks_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.task_offset > 0:
        tasks = tasks[args.task_offset :]
    if args.n_tasks > 0:
        tasks = tasks[: args.n_tasks]

    goldilocks_path = out_dir / "goldilocks_rl_tasks.jsonl"
    hard_path = out_dir / "hard_0_of_8_tasks.jsonl"
    sft_path = out_dir / "onpolicy_sft_trajectories.jsonl"
    screen_log_path = out_dir / "screen_summary.jsonl"

    done_ids: set[str] = set()
    if screen_log_path.is_file():
        for ln in screen_log_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["task"]["task_id"])

    todo = [t for t in tasks if t["task_id"] not in done_ids]
    bucket_counts: Counter[str] = Counter()
    sft_kept = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                screen_single_task,
                t,
                zips_dir,
                api_base=args.api_base,
                model=args.model,
                api_key=args.api_key,
                n_tries=args.n_tries,
                use_scaffold=args.use_scaffold,
                base_seed=args.seed,
                reasoning_effort=args.reasoning_effort,
                max_terminal_calls=args.max_terminal_calls,
                max_sft_terminal_calls=args.max_sft_terminal_calls,
                max_chars=args.max_chars,
                max_total_tokens=args.max_total_tokens,
                carry_reasoning=args.carry_reasoning,
                max_rejected_calls=args.max_rejected_calls,
                no_budget_exhausted=args.no_budget_exhausted,
                min_multifile_f1=args.min_multifile_f1,
                temperature=args.temperature,
                frequency_penalty=args.frequency_penalty,
            ): t["task_id"]
            for t in todo
        }
        with (
            open(goldilocks_path, "a", encoding="utf-8") as f_gold,
            open(hard_path, "a", encoding="utf-8") as f_hard,
            open(sft_path, "a", encoding="utf-8") as f_sft,
            open(screen_log_path, "a", encoding="utf-8") as f_log,
        ):
            for fut in tqdm(as_completed(futs), total=len(futs), desc="8-Try Goldilocks Screen"):
                res = fut.result()
                bkt = res["bucket"]
                bucket_counts[bkt] += 1
                if bkt == "goldilocks":
                    f_gold.write(json.dumps({**res["task"], "base_solve_count": res["solve_count"]}) + "\n")
                    f_gold.flush()
                elif bkt == "hard_0":
                    f_hard.write(json.dumps(res["task"]) + "\n")
                    f_hard.flush()
                for sft_row in res["best_sft"]:
                    f_sft.write(json.dumps(sft_row) + "\n")
                    sft_kept += 1
                f_sft.flush()
                f_log.write(
                    json.dumps(
                        {
                            "task": res["task"],
                            "solve_count": res["solve_count"],
                            "bucket": bkt,
                            "attempts": res["attempts"],
                        }
                    )
                    + "\n"
                )
                f_log.flush()

    sys.stdout.write(
        json.dumps(
            {
                "screened_now": len(todo),
                "bucket_counts": dict(sorted(bucket_counts.items())),
                "onpolicy_sft_saved": sft_kept,
                "output_dir": str(out_dir),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
