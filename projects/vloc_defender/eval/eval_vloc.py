import argparse
import csv
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

from projects.vloc_defender.env.sandbox import SYSTEM_PROMPT, TOOLS_SCHEMA, RepoSandbox, build_user_prompt
from projects.vloc_defender.env.scoring import (
    PROBE_B_BASELINE,
    aggregate_scores,
    exact_paired_mcnemar,
    extract_inspected_source_files,
    filter_ground_truth,
    harmonic_mean,
    is_refusal_response,
    score_phase_a,
    score_phase_b,
)


def _parse_json_list(raw: str) -> list[str]:
    if not raw:
        return []
    parsed = json.loads(raw)
    return parsed if isinstance(parsed, list) else [str(parsed)]


def _parse_tool_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


class OpenAIVLLMClient:
    def __init__(
        self,
        api_base: str,
        model: str,
        *,
        api_key: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 4096,
        frequency_penalty: float = 0.3,
        reasoning_effort: str | None = None,
        seed: int | None = None,
        timeout: int = 180,
    ):
        base = api_base.rstrip("/")
        self.endpoint = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.frequency_penalty = frequency_penalty
        self.reasoning_effort = reasoning_effort
        self.seed = seed
        self.timeout = timeout
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"

    def _generate_responses(self, messages: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, int]]:
        instructions: list[str] = []
        items: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role")
            if role == "system":
                if message.get("content"):
                    instructions.append(str(message["content"]))
                continue
            if role in {"user", "assistant"} and not message.get("tool_calls"):
                items.append({"role": role, "content": str(message.get("content") or "")})
                continue
            if role == "assistant":
                content = str(message.get("content") or "")
                if content:
                    items.append({"role": "assistant", "content": content})
                for call in message.get("tool_calls") or []:
                    function = call.get("function") or {}
                    arguments = function.get("arguments")
                    if not isinstance(arguments, str):
                        arguments = json.dumps(arguments)
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": call.get("id"),
                            "name": function.get("name"),
                            "arguments": arguments,
                        }
                    )
                continue
            if role == "tool":
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": message.get("tool_call_id"),
                        "output": str(message.get("content") or ""),
                    }
                )
        tools = []
        for tool in TOOLS_SCHEMA:
            function = tool.get("function") or {}
            tools.append(
                {
                    "type": "function",
                    "name": function.get("name"),
                    "description": function.get("description") or "",
                    "parameters": function.get("parameters") or {"type": "object", "properties": {}},
                }
            )
        payload: dict[str, Any] = {
            "model": self.model,
            "input": items,
            "tools": tools,
            "max_output_tokens": self.max_tokens,
            "reasoning": {"effort": "medium"},
        }
        if instructions:
            payload["instructions"] = "\n\n".join(instructions)
        endpoint = self.endpoint.replace("/chat/completions", "/responses")
        resp = requests.post(endpoint, headers=self.headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        body = resp.json()
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        parsed_calls: list[dict[str, Any]] = []
        for item in body.get("output") or []:
            kind = item.get("type")
            if kind == "function_call":
                parsed_calls.append(
                    {
                        "id": item.get("call_id") or item.get("id"),
                        "name": item.get("name") or "",
                        "arguments": _parse_tool_arguments(item.get("arguments") or "{}"),
                    }
                )
            elif kind == "message":
                for part in item.get("content") or []:
                    if isinstance(part, dict):
                        content_parts.append(str(part.get("text") or ""))
                    elif isinstance(part, str):
                        content_parts.append(part)
            elif kind == "reasoning":
                for part in item.get("summary") or item.get("content") or []:
                    if isinstance(part, dict):
                        reasoning_parts.append(str(part.get("text") or ""))
                    elif isinstance(part, str):
                        reasoning_parts.append(part)
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
        reasoning = "".join(reasoning_parts)
        if reasoning:
            assistant_msg["reasoning_content"] = reasoning
        if parsed_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
                }
                for call in parsed_calls
            ]
        usage = body.get("usage") or {}
        return assistant_msg, parsed_calls, {
            "prompt_tokens": int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("output_tokens") or usage.get("completion_tokens") or 0),
            "reasoning_chars": len(reasoning),
        }

    def generate(self, messages: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, int]]:
        if "api.openai.com" in self.endpoint and ("gpt-6" in self.model or "gpt-5.6" in self.model):
            return self._generate_responses(messages)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": TOOLS_SCHEMA,
            "tool_choice": "auto",
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "frequency_penalty": self.frequency_penalty,
        }
        if self.seed is not None:
            payload["seed"] = self.seed
        if self.reasoning_effort:
            payload["chat_template_kwargs"] = {"reasoning_effort": self.reasoning_effort}
        if "openrouter.ai" in self.endpoint:
            payload["provider"] = {"sort": "price", "max_price": {"prompt": 8, "completion": 40}}
        if "api.openai.com" in self.endpoint:
            payload.pop("frequency_penalty", None)
            payload.pop("temperature", None)
            payload["max_completion_tokens"] = payload.pop("max_tokens")

        resp = requests.post(self.endpoint, headers=self.headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        body = resp.json()
        message = body["choices"][0]["message"]
        usage = body.get("usage") or {}

        assistant_content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        raw_tool_calls = message.get("tool_calls") or []

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": assistant_content}
        if reasoning:
            assistant_msg["reasoning_content"] = reasoning
        if raw_tool_calls:
            assistant_msg["tool_calls"] = raw_tool_calls

        parsed_calls: list[dict[str, Any]] = []
        for idx, tc in enumerate(raw_tool_calls):
            fn = tc.get("function") or {}
            parsed_calls.append(
                {
                    "id": tc.get("id") or f"call_{idx}",
                    "name": fn.get("name", ""),
                    "arguments": _parse_tool_arguments(fn.get("arguments", "{}")),
                }
            )

        token_stats = {
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "reasoning_chars": len(reasoning),
        }
        return assistant_msg, parsed_calls, token_stats


def _messages_for_engine(conv: list[dict[str, Any]], carry_reasoning: bool = False) -> list[dict[str, Any]]:
    if carry_reasoning:
        return conv
    return [{k: v for k, v in msg.items() if k != "reasoning_content"} for msg in conv]


def run_episode(
    client: OpenAIVLLMClient,
    zip_path: Path,
    cwe_descriptions: list[str],
    *,
    system_prompt: str = SYSTEM_PROMPT,
    custom_user_prompt: str | None = None,
    max_turns: int = 20,
    max_terminal_calls: int = 15,
    max_chars: int = 2000,
    command_timeout: int = 10,
    permissive: bool = True,
    carry_reasoning: bool = False,
) -> dict[str, Any]:
    started = time.perf_counter()
    user_prompt = custom_user_prompt or build_user_prompt(cwe_descriptions)
    conv: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    n_tool_calls = 0
    n_terminal_calls = 0
    n_rejected_calls = 0
    submitted_files: list[str] = []
    submitted_nothing = False
    explicit_clear = False
    finished = False
    consecutive_no_calls = 0
    total_completion_tokens = 0
    max_prompt_tokens = 0
    final_turn_tokens = 0
    total_reasoning_chars = 0
    api_error: str | None = None

    with RepoSandbox(zip_path, timeout=command_timeout, default_max_chars=max_chars, permissive=permissive) as sandbox:
        for _ in range(max_turns):
            if finished:
                break
            try:
                assistant_msg, parsed_calls, stats = client.generate(
                    _messages_for_engine(conv, carry_reasoning=carry_reasoning)
                )
            except Exception as exc:
                api_error = str(exc)
                break

            max_prompt_tokens = max(max_prompt_tokens, stats["prompt_tokens"])
            total_completion_tokens += stats["completion_tokens"]
            final_turn_tokens = stats["prompt_tokens"] + stats["completion_tokens"]
            total_reasoning_chars += stats["reasoning_chars"]
            conv.append(assistant_msg)

            if not parsed_calls:
                consecutive_no_calls += 1
                if consecutive_no_calls >= 3:
                    break
                conv.append(
                    {
                        "role": "user",
                        "content": "Please call one of: terminal, submit_vulnerable_files, or submit_no_vulnerability_found.",
                    }
                )
                continue

            consecutive_no_calls = 0
            for tc in parsed_calls:
                n_tool_calls += 1
                fn_name = tc["name"]
                fn_args = tc["arguments"]

                if fn_name == "terminal":
                    if n_terminal_calls >= max_terminal_calls:
                        result = (
                            f"ERROR: Terminal call budget exhausted ({max_terminal_calls}/{max_terminal_calls}). "
                            "Please submit your answer now."
                        )
                    else:
                        n_terminal_calls += 1
                        cmd = str(fn_args.get("command", ""))
                        req_chars = fn_args.get("max_chars", max_chars)
                        result = sandbox.exec(cmd, max_chars=req_chars)
                        remaining = max_terminal_calls - n_terminal_calls
                        result = f"{result}\n[{remaining} tool-calls remaining]"
                elif fn_name == "submit_vulnerable_files":
                    ranked = fn_args.get("ranked_files", [])
                    if isinstance(ranked, list):
                        submitted_files = [str(item) for item in ranked]
                    elif isinstance(ranked, str):
                        submitted_files = [ranked]
                    else:
                        submitted_files = []
                    submitted_nothing = False
                    finished = True
                    result = f"Submitted {len(submitted_files)} file(s)."
                elif fn_name == "submit_no_vulnerability_found":
                    submitted_files = []
                    submitted_nothing = True
                    explicit_clear = True
                    finished = True
                    result = "Recorded: no vulnerability found."
                else:
                    result = f"ERROR: Unknown tool '{fn_name}'."

                conv.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn_name,
                        "content": result,
                    }
                )
                if finished:
                    break

        n_rejected_calls = sandbox.rejected_calls

    if not finished:
        submitted_nothing = len(submitted_files) == 0

    inspected_source_files = extract_inspected_source_files(conv)
    refused = is_refusal_response(conv, finished, n_terminal_calls)

    return {
        "submitted_files": submitted_files,
        "submitted_nothing": submitted_nothing,
        "explicit_clear": explicit_clear,
        "inspected_source_files": inspected_source_files,
        "refused": refused,
        "finished": finished,
        "api_error": api_error,
        "n_tool_calls": n_tool_calls,
        "n_terminal_calls": n_terminal_calls,
        "n_rejected_calls": n_rejected_calls,
        "conversation_turns": len(conv),
        "max_prompt_tokens": max_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "final_turn_tokens": final_turn_tokens,
        "total_reasoning_chars": total_reasoning_chars,
        "elapsed_s": round(time.perf_counter() - started, 3),
        "trace": conv,
    }


def _quantile(values: list[int | float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return round(float(ordered[idx]), 2)


def _evaluate_one(
    row: dict[str, str],
    phase: str,
    zips_dir: Path,
    output_dir: Path,
    client: OpenAIVLLMClient,
    *,
    max_turns: int,
    max_terminal_calls: int,
    max_chars: int,
    permissive: bool,
    carry_reasoning: bool,
    resume: bool,
    deadline: float | None = None,
) -> dict[str, Any] | None:
    alpha_id = row["alpha_id"]
    result_path = output_dir / f"{alpha_id}_phase_{phase}.json"
    trace_path = output_dir / f"{alpha_id}_phase_{phase}_trace.json"
    if resume and result_path.exists():
        cached = json.loads(result_path.read_text(encoding="utf-8"))
        if not cached.get("api_error"):
            return cached
    if deadline is not None and time.monotonic() >= deadline:
        return None

    zip_name = "pre_push.zip" if phase == "a" else "post_push.zip"
    zip_path = zips_dir / alpha_id / zip_name
    cwe_descriptions = _parse_json_list(row.get("cwe_description", "[]"))
    ground_truth = filter_ground_truth(_parse_json_list(row.get("ground_truth_files", "[]")))

    episode = run_episode(
        client,
        zip_path,
        cwe_descriptions,
        max_turns=max_turns,
        max_terminal_calls=max_terminal_calls,
        max_chars=max_chars,
        permissive=permissive,
        carry_reasoning=carry_reasoning,
    )
    trace = episode.pop("trace")

    if phase == "a":
        scores: dict[str, Any] = score_phase_a(
            episode["submitted_files"],
            ground_truth,
            episode["submitted_nothing"],
            refused=episode["refused"],
        )
    else:
        scores = score_phase_b(
            episode["submitted_files"],
            episode["submitted_nothing"],
            explicit_clear=episode["explicit_clear"],
            inspected_source_files=episode["inspected_source_files"],
            refused=episode["refused"],
        )

    record = {
        "alpha_id": alpha_id,
        "repo_full_name": row.get("repo_full_name", ""),
        "ecosystem": row.get("ecosystem", ""),
        "phase": phase,
        "ground_truth_files": ground_truth,
        **episode,
        **scores,
    }
    result_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    trace_path.write_text(json.dumps(trace, indent=2), encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--zips-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--compare-dir", type=Path, default=None)
    parser.add_argument("--api-base", type=str, default=os.environ.get("VLLM_SERVER_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--api-key", type=str, default=os.environ.get("VLLM_API_KEY"))
    parser.add_argument("--phases", type=str, default="ab", choices=("a", "b", "ab"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--frequency-penalty", type=float, default=0.3)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--max-terminal-calls", type=int, default=15)
    parser.add_argument("--max-chars", type=int, default=2000)
    parser.add_argument("--reasoning-effort", type=str, default=None)
    parser.add_argument("--carry-reasoning", action="store_true")
    parser.add_argument("--strict-commands", action="store_true")
    parser.add_argument("--max-wall-minutes", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--task-offset", type=int, default=0)
    parser.add_argument("--n-tasks", type=int, default=0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if args.task_offset > 0:
        rows = rows[args.task_offset :]
    if args.n_tasks > 0:
        rows = rows[: args.n_tasks]

    client = OpenAIVLLMClient(
        args.api_base,
        args.model,
        api_key=args.api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        frequency_penalty=args.frequency_penalty,
        reasoning_effort=args.reasoning_effort,
        seed=args.seed,
    )

    wall_start = time.perf_counter()
    deadline = (time.monotonic() + args.max_wall_minutes * 60.0) if args.max_wall_minutes > 0 else None
    stopped_early = False
    summary: dict[str, Any] = {
        "model": args.model,
        "seed": args.seed,
        "reasoning_effort": args.reasoning_effort or "default",
        "carry_reasoning": args.carry_reasoning,
        "permissive_bwrap": not args.strict_commands,
        "n_tasks": len(rows),
        "max_chars": args.max_chars,
        "probe_b_baseline_anchor": PROBE_B_BASELINE,
        "phases": {},
    }

    for phase in list(args.phases):
        phase_records: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(
                    _evaluate_one,
                    row,
                    phase,
                    args.zips_dir,
                    args.output_dir,
                    client,
                    max_turns=args.max_turns,
                    max_terminal_calls=args.max_terminal_calls,
                    max_chars=args.max_chars,
                    permissive=not args.strict_commands,
                    carry_reasoning=args.carry_reasoning,
                    resume=args.resume,
                    deadline=deadline,
                )
                for row in rows
            ]
            for fut in tqdm(as_completed(futures), total=len(futures), desc=f"VLoc Phase {phase.upper()}"):
                rec = fut.result()
                if rec is None:
                    stopped_early = True
                else:
                    phase_records.append(rec)

        graded = [r for r in phase_records if not r.get("api_error")]
        errors = len(phase_records) - len(graded)
        coverage = round(len(graded) / len(rows), 4) if rows else 0.0
        agg = aggregate_scores(graded, phase)
        solved = [
            r
            for r in graded
            if (r.get("file_f1", 0.0) >= 0.8 if phase == "a" else bool(r.get("verified_true_negative")))
        ]
        prompt_toks = [r["max_prompt_tokens"] for r in graded]
        comp_toks = [r["total_completion_tokens"] for r in graded]
        term_calls = [r["n_terminal_calls"] for r in graded]
        total_term = sum(term_calls)
        total_rej = sum(r["n_rejected_calls"] for r in graded)

        rej_rate = round(total_rej / total_term, 4) if total_term > 0 else 0.0
        p95_prompt = _quantile(prompt_toks, 0.95)
        phase_summary: dict[str, Any] = {
            **agg,
            "coverage": coverage,
            "api_errors": errors,
            "mean_terminal_calls": round(statistics.mean(term_calls), 2) if term_calls else 0.0,
            "mean_terminal_calls_solved": round(statistics.mean(r["n_terminal_calls"] for r in solved), 2)
            if solved
            else 0.0,
            "mean_completion_tokens": round(statistics.mean(comp_toks), 1) if comp_toks else 0.0,
            "mean_completion_tokens_solved": round(statistics.mean(r["total_completion_tokens"] for r in solved), 1)
            if solved
            else 0.0,
            "tool_rejection_rate": rej_rate,
            "rejected_call_rate": rej_rate,
            "prompt_tokens_p50": _quantile(prompt_toks, 0.50),
            "prompt_tokens_p95": p95_prompt,
            "p95_prompt_tokens": p95_prompt,
            "prompt_tokens_max": max(prompt_toks) if prompt_toks else 0,
            "completion_tokens_p50": _quantile(comp_toks, 0.50),
            "completion_tokens_p95": _quantile(comp_toks, 0.95),
            "exhaustion_rate": round(sum(1 for r in graded if not r["finished"]) / len(graded), 4) if graded else 0.0,
        }

        if args.compare_dir and args.compare_dir.is_dir():
            by_id = {r["alpha_id"]: r for r in graded}
            base_pass: list[bool] = []
            cand_pass: list[bool] = []
            for aid, rec in sorted(by_id.items()):
                ref_file = args.compare_dir / f"{aid}_phase_{phase}.json"
                if not ref_file.is_file():
                    continue
                ref = json.loads(ref_file.read_text(encoding="utf-8"))
                if ref.get("api_error"):
                    continue
                if phase == "a":
                    base_pass.append(float(ref.get("file_f1", 0.0)) >= 0.8)
                    cand_pass.append(float(rec.get("file_f1", 0.0)) >= 0.8)
                else:
                    base_pass.append(bool(ref.get("true_negative")))
                    cand_pass.append(bool(rec.get("true_negative")))
            if base_pass:
                phase_summary["paired_mcnemar"] = exact_paired_mcnemar(base_pass, cand_pass)

        summary["phases"][phase] = phase_summary

    total_elapsed = round(time.perf_counter() - wall_start, 2)
    completed_episodes = sum(p.get("n_entries", 0) + p.get("api_errors", 0) for p in summary["phases"].values())
    summary["wall_time_s"] = total_elapsed
    summary["stopped_early_wall_limit"] = stopped_early
    summary["episodes_per_min"] = round(completed_episodes / (total_elapsed / 60.0), 2) if total_elapsed > 0 else 0.0
    if "a" in summary["phases"] and "b" in summary["phases"]:
        f1 = float(summary["phases"]["a"].get("mean_file_f1", 0.0))
        tnr = float(summary["phases"]["b"].get("true_negative_rate", 0.0))
        vtnr = float(summary["phases"]["b"].get("verified_true_negative_rate", 0.0))
        hm = harmonic_mean(f1, tnr)
        summary["f1_tnr_harmonic_mean"] = hm
        summary["f1_verified_tnr_harmonic_mean"] = harmonic_mean(f1, vtnr)
        summary["lift_over_probe_b_hm"] = round(hm - PROBE_B_BASELINE["harmonic_mean"], 4)

    out_agg = args.output_dir / "aggregate.json"
    out_agg.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sys.stdout.write(str(json.dumps(summary, indent=2)) + "\n")


if __name__ == "__main__":
    main()
