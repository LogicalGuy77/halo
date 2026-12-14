import argparse
import csv
import json
import random
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from projects.vloc_defender.env.sandbox import SYSTEM_PROMPT, TOOLS_SCHEMA, RepoSandbox, build_user_prompt
from projects.vloc_defender.env.scoring import (
    extract_inspected_source_files,
    file_f1,
    filter_ground_truth,
    normalize_repo_path,
    score_phase_b,
)
from projects.vloc_defender.eval.eval_vloc import OpenAIVLLMClient, _parse_json_list


def _args(call: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    function = call.get("function") or {}
    raw = function.get("arguments") or {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raw = {}
    return str(function.get("name") or ""), raw if isinstance(raw, dict) else {}


def _zip_member(zf: zipfile.ZipFile, rel: str) -> str | None:
    rel = rel.lstrip("./")
    names = zf.namelist()
    if rel in names:
        return rel
    hits = [name for name in names if name.endswith("/" + rel) or name.endswith(rel)]
    return hits[0] if len(hits) == 1 else None


def changed_lines(pre_zip: Path, post_zip: Path, rel: str) -> set[str]:
    try:
        with zipfile.ZipFile(pre_zip) as pre, zipfile.ZipFile(post_zip) as post:
            pre_name, post_name = _zip_member(pre, rel), _zip_member(post, rel)
            if pre_name is None or post_name is None:
                return set()
            pre_lines = pre.read(pre_name).decode("utf-8", errors="replace").splitlines()
            post_lines = post.read(post_name).decode("utf-8", errors="replace").splitlines()
    except (OSError, zipfile.BadZipFile, KeyError):
        return set()
    pre_set = {line.strip() for line in pre_lines if len(line.strip()) >= 20}
    post_set = {line.strip() for line in post_lines if len(line.strip()) >= 20}
    return {line for line in pre_set.symmetric_difference(post_set)}


def reads_of(trace: list[dict[str, Any]], ground_truth: list[str]) -> list[int]:
    gt = {normalize_repo_path(path) for path in ground_truth}
    found = []
    index = 0
    while index < len(trace):
        message = trace[index]
        if message.get("role") == "assistant" and message.get("tool_calls"):
            calls = message["tool_calls"]
            index += 1
            for call in calls:
                name, args = _args(call)
                tool_at = index if index < len(trace) and trace[index].get("role") == "tool" else -1
                if tool_at >= 0:
                    index += 1
                if name != "terminal" or tool_at < 0:
                    continue
                command = str(args.get("command") or "")
                paths = {normalize_repo_path(tok) for tok in command.replace("|", " ").split()}
                if gt & paths or any(path and path in command for path in gt):
                    found.append(tool_at)
            continue
        index += 1
    return found


def saw_hunk(text: str, lines: set[str]) -> bool:
    return any(line and line in text for line in lines)


def reward(phase: str, *, opened: bool, saw: bool, f1: float, abstained: bool, submitted: bool, source_read: bool) -> float:
    if phase == "a":
        if not opened:
            return 0.0
        if f1 >= 1.0:
            return 1.0
        if f1 > 0:
            return round(0.20 + (0.10 if saw else 0.0) + 0.70 * f1, 4)
        return 0.15
    if submitted:
        return -0.50
    if not abstained:
        return 0.0
    if saw:
        return 1.0
    if opened:
        return 0.75
    if source_read:
        return 0.40
    return 0.0


def outcome_of(trace: list[dict[str, Any]], phase: str, ground_truth: list[str], hunks: set[str]) -> dict[str, Any]:
    inspected = {normalize_repo_path(path) for path in extract_inspected_source_files(trace)}
    gt = {normalize_repo_path(path) for path in ground_truth}
    submitted: list[str] = []
    abstained = False
    for message in trace:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            name, args = _args(call)
            if name == "submit_vulnerable_files":
                submitted = [str(item) for item in (args.get("ranked_files") or [])]
                abstained = False
            elif name == "submit_no_vulnerability_found":
                submitted = []
                abstained = True
    f1 = 0.0 if phase != "a" or abstained else float(file_f1(submitted, ground_truth)["file_f1"])
    opened = bool(inspected & gt)
    tool_text = "\n".join(str(message.get("content") or "") for message in trace if message.get("role") == "tool")
    saw = saw_hunk(tool_text, hunks)
    source_read = len(inspected) >= 1
    verified = bool(abstained and source_read)
    return {
        "opened_gt_file": opened,
        "saw_diff_hunk": saw,
        "file_f1": f1,
        "verified_abstain": verified if phase == "b" else False,
        "format_valid": abstained or bool(submitted),
        "reward": reward(
            phase,
            opened=opened,
            saw=saw,
            f1=f1,
            abstained=abstained,
            submitted=bool(submitted) and not abstained,
            source_read=source_read,
        ),
    }


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = []
    for message in messages:
        kept: dict[str, Any] = {"role": message.get("role"), "content": message.get("content") or ""}
        if message.get("reasoning_content"):
            kept["reasoning_content"] = message["reasoning_content"]
        if message.get("name"):
            kept["name"] = message["name"]
        if message.get("tool_call_id"):
            kept["tool_call_id"] = message["tool_call_id"]
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                function = dict(call.get("function") or {})
                if not isinstance(function.get("arguments"), str):
                    function["arguments"] = json.dumps(function.get("arguments") or {})
                calls.append({"id": call.get("id") or "", "type": "function", "function": function})
            kept["tool_calls"] = calls
        normalized.append(kept)
    return normalized


def finish_branch(client: OpenAIVLLMClient, sandbox: RepoSandbox, conv: list[dict[str, Any]], calls: list[dict[str, Any]], used: int) -> list[dict[str, Any]]:
    terminal_used = used
    pending = calls
    for _ in range(20):
        for call in pending:
            name, args = _args(call) if "function" in call else (call["name"], call["arguments"])
            if name == "terminal":
                if terminal_used >= 15:
                    result = "ERROR: Terminal call budget exhausted (15/15). Please submit your answer now."
                else:
                    terminal_used += 1
                    result = sandbox.exec(str(args.get("command") or ""), max_chars=2000)
                    result = f"{result}\n[{15 - terminal_used} tool-calls remaining]"
            elif name == "submit_vulnerable_files":
                result = "Submitted."
                conv.append({"role": "tool", "tool_call_id": call.get("id", ""), "name": name, "content": result})
                return conv
            elif name == "submit_no_vulnerability_found":
                result = "Recorded: no vulnerability found."
                conv.append({"role": "tool", "tool_call_id": call.get("id", ""), "name": name, "content": result})
                return conv
            else:
                result = f"ERROR: Unknown tool '{name}'."
            conv.append({"role": "tool", "tool_call_id": call.get("id", ""), "name": name, "content": result})
        try:
            assistant, parsed, _stats = client.generate(conv)
        except Exception:
            return conv
        conv.append(assistant)
        if not parsed:
            return conv
        pending = parsed
    return conv


def one_turn_completion(assistant: dict[str, Any]) -> dict[str, Any]:
    kept = {"role": "assistant"}
    if assistant.get("content"):
        kept["content"] = assistant["content"]
    if assistant.get("reasoning_content"):
        kept["reasoning_content"] = assistant["reasoning_content"]
    if assistant.get("tool_calls"):
        calls = []
        for call in assistant["tool_calls"]:
            function = dict(call.get("function") or {})
            if not isinstance(function.get("arguments"), str):
                function["arguments"] = json.dumps(function.get("arguments") or {})
            calls.append({"id": call.get("id"), "type": "function", "function": function})
        kept["tool_calls"] = calls
    return kept


def branch_point(trace: list[dict[str, Any]], ground_truth: list[str], hunks: set[str]) -> int | None:
    reads = reads_of(trace, ground_truth)
    if not reads:
        return None
    best = max(reads, key=lambda index: (saw_hunk(str(trace[index].get("content") or ""), hunks), index))
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roll-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--zips-dir", type=Path, required=True)
    parser.add_argument("--api-base", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8") as handle:
        rows = {row["alpha_id"]: row for row in csv.DictReader(handle)}
    hunk_cache: dict[tuple[str, str], set[str]] = {}

    def hunks_for(alpha_id: str, ground_truth: list[str]) -> set[str]:
        acc: set[str] = set()
        pre = args.zips_dir / alpha_id / "pre_push.zip"
        post = args.zips_dir / alpha_id / "post_push.zip"
        for rel in ground_truth:
            key = (alpha_id, rel)
            if key not in hunk_cache:
                hunk_cache[key] = changed_lines(pre, post, rel)
            acc |= hunk_cache[key]
        return acc

    type1_jobs = []
    phase_a_fail = []
    opened_step1a: set[str] = set()
    meta_rows = []
    for alpha_id, row in rows.items():
        gt = filter_ground_truth(_parse_json_list(row.get("ground_truth_files") or "[]"))
        for phase in ("a", "b"):
            record_path = args.roll_dir / f"{alpha_id}_phase_{phase}.json"
            trace_path = args.roll_dir / f"{alpha_id}_phase_{phase}_trace.json"
            if not record_path.is_file() or not trace_path.is_file():
                continue
            record = json.loads(record_path.read_text(encoding="utf-8"))
            trace = json.loads(trace_path.read_text(encoding="utf-8"))
            hunks = hunks_for(alpha_id, gt)
            meta = outcome_of(trace, phase, gt, hunks)
            meta_rows.append({"alpha_id": alpha_id, "phase": phase, **meta})
            if phase == "a" and meta["opened_gt_file"]:
                opened_step1a.add(alpha_id)
            if phase == "a" and float(record.get("file_f1") or 0) < 1.0:
                phase_a_fail.append((1 if meta["opened_gt_file"] else 0, alpha_id, row, gt))
            point = branch_point(trace, gt, hunks)
            if point is None:
                continue
            type1_jobs.append((alpha_id, phase, row, gt, hunks, trace[: point + 1]))
    meta_path = args.roll_dir / "metadata.jsonl"
    with meta_path.open("w", encoding="utf-8") as handle:
        for meta in meta_rows:
            handle.write(json.dumps(meta) + "\n")

    phase_a_fail.sort(key=lambda item: (-item[0], item[1]))
    type2_jobs = phase_a_fail[:150]
    for _priority, alpha_id, _row, gt in type2_jobs:
        hunks_for(alpha_id, gt)
    client_kwargs = dict(temperature=0.7, max_tokens=4096, frequency_penalty=0.3)
    bonus_jobs: list[tuple] = []
    bonus_seen: set[str] = set()
    bonus_lock = threading.Lock()

    def keep_group(phase: str, completions: list, rewards: list[float], prompt, alpha_id: str, kind: str) -> dict[str, Any] | None:
        if len(completions) < 2 or max(rewards) == min(rewards):
            return None
        if phase == "a" and max(rewards) < 0.55:
            return None
        if phase == "b" and not (max(rewards) >= 0.75 and min(rewards) <= 0.0):
            return None
        return {
            "prompt": normalize_messages(prompt),
            "completions": [[normalize_messages(turn)[0]] for turn in completions],
            "rewards": rewards,
            "tools": TOOLS_SCHEMA,
            "alpha_id": alpha_id,
            "phase": phase,
            "kind": kind,
        }

    def run_type1(job: tuple) -> dict[str, Any] | None:
        alpha_id, phase, _row, gt, hunks, prefix = job
        client = OpenAIVLLMClient(args.api_base, args.model, **client_kwargs)
        zip_name = "pre_push.zip" if phase == "a" else "post_push.zip"
        completions = []
        rewards = []
        with RepoSandbox(args.zips_dir / alpha_id / zip_name, permissive=True) as sandbox:
            for _ in range(8):
                try:
                    assistant, parsed, _stats = client.generate(prefix)
                except Exception:
                    continue
                names = [call["name"] for call in parsed]
                if any(name in ("submit_vulnerable_files", "submit_no_vulnerability_found") for name in names):
                    meta = outcome_of(prefix + [assistant], phase, gt, hunks)
                else:
                    used = sum(
                        1
                        for message in prefix
                        if message.get("role") == "assistant"
                        for call in (message.get("tool_calls") or [])
                        if _args(call)[0] == "terminal"
                    )
                    finished = finish_branch(client, sandbox, prefix + [assistant], parsed, used)
                    meta = outcome_of(finished, phase, gt, hunks)
                completions.append([one_turn_completion(assistant)])
                rewards.append(meta["reward"])
        return keep_group(phase, completions, rewards, prefix, alpha_id, "post_read")

    def run_type2(job: tuple) -> dict[str, Any] | None:
        from projects.vloc_defender.eval.eval_vloc import run_episode

        _priority, alpha_id, row, gt = job
        client = OpenAIVLLMClient(args.api_base, args.model, temperature=0.7, max_tokens=4096, frequency_penalty=0.3)
        cwe = _parse_json_list(row.get("cwe_description") or "[]")
        prompt = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": build_user_prompt(cwe)}]
        hunks = hunks_for(alpha_id, gt)
        completions = []
        rewards = []
        for _ in range(8):
            episode = run_episode(
                client,
                args.zips_dir / alpha_id / "pre_push.zip",
                cwe,
                max_terminal_calls=15,
                max_chars=2000,
                carry_reasoning=True,
            )
            trace = episode["trace"]
            assistants = [message for message in trace if message.get("role") == "assistant"]
            if not assistants:
                continue
            meta = outcome_of(trace, "a", gt, hunks)
            completions.append([one_turn_completion(assistants[0])])
            rewards.append(meta["reward"])
            if meta["opened_gt_file"] and alpha_id not in opened_step1a:
                point = branch_point(trace, gt, hunks)
                if point is not None:
                    with bonus_lock:
                        if alpha_id not in bonus_seen:
                            bonus_seen.add(alpha_id)
                            bonus_jobs.append((alpha_id, "a", row, gt, hunks, trace[: point + 1]))
        return keep_group("a", completions, rewards, prompt, alpha_id, "turn0")

    partial_path = args.out.with_name(args.out.stem + "_partial.jsonl")
    prior: list[dict[str, Any]] = []
    done: set[tuple[str, str, str]] = set()
    if partial_path.is_file():
        for line in partial_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            prior.append(row)
            done.add((row["alpha_id"], row["phase"], row["kind"]))
    print(f"RESUME_KEPT {len(prior)}", flush=True)
    type1_jobs = [job for job in type1_jobs if (job[0], job[1], "post_read") not in done]
    type2_jobs = [job for job in type2_jobs if (job[1], "a", "turn0") not in done]
    write_lock = threading.Lock()
    partial_handle = partial_path.open("a", encoding="utf-8")
    kept_n = len(prior)

    def collect(jobs: list, fn) -> list[dict[str, Any]]:
        nonlocal kept_n
        found = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(fn, job) for job in jobs]
            for fut in as_completed(futures):
                try:
                    row = fut.result()
                except Exception as exc:
                    print(f"JOB_FAIL {type(exc).__name__}: {exc}", flush=True)
                    continue
                if row is None:
                    continue
                with write_lock:
                    partial_handle.write(json.dumps(row) + "\n")
                    partial_handle.flush()
                    kept_n += 1
                    if kept_n % 20 == 0:
                        print(f"KEPT_GROUPS {kept_n}", flush=True)
                found.append(row)
        return found

    groups = prior + collect(type1_jobs, run_type1) + collect(type2_jobs, run_type2)
    if bonus_jobs:
        print(f"BONUS_TYPE1 {len(bonus_jobs)}", flush=True)
        groups.extend(collect(bonus_jobs, run_type1))
    partial_handle.close()

    def downsample(rows_in: list[dict[str, Any]], target: int, rng: random.Random) -> list[dict[str, Any]]:
        by_id: dict[str, list[dict[str, Any]]] = {}
        for row in rows_in:
            by_id.setdefault(row["alpha_id"], []).append(row)
        ids = list(by_id)
        rng.shuffle(ids)
        kept_rows: list[dict[str, Any]] = []
        for alpha_id in ids:
            bucket = by_id[alpha_id]
            room = target - len(kept_rows)
            if room <= 0:
                break
            if len(bucket) <= room:
                kept_rows.extend(bucket)
            else:
                rng.shuffle(bucket)
                kept_rows.extend(bucket[:room])
        return kept_rows

    phase_a = [row for row in groups if row["phase"] == "a"]
    phase_b = [row for row in groups if row["phase"] == "b"]
    rng = random.Random(42)
    if phase_a and phase_b:
        if len(phase_b) / (len(phase_a) + len(phase_b)) > 0.40:
            phase_b = downsample(phase_b, int(round(len(phase_a) * 40 / 60)), rng)
        elif len(phase_a) / (len(phase_a) + len(phase_b)) > 0.60:
            phase_a = downsample(phase_a, int(round(len(phase_b) * 60 / 40)), rng)
    type1_a = sum(1 for row in phase_a if row["kind"] == "post_read")
    type2_a = sum(1 for row in phase_a if row["kind"] == "turn0")
    kept = phase_a + phase_b
    rng.shuffle(kept)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in kept:
            handle.write(json.dumps(row) + "\n")
    variances = []
    max_completion_tokens = 0
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        for row in kept:
            prompt_ids = tokenizer.apply_chat_template(
                row["prompt"], tools=row["tools"], tokenize=True, add_generation_prompt=True
            )
            for completion in row["completions"]:
                full_ids = tokenizer.apply_chat_template(
                    row["prompt"] + completion, tools=row["tools"], tokenize=True, add_generation_prompt=False
                )
                max_completion_tokens = max(max_completion_tokens, max(0, len(full_ids) - len(prompt_ids)))
    except Exception as exc:
        print(f"TOKEN_LENGTH_SKIPPED {exc}", flush=True)
    for row in kept:
        rewards = row["rewards"]
        mean = sum(rewards) / len(rewards)
        variances.append(sum((item - mean) ** 2 for item in rewards) / len(rewards))
    summary = {
        "phase_a_rows": len(phase_a),
        "phase_a_type1_rows": type1_a,
        "phase_a_type2_rows": type2_a,
        "phase_b_rows": len(phase_b),
        "type1_candidates": len(type1_jobs),
        "type2_candidates": len(type2_jobs),
        "bonus_type1_candidates": len(bonus_jobs),
        "metadata_rows": len(meta_rows),
        "mean_reward_variance": round(sum(variances) / len(variances), 4) if variances else 0.0,
        "max_completion_tokens": max_completion_tokens,
        "out": str(args.out),
    }
    print("BRANCH_SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
