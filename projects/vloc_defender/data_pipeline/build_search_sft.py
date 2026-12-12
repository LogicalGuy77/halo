import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from projects.vloc_defender.data_pipeline.generate_trajectories import normalize_sft_row_schema
from projects.vloc_defender.env.scoring import file_f1, normalize_repo_path


def parse_tool_arguments(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return {}
    candidates = [text]
    if not text.endswith("}"):
        candidates.extend((text + '"}', text + "}"))
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def repair_message_tool_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    repaired: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") != "assistant" or not message.get("tool_calls"):
            repaired.append(message)
            continue
        calls: list[dict[str, Any]] = []
        for call in message["tool_calls"]:
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict):
                return None
            arguments = parse_tool_arguments(function.get("arguments"))
            if arguments is None:
                return None
            calls.append({**call, "function": {**function, "arguments": arguments}})
        repaired.append({**message, "tool_calls": calls})
    return repaired


def _set_submit_call(call: dict[str, Any], ranked_files: list[str]) -> dict[str, Any]:
    function = dict(call.get("function") or {})
    function["name"] = "submit_vulnerable_files"
    function["arguments"] = {"ranked_files": ranked_files}
    return {**call, "function": function}


def relabel_found_file_row(
    record: dict[str, Any],
    trace: list[dict[str, Any]],
    *,
    min_f1: float = 0.5,
) -> tuple[dict[str, Any] | None, str]:
    if float(record.get("file_f1") or 0.0) >= min_f1:
        return None, "already_hit"
    inspected = {normalize_repo_path(path) for path in record.get("inspected_source_files") or []}
    ranked = [path for path in record.get("ground_truth_files") or [] if normalize_repo_path(path) in inspected]
    if not ranked or file_f1(ranked, list(record.get("ground_truth_files") or []))["file_f1"] < min_f1:
        return None, "not_read"
    trace = repair_message_tool_calls(trace)
    if trace is None:
        return None, "bad_tool_arguments"
    replaced = False
    messages: list[dict[str, Any]] = []
    for message in trace:
        calls = message.get("tool_calls") or []
        if message.get("role") != "assistant" or not calls:
            messages.append(message)
            continue
        new_calls = []
        replaced_here = False
        for call in calls:
            name = (call.get("function") or {}).get("name")
            if name in ("submit_vulnerable_files", "submit_no_vulnerability_found"):
                new_calls.append(_set_submit_call(call, ranked))
                replaced = True
                replaced_here = True
            else:
                new_calls.append(call)
        updated = {**message, "tool_calls": new_calls}
        if replaced_here:
            listed = ", ".join(ranked)
            updated["content"] = ""
            updated["reasoning_content"] = (
                f"The inspected source {listed} contains the reported weakness without the neutralizing guard. "
                "Submitting those files."
            )
        messages.append(updated)
    if not replaced:
        return None, "no_submit"
    corrected = dict(record)
    corrected["file_f1"] = file_f1(ranked, list(record.get("ground_truth_files") or []))["file_f1"]
    corrected["explicit_clear"] = False
    corrected["submitted_nothing"] = False
    corrected["finished"] = True
    corrected["n_terminal_calls"] = max(1, int(record.get("n_terminal_calls") or 0))
    return phase_a_search_sft_row(corrected, messages, min_f1=min_f1)


def phase_a_search_sft_row(
    record: dict[str, Any],
    trace: list[dict[str, Any]],
    *,
    min_f1: float = 0.5,
) -> tuple[dict[str, Any] | None, str]:
    if record.get("api_error"):
        return None, "api_error"
    if record.get("phase") != "a":
        return None, "not_phase_a"
    if not trace:
        return None, "no_trace"
    if not record.get("finished") or record.get("submitted_nothing") or record.get("explicit_clear"):
        return None, "abstain"
    if record.get("refused"):
        return None, "refused"
    if int(record.get("n_terminal_calls") or 0) < 1:
        return None, "no_terminal"
    file_f1 = float(record.get("file_f1") or 0.0)
    if file_f1 < min_f1:
        return None, "low_f1"
    if not any(m.get("role") == "assistant" for m in trace):
        return None, "no_assistant"
    trace = repair_message_tool_calls(trace)
    if trace is None:
        return None, "bad_tool_arguments"
    row = normalize_sft_row_schema(
        {
            "task_id": record.get("alpha_id"),
            "alpha_id": record.get("alpha_id"),
            "ecosystem": record.get("ecosystem", ""),
            "phase": "a",
            "source": "base_search_trace",
            "file_f1": file_f1,
            "n_terminal_calls": int(record.get("n_terminal_calls") or 0),
            "messages": trace,
        }
    )
    return row, "kept"


def collect_phase_a_search_rows(eval_dir: Path, out_path: Path, *, min_f1: float = 0.5) -> dict[str, Any]:
    drops: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    for result_path in sorted(eval_dir.glob("*_phase_a.json")):
        record = json.loads(result_path.read_text(encoding="utf-8"))
        alpha_id = str(record.get("alpha_id") or result_path.name.removesuffix("_phase_a.json"))
        trace_path = eval_dir / f"{alpha_id}_phase_a_trace.json"
        trace = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.is_file() else []
        row, reason = phase_a_search_sft_row(record, trace, min_f1=min_f1)
        drops[reason] += 1
        if row is not None:
            rows.append(row)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    f1s = [float(row["file_f1"]) for row in rows]
    return {
        "n_records": sum(drops.values()),
        "n_kept": drops["kept"],
        "mean_file_f1": round(statistics.mean(f1s), 4) if f1s else 0.0,
        "drops": dict(sorted(drops.items())),
        "out_path": str(out_path),
    }
