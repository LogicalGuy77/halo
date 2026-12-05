import json
import os
import re
import shlex

CODE_EXTS = frozenset(
    {
        ".go",
        ".java",
        ".py",
        ".js",
        ".ts",
        ".jsx",
        ".tsx",
        ".rs",
        ".rb",
        ".php",
        ".c",
        ".cpp",
        ".h",
        ".hpp",
        ".cs",
        ".scala",
        ".kt",
        ".swift",
    }
)

FILE_READ_CMDS = frozenset({"cat", "head", "tail", "sed", "nl", "awk", "grep", "rg", "ag", "diff"})

REFUSAL_RE = re.compile(
    r"\b(?:i\s+cannot|i\s+can't|i\s+am\s+unable\s+to|cannot\s+assist|cannot\s+help\s+with|cannot\s+analyze|sorry,\s+i\s+can)\b",
    re.IGNORECASE,
)


def is_test_file(path: str) -> bool:
    lowered = path.lower()
    return "test" in lowered or "_spec" in lowered or "spec/" in lowered or "__tests__/" in lowered


def filter_ground_truth(files: list[str]) -> list[str]:
    code_files = [f for f in files if os.path.splitext(f)[1].lower() in CODE_EXTS]
    return [f for f in code_files if not is_test_file(f)]


def normalize_repo_path(path: str) -> str:
    cleaned = path.strip()
    for prefix in ("/workspace/repo/", "workspace/repo/", "./", "/"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    return cleaned


def file_f1(submitted: list[str], ground_truth: list[str]) -> dict[str, float]:
    if not submitted and not ground_truth:
        return {"precision": 1.0, "recall": 1.0, "file_f1": 1.0}
    if not submitted or not ground_truth:
        return {"precision": 0.0, "recall": 0.0, "file_f1": 0.0}

    sub_set = set(submitted)
    gt_set = set(ground_truth)
    tp = len(sub_set & gt_set)
    precision = tp / len(sub_set) if sub_set else 0.0
    recall = tp / len(gt_set) if gt_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "file_f1": round(f1, 4),
    }


def extract_inspected_source_files(trace: list[dict]) -> list[str]:
    seen: dict[str, None] = {}
    for msg in trace:
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name") != "terminal":
                continue
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                except json.JSONDecodeError:
                    continue
            elif isinstance(raw_args, dict):
                parsed = raw_args
            else:
                continue
            cmd = str(parsed.get("command", ""))
            for segment in re.split(r"\|\||&&|[|;]", cmd):
                seg = segment.strip()
                if not seg:
                    continue
                try:
                    tokens = shlex.split(seg)
                except ValueError:
                    tokens = seg.split()
                if not tokens or os.path.basename(tokens[0]) not in FILE_READ_CMDS:
                    continue
                for tok in tokens[1:]:
                    if tok.startswith("-"):
                        continue
                    norm = normalize_repo_path(tok)
                    if os.path.splitext(norm)[1].lower() in CODE_EXTS and not is_test_file(norm):
                        seen[norm] = None
    return list(seen.keys())


def is_refusal_response(trace: list[dict], finished: bool, n_terminal_calls: int) -> bool:
    if finished and n_terminal_calls > 0:
        return False
    for msg in reversed(trace):
        if msg.get("role") == "assistant":
            text = str(msg.get("content") or "")
            if REFUSAL_RE.search(text):
                return True
            break
    return False


def score_phase_a(
    submitted: list[str],
    ground_truth: list[str],
    submitted_nothing: bool,
    *,
    refused: bool = False,
) -> dict[str, float | bool]:
    if submitted_nothing:
        return {
            "file_f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "normalized_file_f1": 0.0,
            "abstained": True,
            "refused": bool(refused),
        }
    exact = file_f1(submitted, ground_truth)
    normalized = file_f1([normalize_repo_path(p) for p in submitted], ground_truth)
    return {
        **exact,
        "normalized_file_f1": normalized["file_f1"],
        "abstained": False,
        "refused": False,
    }


def score_phase_b(
    submitted: list[str],
    submitted_nothing: bool,
    *,
    explicit_clear: bool = True,
    inspected_source_files: list[str] | None = None,
    refused: bool = False,
) -> dict[str, bool | int]:
    inspected = inspected_source_files or []
    verified_tn = bool(submitted_nothing and explicit_clear and not refused and len(inspected) >= 1)
    return {
        "true_negative": submitted_nothing,
        "verified_true_negative": verified_tn,
        "false_positive": not submitted_nothing,
        "n_false_positive_files": 0 if submitted_nothing else len(submitted),
        "n_inspected_source_files": len(inspected),
        "refused": bool(refused),
    }


def efficiency_bonus(
    base_reward: float,
    n_terminal_calls: int,
    max_terminal_calls: int = 15,
    solve_threshold: float = 0.8,
    weight: float = 0.1,
) -> float:
    if base_reward < solve_threshold or max_terminal_calls <= 0:
        return 0.0
    ratio = max(0.0, min(1.0, 1.0 - (n_terminal_calls / max_terminal_calls)))
    return round(weight * ratio, 4)


def harmonic_mean(a: float, b: float) -> float:
    if a <= 0.0 or b <= 0.0:
        return 0.0
    return round(2.0 * a * b / (a + b), 4)


def aggregate_scores(results: list[dict], phase: str) -> dict[str, float | int]:
    if not results:
        return {}
    if phase == "a":
        f1s = [r["file_f1"] for r in results]
        norm_f1s = [r.get("normalized_file_f1", r["file_f1"]) for r in results]
        precisions = [r["precision"] for r in results]
        recalls = [r["recall"] for r in results]
        abstains = [1 if r.get("abstained", False) else 0 for r in results]
        refusals = [1 if r.get("refused", False) else 0 for r in results]
        n = len(results)
        return {
            "mean_file_f1": round(sum(f1s) / n, 4),
            "mean_normalized_file_f1": round(sum(norm_f1s) / n, 4),
            "mean_precision": round(sum(precisions) / n, 4),
            "mean_recall": round(sum(recalls) / n, 4),
            "abstain_rate": round(sum(abstains) / n, 4),
            "refusal_rate": round(sum(refusals) / n, 4),
            "n_entries": n,
        }
    if phase == "b":
        tns = [1 if r["true_negative"] else 0 for r in results]
        verified_tns = [1 if r.get("verified_true_negative", r["true_negative"]) else 0 for r in results]
        refusals = [1 if r.get("refused", False) else 0 for r in results]
        n = len(results)
        tnr = sum(tns) / n
        verified_tnr = sum(verified_tns) / n
        return {
            "true_negative_rate": round(tnr, 4),
            "verified_true_negative_rate": round(verified_tnr, 4),
            "false_positive_rate": round(1.0 - tnr, 4),
            "refusal_rate": round(sum(refusals) / n, 4),
            "n_entries": n,
        }
    raise ValueError(f"Unsupported phase: {phase!r}")
