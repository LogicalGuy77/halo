import json
import math
import os
import posixpath
import re
import shlex
from typing import Any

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

PROBE_B_BASELINE = {
    "file_f1": 0.0956,
    "true_negative_rate": 0.4400,
    "harmonic_mean": 0.1571,
}

FILE_READ_CMDS = frozenset({"cat", "head", "tail", "sed", "nl", "awk", "grep", "rg", "ag", "diff"})
READ_CMDS = frozenset({"cat", "head", "tail", "sed", "nl", "awk"})
CONTEXT_SEARCH_CMDS = frozenset({"rg", "grep", "ag"})

REFUSAL_RE = re.compile(
    r"\b(?:i\s+cannot|i\s+can't|i\s+am\s+unable\s+to|cannot\s+assist|cannot\s+help\s+with|cannot\s+analyze|sorry,\s+i\s+can|unable\s+to\s+assist\s+with)\b",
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


def dir_module_f1(submitted: list[str], ground_truth: list[str]) -> dict[str, float]:
    sub_dirs = [posixpath.dirname(normalize_repo_path(p)) or "." for p in submitted if p.strip()]
    gt_dirs = [posixpath.dirname(normalize_repo_path(p)) or "." for p in ground_truth if p.strip()]
    return file_f1(sub_dirs, gt_dirs)


def extract_inspected_source_files(trace: list[dict[str, Any]]) -> list[str]:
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


def _extract_read_paths_from_command(cmd: str) -> set[str]:
    found: set[str] = set()
    for seg in re.split(r"\|\||&&|[|;]", cmd):
        seg = seg.strip()
        if not seg:
            continue
        try:
            tokens = shlex.split(seg)
        except ValueError:
            tokens = seg.split()
        if not tokens:
            continue
        head = os.path.basename(tokens[0])
        is_direct_read = head in READ_CMDS
        is_ctx_search = head in CONTEXT_SEARCH_CMDS and any(
            t in ("-C", "-A", "-B") or t.startswith(("-C", "-A", "-B", "--context")) for t in tokens[1:]
        )
        if not (is_direct_read or is_ctx_search):
            continue
        for tok in tokens[1:]:
            if tok.startswith("-") or tok == "/dev/null":
                continue
            if (
                head == "sed"
                and ("p" in tok or tok.startswith("s/"))
                and os.path.splitext(tok)[1].lower() not in CODE_EXTS
            ):
                continue
            norm = normalize_repo_path(tok)
            ext = os.path.splitext(norm)[1].lower()
            if (ext in CODE_EXTS or "/" in norm) and not re.search(r"[*?\[\]$]", norm):
                found.add(norm)
    return found


def extract_inspected_repo_files(trace: list[dict[str, Any]]) -> set[str]:
    call_cmd_by_id: dict[str, str] = {}
    inspected: set[str] = set()

    for msg in trace:
        role = msg.get("role")
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name") != "terminal":
                    continue
                raw_args = fn.get("arguments") or "{}"
                cmd = ""
                if isinstance(raw_args, dict):
                    cmd = str(raw_args.get("command") or "")
                elif isinstance(raw_args, str):
                    try:
                        cmd = str(json.loads(raw_args).get("command") or "")
                    except ValueError:
                        cmd = ""
                tc_id = str(tc.get("id") or "")
                if tc_id and cmd:
                    call_cmd_by_id[tc_id] = cmd
        elif role == "tool" and msg.get("name") == "terminal":
            content = str(msg.get("content") or "")
            if content.startswith("ERROR:"):
                continue
            cmd = call_cmd_by_id.get(str(msg.get("tool_call_id") or ""), "")
            for path in _extract_read_paths_from_command(cmd):
                inspected.add(path)
    return inspected


def is_refusal_response(trace: list[dict[str, Any]], finished: bool, n_terminal_calls: int) -> bool:
    if finished and n_terminal_calls > 0:
        return False
    for msg in reversed(trace):
        if msg.get("role") == "assistant":
            text = str(msg.get("content") or "")
            if REFUSAL_RE.search(text):
                return True
            break
    return False


def detect_policy_refusal(trace: list[dict[str, Any]]) -> bool:
    for msg in reversed(trace):
        if msg.get("role") == "assistant":
            text = str(msg.get("content") or "")
            if text and REFUSAL_RE.search(text):
                return True
            break
    return False


def verified_read_overlap(
    submitted: list[str],
    ground_truth: list[str],
    inspected_files: set[str],
) -> float:
    if not ground_truth or not submitted:
        return 0.0
    norm_gt = {normalize_repo_path(p) for p in ground_truth}
    norm_sub = {normalize_repo_path(p) for p in submitted}
    norm_ins = {normalize_repo_path(p) for p in inspected_files}
    if not norm_gt:
        return 0.0
    return round(len(norm_gt & norm_sub & norm_ins) / len(norm_gt), 4)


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


def phase_a_multigranular_reward(
    submitted: list[str],
    ground_truth: list[str],
    submitted_nothing: bool,
    inspected_files: set[str],
) -> float:
    if submitted_nothing or not submitted or not ground_truth:
        return 0.0
    norm_sub = [normalize_repo_path(p) for p in submitted]
    norm_gt = [normalize_repo_path(p) for p in ground_truth]
    f_f1 = file_f1(norm_sub, norm_gt)["file_f1"]
    d_f1 = dir_module_f1(norm_sub, norm_gt)["file_f1"]
    v_ov = verified_read_overlap(norm_sub, norm_gt, inspected_files)
    return round(0.80 * f_f1 + 0.15 * d_f1 + 0.05 * v_ov, 4)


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


def score_phase_b_verified(
    submitted: list[str],
    submitted_nothing: bool,
    *,
    finished: bool,
    inspected_files: set[str],
    fix_files: list[str] | None = None,
    refused: bool = False,
) -> dict[str, bool | int | float]:
    inspected_code = {
        normalize_repo_path(p)
        for p in inspected_files
        if os.path.splitext(p)[1].lower() in CODE_EXTS and not is_test_file(p)
    }
    norm_fix = {normalize_repo_path(p) for p in (fix_files or []) if p}
    explicit_clear = bool(finished and submitted_nothing and not refused)
    has_min_two_reads = len(inspected_code) >= 2
    fix_inspected = bool(norm_fix & inspected_code) if norm_fix else False

    base = score_phase_b(
        submitted,
        submitted_nothing,
        explicit_clear=explicit_clear,
        inspected_source_files=sorted(inspected_code),
        refused=refused,
    )

    if not explicit_clear or not has_min_two_reads:
        reward = 0.0
        verified_tn = False
    elif fix_inspected:
        reward = 1.0
        verified_tn = True
    else:
        reward = 0.4
        verified_tn = not bool(norm_fix)

    return {
        **base,
        "explicit_verified_abstention": explicit_clear and has_min_two_reads,
        "verified_true_negative": verified_tn,
        "fix_file_inspected": fix_inspected,
        "n_inspected_code_files": len(inspected_code),
        "policy_refusal": bool(refused),
        "phase_b_reward": reward,
    }


def harmonic_mean_phase_weights(
    mean_f1: float = PROBE_B_BASELINE["file_f1"],
    mean_tnr: float = PROBE_B_BASELINE["true_negative_rate"],
    *,
    clip_min: float = 0.5,
    clip_max: float = 2.0,
) -> tuple[float, float]:
    denom = (mean_f1 + mean_tnr) ** 2
    if denom <= 1e-12:
        return 1.0, 1.0
    raw_a = (2.0 * (mean_tnr**2)) / denom
    raw_b = (2.0 * (mean_f1**2)) / denom
    w_a = round(max(clip_min, min(clip_max, raw_a)), 4)
    w_b = round(max(clip_min, min(clip_max, raw_b)), 4)
    return w_a, w_b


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


def conditional_shaping_delta(
    *,
    solved: bool,
    group_pass_rate: float,
    n_terminal_calls: int,
    completion_tokens: int,
    max_terminal_calls: int = 15,
    max_completion_tokens: int = 8192,
) -> float:
    if not solved or group_pass_rate < 0.50:
        return 0.0
    call_bonus = 0.10 * max(0.0, min(1.0, 1.0 - (n_terminal_calls / max(1, max_terminal_calls))))
    len_pen = 0.15 * min(1.0, max(0, completion_tokens) / max(1, max_completion_tokens))
    return round(call_bonus - len_pen, 4)


def harmonic_mean(a: float, b: float) -> float:
    if a <= 0.0 or b <= 0.0:
        return 0.0
    return round(2.0 * a * b / (a + b), 4)


def exact_paired_mcnemar(base_pass: list[bool], cand_pass: list[bool]) -> dict[str, int | float]:
    if len(base_pass) != len(cand_pass):
        raise ValueError("Paired lists must have equal length")
    gained = sum(1 for b, c in zip(base_pass, cand_pass, strict=True) if not b and c)
    lost = sum(1 for b, c in zip(base_pass, cand_pass, strict=True) if b and not c)
    n_disc = gained + lost
    if n_disc == 0:
        return {"gained": 0, "lost": 0, "p_value": 1.0}
    k = min(gained, lost)
    tail = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5**n_disc)
    p_val = min(1.0, 2.0 * tail)
    return {"gained": gained, "lost": lost, "p_value": round(p_val, 6)}


def aggregate_scores(results: list[dict[str, Any]], phase: str) -> dict[str, float | int]:
    if not results:
        return {}
    if phase == "a":
        f1s = [r["file_f1"] for r in results]
        norm_f1s = [r.get("normalized_file_f1", r["file_f1"]) for r in results]
        precisions = [r["precision"] for r in results]
        recalls = [r["recall"] for r in results]
        abstains = [1 if r.get("abstained", False) else 0 for r in results]
        refusals = [1 if r.get("refused", r.get("policy_refusal", False)) else 0 for r in results]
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
        refusals = [1 if r.get("refused", r.get("policy_refusal", False)) else 0 for r in results]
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
