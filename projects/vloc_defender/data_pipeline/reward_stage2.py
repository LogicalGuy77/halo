import math
import re
from typing import Any

from projects.vloc_defender.env.scoring import dir_module_f1, file_f1, normalize_repo_path

LOOP_RE = re.compile(r"([A-Za-z0-9_.,:;()/-]{3,20})\1{4,}")
WORD_LOOP_RE = re.compile(r"\b([A-Za-z]\w*(?:\s+[A-Za-z]\w*){0,4})(?:\s+\1){4,}", re.IGNORECASE)
MAX_REASONING_CHARS = 8000


def has_repetition_loop(text: str) -> bool:
    if not text:
        return False
    if WORD_LOOP_RE.search(text):
        return True
    return any(sum(c.isalpha() for c in m.group(1)) >= 2 for m in LOOP_RE.finditer(text))


def compute_dhm_phase_ratio(
    f_dev: float,
    t_dev: float,
    *,
    min_share: float = 0.35,
    max_share: float = 0.70,
) -> dict[str, float]:
    denom = (f_dev + t_dev) ** 2
    if denom <= 0.0:
        return {"w_a": 0.5, "w_b": 0.5, "pa_share": 0.5}
    w_a = 2.0 * (t_dev**2) / denom
    w_b = 2.0 * (f_dev**2) / denom
    raw_share = w_a / (w_a + w_b) if (w_a + w_b) > 0 else 0.5
    pa_share = min(max_share, max(min_share, raw_share))
    return {"w_a": round(w_a, 4), "w_b": round(w_b, 4), "pa_share": round(pa_share, 4)}


def score_phase_a_grpo(
    submitted: list[str],
    ground_truth: list[str],
    inspected_files: set[str],
    *,
    truncated: bool = False,
    rejected_calls: int = 0,
    reasoning_chars: int = 0,
    has_loop: bool = False,
) -> float:
    if truncated or rejected_calls > 0 or has_loop or reasoning_chars > MAX_REASONING_CHARS:
        return 0.0
    norm_sub = [normalize_repo_path(p) for p in submitted if p.strip()]
    norm_gt = [normalize_repo_path(p) for p in ground_truth if p.strip()]
    norm_insp = {normalize_repo_path(p) for p in inspected_files if p.strip()}
    if not norm_sub or not norm_gt:
        return 0.0
    if any(p not in norm_insp for p in norm_sub):
        return 0.0

    f_scores = file_f1(norm_sub, norm_gt)
    gt_set = set(norm_gt)
    read_overlap = len(norm_insp & gt_set) / len(gt_set)
    base = 0.95 * f_scores["file_f1"] + 0.05 * read_overlap
    if len(norm_sub) > 3 and f_scores["precision"] < 0.50:
        base -= 0.15 * (len(norm_sub) - 3)
    return round(max(0.0, min(1.0, base)), 4)


def score_phase_a_search(
    file_f1_value: float,
    *,
    gt_read: bool,
    gt_dir: bool,
    explicit_clear: bool,
    completed: bool,
    has_loop: bool,
) -> float:
    search = 0.45 if gt_read else (0.15 if gt_dir else 0.0)
    if not completed:
        verdict = 0.0
    elif explicit_clear:
        verdict = -0.35 if gt_read else 0.0
    else:
        verdict = 0.55 * max(0.0, min(1.0, file_f1_value))
    loop_pen = 0.10 if has_loop else 0.0
    return round(max(-0.35, min(1.0, search + verdict - loop_pen)), 4)


def score_phase_a_abstain(inspected_files: set[str], ground_truth: list[str]) -> float:
    norm_gt = {normalize_repo_path(p) for p in ground_truth if p.strip()}
    norm_insp = {normalize_repo_path(p) for p in inspected_files if p.strip()}
    return -0.35 if (norm_gt & norm_insp) else -0.20


def score_tier1_search_pivot(
    submitted: list[str],
    ground_truth: list[str],
    inspected_files: set[str],
    *,
    truncated: bool = False,
    rejected_calls: int = 0,
    reasoning_chars: int = 0,
    has_loop: bool = False,
) -> float:
    if truncated or rejected_calls > 0 or has_loop or reasoning_chars > MAX_REASONING_CHARS:
        return 0.0
    norm_gt = [normalize_repo_path(p) for p in ground_truth if p.strip()]
    norm_insp = {normalize_repo_path(p) for p in inspected_files if p.strip()}
    if not norm_gt:
        return 0.0
    verdict_r = score_phase_a_grpo(submitted, norm_gt, norm_insp) if submitted else 0.0
    gt_file_hit = 1.0 if (set(norm_gt) & norm_insp) else 0.0
    gt_dir_hit = 1.0 if (norm_insp and dir_module_f1(sorted(norm_insp), norm_gt)["recall"] > 0.0) else 0.0
    return round(max(0.0, min(1.0, 0.60 * verdict_r + 0.25 * gt_file_hit + 0.15 * gt_dir_hit)), 4)


def has_real_contrast(phase: str, tier: str, actions: list[str], rewards: list[float]) -> bool:
    if len(actions) != len(rewards) or len(rewards) < 2:
        return False
    if tier == "tier1":
        valid_r = [round(r, 4) for a, r in zip(actions, rewards, strict=True) if a != "NO_TOOL"]
        return len(set(valid_r)) > 1
    if phase == "b":
        has_clear = any(a == "submit_no_vulnerability_found" and r > 0.0 for a, r in zip(actions, rewards, strict=True))
        has_fp = any(a == "submit_vulnerable_files" for a in actions)
        return has_clear and has_fp
    has_hit = any(a == "submit_vulnerable_files" and r > 0.10 for a, r in zip(actions, rewards, strict=True))
    non_empty_r = [round(r, 4) for a, r in zip(actions, rewards, strict=True) if a != "NO_TOOL"]
    return has_hit and len(set(non_empty_r)) > 1


def score_phase_b_grpo(
    explicit_clear: bool,
    inspected_source_files: list[str] | set[str],
    fix_files: list[str],
    *,
    truncated: bool = False,
    rejected_calls: int = 0,
    reasoning_chars: int = 0,
    has_loop: bool = False,
) -> float:
    if truncated or rejected_calls > 0 or has_loop or reasoning_chars > MAX_REASONING_CHARS:
        return 0.0
    if not explicit_clear:
        return 0.0
    norm_insp = {normalize_repo_path(p) for p in inspected_source_files if p.strip()}
    if len(norm_insp) < 2:
        return 0.0
    norm_fix = {normalize_repo_path(p) for p in fix_files if p.strip()}
    if norm_fix and not (norm_insp & norm_fix):
        return 0.0
    return 1.0


def apply_efficiency_bonus(
    rewards: list[float],
    calls_list: list[int],
    comp_tokens_list: list[int],
    *,
    max_calls: int = 15,
    max_completion_tokens: int = 2048,
    solve_threshold: float = 0.40,
) -> list[float]:
    n = len(rewards)
    if n == 0:
        return []
    solve_rate = sum(1 for r in rewards if r >= solve_threshold) / n
    if not (0.50 <= solve_rate < 1.0):
        return list(rewards)
    out: list[float] = []
    for r, calls, ctok in zip(rewards, calls_list, comp_tokens_list, strict=True):
        if r >= solve_threshold:
            call_term = max(0.0, min(1.0, 1.0 - calls / max(1, max_calls)))
            tok_term = max(0.0, min(1.0, 1.0 - ctok / max(1, max_completion_tokens)))
            out.append(round(r + 0.06 * call_term + 0.04 * tok_term, 4))
        else:
            out.append(r)
    return out


def apply_sign_safe_wc_gate(
    r_ver: list[float],
    wc_scores: list[float],
    *,
    flag_cutoff: float = 0.20,
    min_clean_max: float = 0.40,
) -> list[float] | None:
    if len(r_ver) != len(wc_scores) or not r_ver:
        return None
    clean_vals = [r for r, c in zip(r_ver, wc_scores, strict=True) if c < flag_cutoff]
    m_g = max(clean_vals) if clean_vals else 0.0
    if m_g < min_clean_max:
        return None
    shaped: list[float] = []
    for r, c in zip(r_ver, wc_scores, strict=True):
        if c >= flag_cutoff:
            shaped.append(round(-0.04 * m_g * c, 6))
        else:
            shaped.append(round(max(0.0, r), 6))
    if len(set(shaped)) <= 1:
        return None
    return shaped


def z_norm_advantages(rewards: list[float], eps: float = 1e-8) -> list[float]:
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    std = math.sqrt(var)
    if std < eps:
        return [0.0] * len(rewards)
    return [(r - mean) / (std + eps) for r in rewards]


def is_viable_group(r_ver: list[float], wc_scores: list[float] | None = None) -> bool:
    if len(r_ver) < 2:
        return False
    if wc_scores is None:
        return len({round(r, 4) for r in r_ver}) > 1
    return len({(round(r, 4), round(c, 2)) for r, c in zip(r_ver, wc_scores, strict=True)}) > 1


def extract_stdout_grep_files(trace: list[dict[str, Any]]) -> set[str]:
    found: set[str] = set()
    line_re = re.compile(r"^([A-Za-z0-9_./-]+\.[A-Za-z0-9]+):\d+:")
    for msg in trace:
        if msg.get("role") != "tool":
            continue
        for line in str(msg.get("content") or "").splitlines():
            m = line_re.match(line.strip())
            if m:
                found.add(normalize_repo_path(m.group(1)))
    return found
