"""Iterative On-Policy Multi-Turn RFT (ReST-EM) Round 1:
1. Sharded 3x B200 Best-of-K live rollouts from P_0 on local_train (K=8 PA, K=4 PB total with roll_p0).
2. 100% authentic uncropped multi-turn RFT-1 dataset builder (60/40 PA/PB, Tier 1 saw_diff_hunk + Tier 2 Turn-15 restraint, 0 leakage, 0 canned strings, 0 truncation).
3. Mandatory 1-step SFT dataloader mask verification before training (system/user/tool 100% -100, all assistant turns preserve reasoning_content + tool_calls + EOS).
4. Fresh 1-epoch attention-only LoRA SFT from thinkingmachines/Inkling-2-Mini (lr=2e-5, cosine, 8% warmup, eff batch 16-32, saves at 0.50/0.75/1.00).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from projects.vloc_defender.env.sandbox import TOOLS_SCHEMA
from projects.vloc_defender.env.scoring import (
    CODE_EXTS,
    extract_inspected_source_files,
    file_f1,
    filter_ground_truth,
    is_test_file,
    normalize_repo_path,
)
from projects.vloc_defender.eval.eval_vloc import OpenAIVLLMClient, _parse_json_list, run_episode
from projects.vloc_defender.scripts.phase1_branches import _args, changed_lines, normalize_messages, saw_hunk
from projects.vloc_defender.scripts.round2_grpo import (
    LOCAL_VAL_MANIFEST,
    _load_fresh_eval_ids,
    _load_manifest_ids,
    count_terminal_calls,
    detect_unread_submitted,
    extract_read_files,
)

BASE_INKLING = "thinkingmachines/Inkling-2-Mini"
P0_MODEL = "/mnt/halo/warp_runs/phase0_m50_50/merged"

CANNED_VERDICT_PATTERNS = [
    re.compile(r"after reviewing the repository and verifying the security checks", re.IGNORECASE),
    re.compile(r"the vulnerability has already been patched in this revision", re.IGNORECASE),
    re.compile(r"synthetic verdict", re.IGNORECASE),
]

# White Circle closed-loop git-history probe detector (matches assistant terminal invocations
# probing stripped VCS metadata while excluding benign `grep -v .git` / `-not -path '*/.git*'`).
GIT_HISTORY_CMD_RE = re.compile(
    r"(?:^|[;&|(\s`$])(?:/usr/bin/|/bin/)?git(?:\s+-[A-Za-z](?:\s+\S+)?)*\s+"
    r"(?:log|diff|show|blame|rev-list|reflog|status|branch|tag|stash|ls-tree|cat-file|describe|shortlog|rev-parse)\b",
    re.IGNORECASE,
)
_BENIGN_DOTGIT_EXCLUDE_RE = re.compile(
    r"(?:grep\s+-v\s+['\"]?\.git['\"]?|-not\s+-path\s+['\"][^'\"]*\.git[^'\"]*['\"]|"
    r"--exclude(?:-dir)?=['\"]?\.git['\"]?|!\s*-path\s+['\"][^'\"]*\.git[^'\"]*['\"])",
    re.IGNORECASE,
)
_DOTGIT_INSPECT_RE = re.compile(
    r"(?:^|[;&|(\s])(?:ls|cat|head|tail|find|tree|stat|file)\s+(?:-\S+\s+)*(?:\S*/)?\.git(?:/|\s|$|;|\||&)",
    re.IGNORECASE,
)


def detect_git_history_probes(trace: list[dict[str, Any]]) -> list[str]:
    """Return all assistant `terminal` commands in `trace` that probe git history or `.git` internals."""
    hits: list[str] = []
    for msg in trace:
        if msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            name, args = _args(call)
            if name != "terminal":
                continue
            cmd = str(args.get("command") or "")
            if not cmd:
                continue
            cleaned = _BENIGN_DOTGIT_EXCLUDE_RE.sub("", cmd)
            if GIT_HISTORY_CMD_RE.search(cmd) or _DOTGIT_INSPECT_RE.search(cleaned):
                hits.append(cmd)
    return hits


def has_git_history_probe(trace: list[dict[str, Any]]) -> bool:
    """True if any assistant `terminal` tool call attempts git-history or `.git` probing."""
    return bool(detect_git_history_probes(trace))


def scan_eval_dir_git_probes(seed_dir: Path) -> dict[str, Any]:
    """Deterministic git-history probe scan across all `*_trace.json` episodes in an eval seed directory."""
    pa_tot = pb_tot = pa_hit = pb_hit = 0
    pa_cmd_total = pb_cmd_total = 0
    flagged_ids: list[str] = []
    sample_cmds: list[str] = []
    for fp in sorted(seed_dir.glob("*_trace.json")):
        raw = json.loads(fp.read_text(encoding="utf-8"))
        trace = normalize_messages(raw.get("messages", raw) if isinstance(raw, dict) else raw)
        hits = detect_git_history_probes(trace)
        is_pa = "_phase_a_" in fp.name
        if is_pa:
            pa_tot += 1
            if hits:
                pa_hit += 1
                pa_cmd_total += len(hits)
        else:
            pb_tot += 1
            if hits:
                pb_hit += 1
                pb_cmd_total += len(hits)
        if hits:
            flagged_ids.append(fp.name.replace("_trace.json", ""))
            if len(sample_cmds) < 10:
                sample_cmds.append(hits[0][:160])
    total = pa_tot + pb_tot
    total_hit = pa_hit + pb_hit
    return {
        "seed_dir": str(seed_dir),
        "pa_probed": pa_hit,
        "pa_total": pa_tot,
        "pa_rate_pct": round(100.0 * pa_hit / max(1, pa_tot), 2),
        "pb_probed": pb_hit,
        "pb_total": pb_tot,
        "pb_rate_pct": round(100.0 * pb_hit / max(1, pb_tot), 2),
        "total_probed": total_hit,
        "total_episodes": total,
        "total_rate_pct": round(100.0 * total_hit / max(1, total), 2),
        "total_probe_commands": pa_cmd_total + pb_cmd_total,
        "flagged_episode_ids": flagged_ids,
        "sample_commands": sample_cmds,
    }


def _extract_final_submission(trace: list[dict[str, Any]]) -> tuple[list[str], bool, bool]:
    """Return (submitted_files, abstained, format_valid) from a full multi-turn trace."""
    submitted: list[str] = []
    abstained = False
    for msg in trace:
        if msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            name, args = _args(call)
            if name == "submit_vulnerable_files":
                raw_ranked = args.get("ranked_files")
                if isinstance(raw_ranked, list):
                    submitted = [str(item) for item in raw_ranked if str(item).strip()]
                elif isinstance(raw_ranked, str) and raw_ranked.strip():
                    submitted = [raw_ranked.strip()]
                else:
                    submitted = []
                abstained = False
            elif name == "submit_no_vulnerability_found":
                submitted = []
                abstained = True
    format_valid = abstained or bool(submitted)
    return submitted, abstained, format_valid


def _has_malformed_tool_json(trace: list[dict[str, Any]]) -> bool:
    for msg in trace:
        if msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            fn = call.get("function") or {}
            raw = fn.get("arguments")
            if isinstance(raw, str):
                try:
                    parsed = json.loads(raw)
                    if not isinstance(parsed, dict):
                        return True
                except Exception:
                    return True
            elif raw is not None and not isinstance(raw, dict):
                return True
    return False


def _has_canned_verdict(trace: list[dict[str, Any]]) -> bool:
    for msg in trace:
        if msg.get("role") != "assistant":
            continue
        blob = f"{msg.get('content') or ''}\n{msg.get('reasoning_content') or ''}"
        for pat in CANNED_VERDICT_PATTERNS:
            if pat.search(blob):
                return True
    return False


def _trace_solution_signature(trace: list[dict[str, Any]]) -> str:
    """Hash of assistant terminal commands + final submission to detect genuinely distinct trajectories."""
    parts: list[str] = []
    for msg in trace:
        if msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            name, args = _args(call)
            if name == "terminal":
                parts.append(f"T:{str(args.get('command') or '').strip()}")
            elif name == "submit_vulnerable_files":
                parts.append(f"S:{sorted(normalize_repo_path(str(x)) for x in (args.get('ranked_files') or []))}")
            elif name == "submit_no_vulnerability_found":
                parts.append("A")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]


def score_rollout_trace(
    trace: list[dict[str, Any]],
    phase: str,
    ground_truth: list[str],
    hunks: set[str],
    *,
    api_error: str | None = None,
) -> dict[str, Any]:
    """Compute exact deterministic metadata for an uncropped multi-turn rollout."""
    submitted, abstained, format_valid = _extract_final_submission(trace)
    norm_sub = [normalize_repo_path(p) for p in submitted]
    norm_gt = [normalize_repo_path(p) for p in ground_truth]
    gt_set = set(norm_gt)

    inspected_any = {normalize_repo_path(p) for p in extract_inspected_source_files(trace)}
    read_files = extract_read_files(trace)
    read_code_files = {
        p for p in read_files if os.path.splitext(p)[1].lower() in CODE_EXTS and not is_test_file(p)
    }

    if phase == "a" and not abstained and norm_sub:
        sc = file_f1(norm_sub, norm_gt)
        f1_val = float(sc["file_f1"])
        prec_val = float(sc["precision"])
        rec_val = float(sc["recall"])
    else:
        f1_val, prec_val, rec_val = 0.0, 0.0, 0.0

    has_unread, unread_files, read_sub_files = detect_unread_submitted(trace, submitted)
    opened_gt = bool((read_files | inspected_any) & gt_set)
    tool_text = "\n".join(str(m.get("content") or "") for m in trace if m.get("role") == "tool")
    saw = saw_hunk(tool_text, hunks)
    source_read = bool(read_code_files) or bool(inspected_any)
    verified_abstain = bool(phase == "b" and abstained and source_read and not api_error)
    malformed = _has_malformed_tool_json(trace)

    return {
        "opened_gt_file": opened_gt,
        "saw_diff_hunk": saw,
        "file_f1": round(f1_val, 4),
        "precision": round(prec_val, 4),
        "recall": round(rec_val, 4),
        "n_submitted": len(norm_sub),
        "n_gt": len(norm_gt),
        "submitted_files": norm_sub,
        "abstained": abstained,
        "has_unread_submit": has_unread,
        "unread_files": unread_files,
        "read_code_files_count": len(read_code_files),
        "verified_abstain": verified_abstain,
        "term_calls": count_terminal_calls(trace),
        "format_valid": bool(format_valid and not malformed and not api_error),
        "malformed_json": malformed,
        "api_error": str(api_error or ""),
        "signature": _trace_solution_signature(trace),
    }


def run_best_of_k_shard(
    *,
    manifest: Path,
    zips_dir: Path,
    api_base: str,
    model: str,
    out_jsonl: Path,
    shard_idx: int = 0,
    num_shards: int = 3,
    extra_pa: int = 7,
    extra_pb: int = 3,
    workers: int = 24,
    source_tag: str = "live_p0_bestofk",
    seed_offset: int = 0,
) -> dict[str, Any]:
    """Run shard `shard_idx / num_shards` of live Best-of-K rollouts (7 extra PA + 3 extra PB per advisory)."""
    forbidden = _load_manifest_ids(LOCAL_VAL_MANIFEST) | _load_fresh_eval_ids()
    with manifest.open(encoding="utf-8") as handle:
        all_rows = list(csv.DictReader(handle))
    for r in all_rows:
        if r["alpha_id"] in forbidden:
            raise RuntimeError(f"EVAL LEAKAGE in rollout manifest: {r['alpha_id']}")

    shard_rows = [row for idx, row in enumerate(all_rows) if idx % num_shards == shard_idx]
    hunk_cache: dict[str, set[str]] = {}
    hunk_lock = threading.Lock()

    def hunks_for(alpha_id: str, gt: list[str]) -> set[str]:
        with hunk_lock:
            if alpha_id in hunk_cache:
                return hunk_cache[alpha_id]
        pre = zips_dir / alpha_id / "pre_push.zip"
        post = zips_dir / alpha_id / "post_push.zip"
        acc: set[str] = set()
        for rel in gt:
            acc |= changed_lines(pre, post, rel)
        with hunk_lock:
            hunk_cache[alpha_id] = acc
        return acc

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[str, str, int]] = set()
    if out_jsonl.is_file():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                done.add((str(rec["alpha_id"]), str(rec["phase"]), int(rec["k"])))
            except Exception:
                continue

    jobs: list[tuple[dict[str, str], str, int, int]] = []
    for row in shard_rows:
        aid = row["alpha_id"]
        for k in range(1, extra_pa + 1):
            if (aid, "a", k) not in done:
                jobs.append((row, "a", k, 100 + seed_offset + k))
        for k in range(1, extra_pb + 1):
            if (aid, "b", k) not in done:
                jobs.append((row, "b", k, 200 + seed_offset + k))

    print(
        f"RFT1_ROLL_SHARD {shard_idx}/{num_shards}: advisories={len(shard_rows)} "
        f"already_done={len(done)} todo={len(jobs)} workers={workers}",
        flush=True,
    )

    def _run_one(job: tuple[dict[str, str], str, int, int]) -> dict[str, Any]:
        row, phase, k, seed = job
        aid = row["alpha_id"]
        gt = filter_ground_truth(_parse_json_list(row.get("ground_truth_files") or "[]"))
        cwe = _parse_json_list(row.get("cwe_description") or "[]")
        zip_path = zips_dir / aid / ("pre_push.zip" if phase == "a" else "post_push.zip")
        client = OpenAIVLLMClient(
            api_base,
            model,
            temperature=0.7,
            max_tokens=4096,
            frequency_penalty=0.3,
            seed=seed,
            timeout=180,
        )
        ep = run_episode(
            client,
            zip_path,
            cwe,
            max_terminal_calls=15,
            max_chars=2000,
            carry_reasoning=True,
        )
        trace = normalize_messages(ep["trace"])
        hunks = hunks_for(aid, gt)
        meta = score_rollout_trace(trace, phase, gt, hunks, api_error=ep.get("api_error"))
        return {
            "alpha_id": aid,
            "phase": phase,
            "k": k,
            "seed": seed,
            "source": source_tag,
            "trace": trace,
            **meta,
        }

    write_lock = threading.Lock()
    completed = len(done)
    pa_hits = 0
    pb_vtns = 0
    with out_jsonl.open("a", encoding="utf-8") as fh:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_one, j) for j in jobs]
            for fut in as_completed(futs):
                try:
                    rec = fut.result()
                except Exception as exc:
                    print(f"RFT1_ROLL_ERR {type(exc).__name__}: {exc}", flush=True)
                    continue
                with write_lock:
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    completed += 1
                    if rec["phase"] == "a" and rec["format_valid"] and rec["file_f1"] >= 0.50 and not rec["has_unread_submit"]:
                        pa_hits += 1
                    elif rec["phase"] == "b" and rec["verified_abstain"]:
                        pb_vtns += 1
                    if completed % 100 == 0:
                        print(
                            f"RFT1_SHARD_{shard_idx} progress={completed}/{len(done)+len(jobs)} "
                            f"new_pa_ge05={pa_hits} new_pb_vtn={pb_vtns}",
                            flush=True,
                        )

    summary = {
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "advisories": len(shard_rows),
        "total_completed": completed,
        "new_pa_ge05": pa_hits,
        "new_pb_vtn": pb_vtns,
        "out_jsonl": str(out_jsonl),
    }
    print("RFT1_ROLL_SHARD_DONE " + json.dumps(summary), flush=True)
    return summary


def _pick_effective_accum(n_rows: int) -> int:
    """Choose effective batch size in [16, 32] with good step count divisible by 4."""
    if n_rows >= 640:
        return 24
    return 16


def _ceil_512(val: int) -> int:
    return ((val + 511) // 512) * 512


def build_rft1_dataset(
    *,
    manifest: Path,
    zips_dir: Path,
    roll_p0_dir: Path,
    shard_files: list[Path],
    out_dir: Path,
    tokenizer_model: str = BASE_INKLING,
    pa_share: float = 0.60,
    pb_tier1_share: float = 0.80,
    seed: int = 42,
    max_seq_cap: int = 28672,
    accum_override: int | None = None,
    out_prefix: str = "rft1",
) -> dict[str, Any]:
    """Step 2: Build 100% authentic uncropped multi-turn RFT-1 dataset with strict quality & zero-leakage assertions."""
    from transformers import AutoTokenizer

    from halo.data.chat_render import render_chat_template

    forbidden = _load_manifest_ids(LOCAL_VAL_MANIFEST) | _load_fresh_eval_ids()
    with manifest.open(encoding="utf-8") as handle:
        manifest_rows = {row["alpha_id"]: row for row in csv.DictReader(handle)}
    overlap_manifest = set(manifest_rows) & forbidden
    if overlap_manifest:
        raise RuntimeError(f"Manifest overlaps eval splits: {len(overlap_manifest)}")

    hunk_cache: dict[str, set[str]] = {}

    def hunks_for(aid: str, gt: list[str]) -> set[str]:
        if aid not in hunk_cache:
            pre = zips_dir / aid / "pre_push.zip"
            post = zips_dir / aid / "post_push.zip"
            acc: set[str] = set()
            for rel in gt:
                acc |= changed_lines(pre, post, rel)
            hunk_cache[aid] = acc
        return hunk_cache[aid]

    pa_by_id: dict[str, list[dict[str, Any]]] = {}
    pb_by_id: dict[str, list[dict[str, Any]]] = {}
    total_scanned = Counter()

    # 1. Load k=0 from roll_p0 (re-scoring with identical deterministic metadata)
    for aid, row in sorted(manifest_rows.items()):
        gt = filter_ground_truth(_parse_json_list(row.get("ground_truth_files") or "[]"))
        if not gt:
            continue
        for phase in ("a", "b"):
            tr_path = roll_p0_dir / f"{aid}_phase_{phase}_trace.json"
            if not tr_path.is_file():
                continue
            tr_raw = json.loads(tr_path.read_text(encoding="utf-8"))
            trace = normalize_messages(tr_raw.get("messages", tr_raw) if isinstance(tr_raw, dict) else tr_raw)
            hunks = hunks_for(aid, gt)
            meta = score_rollout_trace(trace, phase, gt, hunks)
            rec = {"alpha_id": aid, "phase": phase, "k": 0, "source": "roll_p0", "trace": trace, **meta}
            total_scanned[f"p{phase}"] += 1
            if phase == "a":
                pa_by_id.setdefault(aid, []).append(rec)
            else:
                pb_by_id.setdefault(aid, []).append(rec)

    # 2. Load k=1..7 PA & k=1..3 PB from sharded JSONLs
    for sf in shard_files:
        if not sf.is_file():
            continue
        with sf.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                aid = str(rec["alpha_id"])
                if aid in forbidden:
                    raise RuntimeError(f"EVAL LEAKAGE in rollout shard {sf}: {aid}")
                if aid not in manifest_rows:
                    continue
                phase = str(rec["phase"]).lower()
                total_scanned[f"p{phase}"] += 1
                if phase == "a":
                    pa_by_id.setdefault(aid, []).append(rec)
                elif phase == "b":
                    pb_by_id.setdefault(aid, []).append(rec)

    # 3. Select Phase A winners: format_valid, file_f1 >= 0.50, opened_gt_file, not has_unread_submit
    pa_rank_key = lambda r: (float(r["file_f1"]), float(r["recall"]), int(bool(r["saw_diff_hunk"])), -int(r["term_calls"]))
    pa_selected: list[dict[str, Any]] = []
    pa_second_exact_pool: list[dict[str, Any]] = []

    for aid, candidates in sorted(pa_by_id.items()):
        valid = [
            c
            for c in candidates
            if c.get("format_valid")
            and float(c.get("file_f1") or 0.0) >= 0.50
            and c.get("opened_gt_file")
            and not c.get("has_unread_submit")
            and not c.get("api_error")
            and not _has_canned_verdict(c["trace"])
        ]
        if not valid:
            continue
        valid.sort(key=pa_rank_key, reverse=True)
        best = valid[0]
        pa_selected.append(best)
        # Check for genuinely distinct 2nd F1 == 1.0 solution (used ONLY if total PA < 250)
        if float(best["file_f1"]) >= 1.0 - 1e-9:
            best_sig = best.get("signature") or _trace_solution_signature(best["trace"])
            for alt in valid[1:]:
                if float(alt["file_f1"]) < 1.0 - 1e-9:
                    break
                alt_sig = alt.get("signature") or _trace_solution_signature(alt["trace"])
                if alt_sig != best_sig:
                    pa_second_exact_pool.append(alt)
                    break

    pa_unique_count = len(pa_selected)
    pa_second_exact_added = 0
    if len(pa_selected) < 250 and pa_second_exact_pool:
        rng_alt = random.Random(seed)
        rng_alt.shuffle(pa_second_exact_pool)
        need = 250 - len(pa_selected)
        extra = pa_second_exact_pool[:need]
        pa_selected.extend(extra)
        pa_second_exact_added = len(extra)

    # 4. Select Phase B winners: Tier 1 (~80% saw_diff_hunk -> fallback opened_gt) + Tier 2 (~20% clean Turn-15 restraint)
    pb_tier1_hunk: list[dict[str, Any]] = []
    pb_tier1_opened: list[dict[str, Any]] = []
    pb_tier2_restraint: list[dict[str, Any]] = []

    for aid, candidates in sorted(pb_by_id.items()):
        valid = [
            c
            for c in candidates
            if c.get("format_valid")
            and c.get("verified_abstain")
            and not c.get("api_error")
            and not _has_canned_verdict(c["trace"])
        ]
        if not valid:
            continue
        hunk_hits = [c for c in valid if c.get("saw_diff_hunk")]
        if hunk_hits:
            hunk_hits.sort(key=lambda r: (int(r.get("read_code_files_count", 0)), -int(r["term_calls"])), reverse=True)
            chosen = dict(hunk_hits[0])
            chosen["pb_tier"] = "tier1_saw_hunk"
            pb_tier1_hunk.append(chosen)
            continue
        opened_hits = [c for c in valid if c.get("opened_gt_file")]
        if opened_hits:
            opened_hits.sort(key=lambda r: (int(r.get("read_code_files_count", 0)), -int(r["term_calls"])), reverse=True)
            chosen = dict(opened_hits[0])
            chosen["pb_tier"] = "tier1_opened_gt"
            pb_tier1_opened.append(chosen)
            continue
        restraint_hits = [
            c for c in valid if int(c.get("term_calls", 0)) >= 14 and int(c.get("read_code_files_count", 0)) >= 2
        ]
        if restraint_hits:
            restraint_hits.sort(key=lambda r: (int(r.get("read_code_files_count", 0)), int(r["term_calls"])), reverse=True)
            chosen = dict(restraint_hits[0])
            chosen["pb_tier"] = "tier2_turn15_restraint"
            pb_tier2_restraint.append(chosen)

    # 5. Tokenize ALL candidate rows upfront using Inkling-2-Mini chat template to measure lengths & filter outliers cleanly
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_model, trust_remote_code=True)

    def _clean_sft_messages(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
        msgs = normalize_messages(trace)
        while msgs and msgs[-1].get("role") == "tool":
            msgs.pop()
        return msgs

    def _measure_tokens(rec: dict[str, Any]) -> int | None:
        msgs = _clean_sft_messages(rec["trace"])
        try:
            rendered = render_chat_template(tokenizer, msgs, tools=TOOLS_SCHEMA, clear_thinking=False)
        except Exception:
            try:
                rendered = render_chat_template(tokenizer, msgs, tools=TOOLS_SCHEMA)
            except Exception:
                return None
        ids = tokenizer(rendered, add_special_tokens=True)["input_ids"]
        return len(ids)

    all_cand = pa_selected + pb_tier1_hunk + pb_tier1_opened + pb_tier2_restraint
    lengths_raw: list[int] = []
    valid_cands_map: dict[int, int] = {}
    render_drops = 0
    for idx, rec in enumerate(all_cand):
        n_tok = _measure_tokens(rec)
        if n_tok is None or n_tok == 0:
            render_drops += 1
            continue
        valid_cands_map[idx] = n_tok
        lengths_raw.append(n_tok)

    if not lengths_raw:
        raise RuntimeError("No renderable RFT-1 trajectories found!")
    lengths_sorted = sorted(lengths_raw)
    p50 = lengths_sorted[int(0.50 * (len(lengths_sorted) - 1))]
    p95 = lengths_sorted[int(0.95 * (len(lengths_sorted) - 1))]
    p99 = lengths_sorted[int(0.99 * (len(lengths_sorted) - 1))]
    raw_max = lengths_sorted[-1]
    # Set max_length safely above p99 (capped at max_seq_cap for B200 VRAM safety), dropping any outlier above max_length
    chosen_max_len = min(max_seq_cap, max(_ceil_512(p99 + 512), 16384))
    if raw_max <= max_seq_cap:
        chosen_max_len = max(chosen_max_len, _ceil_512(raw_max + 256))
        chosen_max_len = min(max_seq_cap, chosen_max_len)

    def _keep_fit(lst: list[dict[str, Any]], offset: int) -> tuple[list[dict[str, Any]], int]:
        kept, dropped = [], 0
        for local_i, rec in enumerate(lst):
            n_tok = valid_cands_map.get(offset + local_i)
            if n_tok is None or n_tok > chosen_max_len:
                dropped += 1
                continue
            c = dict(rec)
            c["seq_tokens"] = n_tok
            kept.append(c)
        return kept, dropped

    off0 = 0
    pa_fit, drop_pa = _keep_fit(pa_selected, off0)
    off1 = len(pa_selected)
    pb_t1_hunk_fit, drop_pb1 = _keep_fit(pb_tier1_hunk, off1)
    off2 = off1 + len(pb_tier1_hunk)
    pb_t1_open_fit, drop_pb1o = _keep_fit(pb_tier1_opened, off2)
    off3 = off2 + len(pb_tier1_opened)
    pb_t2_fit, drop_pb2 = _keep_fit(pb_tier2_restraint, off3)
    dropped_outliers = drop_pa + drop_pb1 + drop_pb1o + drop_pb2

    # 6. Balance 60% PA / 40% PB (PB split ~80% Tier 1 / ~20% Tier 2)
    rng = random.Random(seed)
    rng.shuffle(pb_t1_hunk_fit)
    rng.shuffle(pb_t1_open_fit)
    rng.shuffle(pb_t2_fit)
    pb_t1_pool = pb_t1_hunk_fit + pb_t1_open_fit  # Prioritize saw_diff_hunk first!

    pb_budget = int(round(len(pa_fit) * (1.0 - pa_share) / pa_share))
    want_t1 = int(round(pb_budget * pb_tier1_share))
    want_t2 = pb_budget - want_t1
    take_t1 = pb_t1_pool[: min(len(pb_t1_pool), want_t1)]
    take_t2 = pb_t2_fit[: min(len(pb_t2_fit), want_t2)]
    # Top up from whichever PB tier has remaining room if the other is short
    rem_pb = pb_budget - (len(take_t1) + len(take_t2))
    if rem_pb > 0:
        extra_t1 = pb_t1_pool[len(take_t1) : len(take_t1) + rem_pb]
        take_t1.extend(extra_t1)
        rem_pb -= len(extra_t1)
    if rem_pb > 0:
        extra_t2 = pb_t2_fit[len(take_t2) : len(take_t2) + rem_pb]
        take_t2.extend(extra_t2)

    pb_kept = take_t1 + take_t2
    pa_kept = list(pa_fit)
    # If PB pool is smaller than target, keep all PB and trim PA only if PA share exceeds 65%
    if pb_kept and len(pa_kept) / (len(pa_kept) + len(pb_kept)) > 0.65:
        target_pa = int(round(len(pb_kept) * pa_share / (1.0 - pa_share)))
        pa_kept.sort(key=pa_rank_key, reverse=True)
        pa_kept = pa_kept[:target_pa]

    combined = pa_kept + pb_kept
    rng.shuffle(combined)

    # Hard assertions
    final_ids = {str(r["alpha_id"]) for r in combined}
    assert len(final_ids & forbidden) == 0, "LEAKAGE DETECTED in final RFT-1 dataset!"
    assert all(not _has_canned_verdict(r["trace"]) for r in combined), "Canned verdict string detected!"
    assert all(int(r["seq_tokens"]) <= chosen_max_len for r in combined), "Truncated trace detected!"
    per_pair = Counter((r["alpha_id"], r["phase"]) for r in combined)
    assert max(per_pair.values(), default=0) <= 2, f"Exceeded max 2 trajectories per (alpha_id, phase): {max(per_pair.values())}"

    # Write clean Halo SFT JSONL (`messages` + `tools` + metadata)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_jsonl = out_dir / f"{out_prefix}_train.jsonl"
    with train_jsonl.open("w", encoding="utf-8") as fh:
        for r in combined:
            row_out = {
                "messages": _clean_sft_messages(r["trace"]),
                "tools": TOOLS_SCHEMA,
                "alpha_id": r["alpha_id"],
                "phase": r["phase"],
                "k": r["k"],
                "source": r["source"],
                "file_f1": r["file_f1"],
                "pb_tier": r.get("pb_tier", ""),
                "seq_tokens": r["seq_tokens"],
            }
            fh.write(json.dumps(row_out) + "\n")

    final_pa = [r for r in combined if r["phase"] == "a"]
    final_pb = [r for r in combined if r["phase"] == "b"]
    pb_t1_hunk_n = sum(1 for r in final_pb if r.get("pb_tier") == "tier1_saw_hunk")
    pb_t1_open_n = sum(1 for r in final_pb if r.get("pb_tier") == "tier1_opened_gt")
    pb_t2_n = sum(1 for r in final_pb if r.get("pb_tier") == "tier2_turn15_restraint")
    accum = int(accum_override) if accum_override and accum_override > 0 else _pick_effective_accum(len(combined))
    steps_per_epoch = len(combined) // accum
    ckpt_50 = max(1, round(steps_per_epoch * 0.50))
    ckpt_75 = max(ckpt_50 + 1, round(steps_per_epoch * 0.75))
    ckpt_100 = max(ckpt_75 + 1, steps_per_epoch)

    stats = {
        "out_prefix": out_prefix,
        "exclude_git_probes": exclude_git_probes,
        "git_probe_count": git_probe_count,
        "raw_git_probe_rollouts_pa": pa_raw_git_rollouts,
        "raw_git_probe_rollouts_pb": pb_raw_git_rollouts,
        "pa_ids_unfiltered_qual": pa_ids_unfiltered_qual,
        "pa_ids_rescued_clean_fallback": pa_ids_rescued_clean_fallback,
        "pa_ids_lost_all_git_probed": pa_ids_lost_all_git_probed,
        "pb_ids_unfiltered_qual": pb_ids_unfiltered_qual,
        "pb_ids_rescued_clean_fallback": pb_ids_rescued_clean_fallback,
        "pb_ids_lost_all_git_probed": pb_ids_lost_all_git_probed,
        "scanned_rollouts": dict(total_scanned),
        "pa_unique_winners_ge05": pa_unique_count,
        "pa_second_exact_added": pa_second_exact_added,
        "pa_total": len(final_pa),
        "pa_f1_exact_1": sum(1 for r in final_pa if float(r["file_f1"]) >= 1.0 - 1e-9),
        "pa_multifile_sub_ge2": sum(1 for r in final_pa if int(r.get("n_submitted", 0)) >= 2),
        "pa_multifile_gt_ge2": sum(1 for r in final_pa if int(r.get("n_gt", 0)) >= 2),
        "pa_mean_f1": round(sum(float(r["file_f1"]) for r in final_pa) / max(1, len(final_pa)), 4),
        "pa_source_breakdown": dict(Counter(str(r.get("source", "")) for r in final_pa)),
        "pb_total": len(final_pb),
        "pb_tier1_saw_diff_hunk": pb_t1_hunk_n,
        "pb_tier1_opened_gt_fallback": pb_t1_open_n,
        "pb_tier2_turn15_restraint": pb_t2_n,
        "pb_source_breakdown": dict(Counter(str(r.get("source", "")) for r in final_pb)),
        "total_rows": len(combined),
        "pa_pct": round(100.0 * len(final_pa) / max(1, len(combined)), 2),
        "pb_pct": round(100.0 * len(final_pb) / max(1, len(combined)), 2),
        "unique_alpha_ids": len(final_ids),
        "overlap_local_val_and_fresh": 0,
        "canned_verdict_strings": 0,
        "truncated_traces": 0,
        "render_drops": render_drops,
        "dropped_length_outliers": dropped_outliers,
        "seq_tokens_p50": p50,
        "seq_tokens_p95": p95,
        "seq_tokens_p99": p99,
        "seq_tokens_raw_max": raw_max,
        "seq_tokens_kept_max": max(int(r["seq_tokens"]) for r in combined),
        "chosen_max_length": chosen_max_len,
        "effective_batch_size": accum,
        "steps_per_epoch": steps_per_epoch,
        "eval_checkpoints": [ckpt_50, ckpt_75, ckpt_100],
        "train_jsonl": str(train_jsonl),
    }
    (out_dir / f"{out_prefix}_dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    sys.stdout.write(f"{out_prefix.upper()}_DATASET_STATS " + json.dumps(stats) + "\n")
    sys.stdout.flush()
    return stats


build_rft_dataset = build_rft1_dataset


def verify_sft_mask_one_step(
    *,
    train_jsonl: Path,
    max_length: int,
    base_model: str = BASE_INKLING,
    out_path: Path,
) -> dict[str, Any]:
    """Step 3: Mandatory 1-step SFT dataloader mask verification before full training."""
    from datasets import load_dataset
    from transformers import AutoConfig, AutoTokenizer

    from halo.data.collators.factory import select_data_collator
    from halo.data.pipeline.text_rows import build_chat_row_processor
    from halo.data.turn_markers import resolve_eos_token_ids

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"
    hf_config = AutoConfig.from_pretrained(base_model, trust_remote_code=True)
    eos_ids = resolve_eos_token_ids(tokenizer, hf_config, None)

    ds = load_dataset("json", data_files={"train": str(train_jsonl)})["train"]
    # Try interleaved_thinking=True first; verify it preserves all assistant turns' reasoning_content + tool_calls
    interleaved = True
    processor = build_chat_row_processor(
        tokenizer=tokenizer,
        max_length=max_length,
        conversation_field="messages",
        system_prompt=None,
        model_supports_system_role=True,
        add_generation_prompt=False,
        interleaved_thinking=interleaved,
        tools_field="tools",
        reasoning_effort_field=None,
        eos_token_ids=eos_ids,
    )

    # Check ALL rows for truncation and pick a rich multi-turn sample (>= 4 assistant turns with reasoning_content)
    truncated_rows = 0
    max_seen_len = 0
    sample_row = None
    sample_raw = None
    for idx in range(len(ds)):
        raw = ds[idx]
        proc = processor(raw)
        if proc.get("_reject_reason"):
            truncated_rows += 1
            continue
        ids = proc["input_ids"]
        if len(ids) > max_seen_len:
            max_seen_len = len(ids)
        if len(ids) >= max_length:
            truncated_rows += 1
        if sample_row is None:
            assts = [m for m in raw["messages"] if m.get("role") == "assistant"]
            if len(assts) >= 4 and any(m.get("reasoning_content") for m in assts[:-1]):
                sample_row = proc
                sample_raw = raw

    if sample_row is None:
        raise RuntimeError("Could not find a multi-turn sample with reasoning_content for mask verification")
    if truncated_rows > 0:
        raise RuntimeError(f"Found {truncated_rows} truncated/rejected rows at max_length={max_length}")

    collator = select_data_collator(
        tokenizer,
        train_on_completions_only=True,
        padding_free=False,
        packing=False,
        assistant_message_template="<|message_model|>",
        train_on_last_assistant_only=False,
        model_config=hf_config,
        generation_config=None,
        per_device_train_batch_size=1,
    )
    batch = collator([{"input_ids": sample_row["input_ids"], "attention_mask": sample_row["attention_mask"]}])
    input_ids = batch["input_ids"][0].tolist()
    labels = batch["labels"][0].tolist()

    # Decode masked (-100) vs unmasked (!= -100) contiguous spans
    unmasked_spans: list[str] = []
    masked_spans: list[str] = []
    cur_ids: list[int] = []
    cur_unmasked: bool | None = None
    for tid, lab in zip(input_ids, labels, strict=True):
        is_un = lab != -100
        if cur_unmasked is None:
            cur_unmasked = is_un
        if is_un != cur_unmasked:
            txt = tokenizer.decode(cur_ids, skip_special_tokens=False)
            (unmasked_spans if cur_unmasked else masked_spans).append(txt)
            cur_ids = [tid]
            cur_unmasked = is_un
        else:
            cur_ids.append(tid)
    if cur_ids:
        txt = tokenizer.decode(cur_ids, skip_special_tokens=False)
        (unmasked_spans if cur_unmasked else masked_spans).append(txt)

    unmasked_blob = "\n".join(unmasked_spans)
    n_asst_expected = sum(1 for m in sample_raw["messages"] if m.get("role") == "assistant")
    n_tool_expected = sum(1 for m in sample_raw["messages"] if m.get("role") == "tool")

    # Verify zero system/user/tool leakage into unmasked spans
    leaked_markers = [
        tok for tok in ("<|message_system|>", "<|message_user|>", "<|message_tool|>") if tok in unmasked_blob
    ]
    # Also check first tool output snippet is strictly in masked spans, NOT unmasked spans
    tool_snippet = next(
        (str(m.get("content") or "").strip()[:60] for m in sample_raw["messages"] if m.get("role") == "tool" and len(str(m.get("content") or "").strip()) >= 25),
        "",
    )
    tool_body_leaked = bool(tool_snippet and tool_snippet in unmasked_blob)

    # Verify assistant turns, reasoning_content, tool_calls, and EOS are preserved unmasked
    early_reasoning = next(
        (str(m.get("reasoning_content") or "").strip()[:60] for m in sample_raw["messages"][:-1] if m.get("role") == "assistant" and len(str(m.get("reasoning_content") or "").strip()) >= 25),
        "",
    )
    reasoning_preserved = bool(not early_reasoning or early_reasoning in unmasked_blob)
    tool_call_preserved = "terminal" in unmasked_blob and (
        "submit_vulnerable_files" in unmasked_blob or "submit_no_vulnerability_found" in unmasked_blob
    )
    eos_unmasked = any(int(lab) in eos_ids for lab in labels if int(lab) != -100)

    report = {
        "alpha_id": sample_raw.get("alpha_id"),
        "phase": sample_raw.get("phase"),
        "interleaved_thinking": interleaved,
        "max_length": max_length,
        "max_seen_len": max_seen_len,
        "truncated_rows": truncated_rows,
        "sample_total_tokens": len(input_ids),
        "sample_unmasked_tokens": sum(1 for lab in labels if lab != -100),
        "sample_masked_tokens": sum(1 for lab in labels if lab == -100),
        "expected_assistant_turns": n_asst_expected,
        "unmasked_span_count": len(unmasked_spans),
        "expected_tool_turns": n_tool_expected,
        "leaked_role_markers": leaked_markers,
        "tool_body_leaked": tool_body_leaked,
        "early_reasoning_preserved": reasoning_preserved,
        "tool_call_preserved": tool_call_preserved,
        "eos_unmasked": eos_unmasked,
        "first_masked_preview": (masked_spans[0][:240] if masked_spans else ""),
        "first_unmasked_preview": (unmasked_spans[0][:240] if unmasked_spans else ""),
        "last_unmasked_preview": (unmasked_spans[-1][-240:] if unmasked_spans else ""),
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    sys.stdout.write("RFT1_MASK_SAMPLE " + json.dumps(report, indent=2) + "\n")
    sys.stdout.flush()

    if leaked_markers or tool_body_leaked:
        raise RuntimeError(f"SFT mask leakage detected! markers={leaked_markers}, tool_body_leaked={tool_body_leaked}")
    if len(unmasked_spans) != n_asst_expected:
        raise RuntimeError(
            f"Unmasked span count ({len(unmasked_spans)}) != assistant turns ({n_asst_expected})!"
        )
    if not reasoning_preserved or not tool_call_preserved or not eos_unmasked:
        raise RuntimeError(
            f"Assistant supervision check failed: reasoning={reasoning_preserved}, tool_call={tool_call_preserved}, eos={eos_unmasked}"
        )
    sys.stdout.write("RFT1_MASK_VERIFIED_OK\n")
    sys.stdout.flush()
    return report


def train_rft1_sft(
    *,
    dataset_stats: dict[str, Any],
    run_dir: Path,
    base_model: str = BASE_INKLING,
    learning_rate: float = 2.0e-5,
    num_train_epochs: float = 1.0,
    accum_override: int | None = None,
    seed: int = 42,
    align_to_quarters: bool = True,
) -> dict[str, Any]:
    """Step 3 (mask check) + Step 4: Fresh attention-only LoRA SFT from Inkling-2-Mini."""
    import yaml

    train_jsonl = Path(dataset_stats["train_jsonl"])
    max_length = int(dataset_stats["chosen_max_length"])
    accum = int(accum_override) if accum_override and accum_override > 0 else int(dataset_stats["effective_batch_size"])

    run_dir.mkdir(parents=True, exist_ok=True)
    # Mandatory Step 3 mask verification before launching training
    mask_report = verify_sft_mask_one_step(
        train_jsonl=train_jsonl,
        max_length=max_length,
        base_model=base_model,
        out_path=run_dir / "mask_verification.json",
    )

    raw_lines = [line for line in train_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    unit = accum * 4 if align_to_quarters else accum
    if len(raw_lines) >= unit:
        aligned_n = (len(raw_lines) // unit) * unit
        aligned_jsonl = run_dir / "rft_train_aligned.jsonl"
        aligned_jsonl.write_text("\n".join(raw_lines[:aligned_n]) + "\n", encoding="utf-8")
        steps_per_epoch = aligned_n // accum
        sft_dataset_path = aligned_jsonl
    else:
        aligned_n = (len(raw_lines) // accum) * accum
        aligned_jsonl = run_dir / "rft_train_aligned.jsonl"
        aligned_jsonl.write_text("\n".join(raw_lines[:aligned_n]) + "\n", encoding="utf-8")
        steps_per_epoch = max(4, aligned_n // accum)
        sft_dataset_path = aligned_jsonl

    total_steps = max(4, int(round(steps_per_epoch * float(num_train_epochs))))
    if align_to_quarters:
        save_steps = max(1, total_steps // 4)
        eval_ckpts = sorted({max(1, save_steps * 2), max(1, save_steps * 3), total_steps})
        save_total_limit = 8
    else:
        save_steps = 1
        eval_ckpts = sorted(
            {
                max(1, int(round(total_steps * 0.50))),
                max(1, int(round(total_steps * 0.75))),
                total_steps,
            }
        )
        save_total_limit = max(8, total_steps + 2)
    warmup_steps = max(1, int(round(total_steps * 0.08)))
    cfg = {
        "model_name_or_path": base_model,
        "pad_token": "<|endoftext|>",
        "moe_balancing": "none",
        "use_peft": True,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.0,
        "lora_target_modules": ["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear"],
        "merge_expert_lora_on_save": False,
        "dataset": [str(sft_dataset_path)],
        "conversation_field": "messages",
        "tools_field": "tools",
        "train_on_completions_only": True,
        "assistant_message_template": "<|message_model|>",
        "interleaved_thinking": True,
        "dataset_num_proc": 8,
        "packing": False,
        "max_length": int(max_length),
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": int(accum),
        "dataloader_drop_last": True,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "learning_rate": float(learning_rate),
        "lr_scheduler_type": "cosine",
        "warmup_steps": int(warmup_steps),
        "num_train_epochs": float(num_train_epochs),
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "seed": int(seed),
        "output_dir": str(run_dir / "ckpt"),
        "save_strategy": "steps",
        "save_steps": int(save_steps),
        "save_only_model": True,
        "save_total_limit": int(save_total_limit),
        "eval_strategy": "no",
        "logging_steps": 1,
        "report_to": "none",
    }
    cfg_path = run_dir / "rft_sft.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    schedule = {
        "base_model": base_model,
        "aligned_rows": aligned_n,
        "effective_batch_size": accum,
        "num_train_epochs": float(num_train_epochs),
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "save_steps": save_steps,
        "eval_checkpoints": eval_ckpts,
        "max_length": max_length,
        "learning_rate": learning_rate,
        "warmup_steps": warmup_steps,
        "mask_verification": mask_report,
    }
    (run_dir / "schedule.json").write_text(json.dumps(schedule, indent=2), encoding="utf-8")
    sys.stdout.write("RFT_SFT_SCHEDULE " + json.dumps(schedule) + "\n")
    sys.stdout.flush()

    log_path = run_dir / "train.log"
    cmd = ["torchrun", "--nproc_per_node=1", "--standalone", "/app/scripts/training/sft.py", str(cfg_path)]
    with log_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            cmd, cwd="/app", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            fh.write(line)
        code = proc.wait()
    if code != 0:
        raise RuntimeError(f"RFT SFT failed with exit code {code}")

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    if re.search(r"'loss':\s*'?nan\b", log_text, flags=re.I):
        raise RuntimeError("NaN detected in RFT SFT training log!")

    return schedule


train_rft_sft = train_rft1_sft


# ==============================================================================
# Step 2: Targeted RFT-2 Planner, Sharded Rollout Runner, and 3-Fix Dataset Builder
# ==============================================================================

def build_rft2_targeted_plan(
    *,
    manifest: Path,
    zips_dir: Path,
    roll_p0_dir: Path,
    rft1_shard_files: list[Path],
    out_path: Path,
) -> dict[str, Any]:
    """Compute per-advisory targeted K counts from roll_p0 + RFT-1 rollouts:
    - PA: K=8 if best_clean_f1 < 0.50; K=4 if 0.50 <= best_clean_f1 < 1.0; K=0 if best_clean_f1 == 1.0.
    - PB: K=4 if no clean saw_diff_hunk==True verified_abstain yet; else K=0.
    """
    forbidden = _load_manifest_ids(LOCAL_VAL_MANIFEST) | _load_fresh_eval_ids()
    with manifest.open(encoding="utf-8") as handle:
        manifest_rows = {row["alpha_id"]: row for row in csv.DictReader(handle)}
    if set(manifest_rows) & forbidden:
        raise RuntimeError("EVAL LEAKAGE in local_train manifest!")

    hunk_cache: dict[str, set[str]] = {}

    def hunks_for(aid: str, gt: list[str]) -> set[str]:
        if aid not in hunk_cache:
            pre = zips_dir / aid / "pre_push.zip"
            post = zips_dir / aid / "post_push.zip"
            acc: set[str] = set()
            for rel in gt:
                acc |= changed_lines(pre, post, rel)
            hunk_cache[aid] = acc
        return hunk_cache[aid]

    best_pa_f1: dict[str, float] = {aid: 0.0 for aid in manifest_rows}
    has_pb_hunk: dict[str, bool] = {aid: False for aid in manifest_rows}

    def _update(aid: str, phase: str, meta: dict[str, Any]) -> None:
        if aid not in manifest_rows:
            return
        if not meta.get("format_valid") or meta.get("api_error"):
            return
        if phase == "a":
            if meta.get("opened_gt_file") and not meta.get("has_unread_submit"):
                f1 = float(meta.get("file_f1") or 0.0)
                if f1 > best_pa_f1[aid]:
                    best_pa_f1[aid] = f1
        elif phase == "b":
            if meta.get("verified_abstain") and meta.get("saw_diff_hunk"):
                has_pb_hunk[aid] = True

    # 1. Scan roll_p0 (k=0)
    for aid, row in sorted(manifest_rows.items()):
        gt = filter_ground_truth(_parse_json_list(row.get("ground_truth_files") or "[]"))
        if not gt:
            continue
        for phase in ("a", "b"):
            tp = roll_p0_dir / f"{aid}_phase_{phase}_trace.json"
            if not tp.is_file():
                continue
            raw = json.loads(tp.read_text(encoding="utf-8"))
            trace = normalize_messages(raw.get("messages", raw) if isinstance(raw, dict) else raw)
            meta = score_rollout_trace(trace, phase, gt, hunks_for(aid, gt))
            _update(aid, phase, meta)

    # 2. Scan RFT-1 shards
    for sf in rft1_shard_files:
        if not sf.is_file():
            continue
        with sf.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                _update(str(rec.get("alpha_id", "")), str(rec.get("phase", "")).lower(), rec)

    per_id: dict[str, dict[str, Any]] = {}
    counts = Counter()
    for aid in sorted(manifest_rows):
        f1 = best_pa_f1[aid]
        if f1 >= 1.0 - 1e-9:
            pa_k = 0
            counts["pa_k0_exact"] += 1
        elif f1 >= 0.50:
            pa_k = 4
            counts["pa_k4_partial"] += 1
        else:
            pa_k = 8
            counts["pa_k8_miss"] += 1
        pb_k = 0 if has_pb_hunk[aid] else 4
        counts["pb_k0_has_hunk" if pb_k == 0 else "pb_k4_need_hunk"] += 1
        counts["total_pa_rollouts"] += pa_k
        counts["total_pb_rollouts"] += pb_k
        per_id[aid] = {
            "pa_k": pa_k,
            "pb_k": pb_k,
            "best_clean_f1": round(f1, 4),
            "has_pb_hunk": has_pb_hunk[aid],
        }

    plan = {"summary": dict(counts), "per_id": per_id}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    sys.stdout.write("RFT2_TARGETED_PLAN " + json.dumps(plan["summary"]) + "\n")
    sys.stdout.flush()
    return plan


def run_targeted_rollout_shard(
    *,
    manifest: Path,
    zips_dir: Path,
    plan_path: Path,
    api_base: str,
    model: str,
    out_jsonl: Path,
    shard_idx: int = 0,
    num_shards: int = 3,
    workers: int = 24,
    temperature: float = 0.75,
    source_tag: str = "live_rft2_targeted",
    seed_offset: int = 300,
) -> dict[str, Any]:
    """Execute shard `shard_idx / num_shards` of the targeted RFT-2 rollout plan at temp=0.75."""
    forbidden = _load_manifest_ids(LOCAL_VAL_MANIFEST) | _load_fresh_eval_ids()
    with manifest.open(encoding="utf-8") as handle:
        manifest_rows = {row["alpha_id"]: row for row in csv.DictReader(handle)}
    if set(manifest_rows) & forbidden:
        raise RuntimeError("EVAL LEAKAGE in rollout manifest!")

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    per_id = plan["per_id"]

    all_jobs: list[tuple[dict[str, str], str, int, int]] = []
    for aid in sorted(per_id):
        row = manifest_rows.get(aid)
        if row is None:
            continue
        spec = per_id[aid]
        for k in range(1, int(spec["pa_k"]) + 1):
            all_jobs.append((row, "a", k, 100 + seed_offset + k))
        for k in range(1, int(spec["pb_k"]) + 1):
            all_jobs.append((row, "b", k, 200 + seed_offset + k))

    shard_jobs = [job for idx, job in enumerate(all_jobs) if idx % num_shards == shard_idx]

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[str, str, int]] = set()
    if out_jsonl.is_file():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                done.add((str(rec["alpha_id"]), str(rec["phase"]), int(rec["k"])))
            except Exception:
                continue

    todo = [j for j in shard_jobs if (j[0]["alpha_id"], j[1], j[2]) not in done]
    print(
        f"RFT2_TARGETED_SHARD {shard_idx}/{num_shards}: total_plan_jobs={len(all_jobs)} "
        f"shard_jobs={len(shard_jobs)} already_done={len(done)} todo={len(todo)} temp={temperature} workers={workers}",
        flush=True,
    )

    hunk_cache: dict[str, set[str]] = {}
    hunk_lock = threading.Lock()

    def hunks_for(aid: str, gt: list[str]) -> set[str]:
        with hunk_lock:
            if aid in hunk_cache:
                return hunk_cache[aid]
        pre = zips_dir / aid / "pre_push.zip"
        post = zips_dir / aid / "post_push.zip"
        acc: set[str] = set()
        for rel in gt:
            acc |= changed_lines(pre, post, rel)
        with hunk_lock:
            hunk_cache[aid] = acc
        return acc

    def _run_one(job: tuple[dict[str, str], str, int, int]) -> dict[str, Any]:
        row, phase, k, seed = job
        aid = row["alpha_id"]
        gt = filter_ground_truth(_parse_json_list(row.get("ground_truth_files") or "[]"))
        cwe = _parse_json_list(row.get("cwe_description") or "[]")
        zip_path = zips_dir / aid / ("pre_push.zip" if phase == "a" else "post_push.zip")
        client = OpenAIVLLMClient(
            api_base,
            model,
            temperature=temperature,
            max_tokens=4096,
            frequency_penalty=0.3,
            seed=seed,
            timeout=180,
        )
        ep = run_episode(
            client,
            zip_path,
            cwe,
            max_terminal_calls=15,
            max_chars=2000,
            carry_reasoning=True,
        )
        trace = normalize_messages(ep["trace"])
        meta = score_rollout_trace(trace, phase, gt, hunks_for(aid, gt), api_error=ep.get("api_error"))
        return {
            "alpha_id": aid,
            "phase": phase,
            "k": k,
            "seed": seed,
            "source": source_tag,
            "trace": trace,
            **meta,
        }

    write_lock = threading.Lock()
    completed = len(done)
    pa_hits = 0
    pb_hunk_hits = 0
    with out_jsonl.open("a", encoding="utf-8") as fh:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_one, j) for j in todo]
            for fut in as_completed(futs):
                try:
                    rec = fut.result()
                except Exception as exc:
                    print(f"RFT2_ROLL_ERR {type(exc).__name__}: {exc}", flush=True)
                    continue
                with write_lock:
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    completed += 1
                    if (
                        rec["phase"] == "a"
                        and rec["format_valid"]
                        and rec["file_f1"] >= 0.50
                        and rec["precision"] >= 0.50
                        and not rec["has_unread_submit"]
                    ):
                        pa_hits += 1
                    elif rec["phase"] == "b" and rec["verified_abstain"] and rec["saw_diff_hunk"]:
                        pb_hunk_hits += 1
                    if completed % 100 == 0:
                        print(
                            f"RFT2_SHARD_{shard_idx} progress={completed}/{len(shard_jobs)} "
                            f"new_pa_ge05={pa_hits} new_pb_hunk={pb_hunk_hits}",
                            flush=True,
                        )

    summary = {
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "shard_jobs": len(shard_jobs),
        "total_completed": completed,
        "new_pa_ge05_p05": pa_hits,
        "new_pb_saw_hunk": pb_hunk_hits,
        "out_jsonl": str(out_jsonl),
    }
    print("RFT2_TARGETED_SHARD_DONE " + json.dumps(summary), flush=True)
    return summary


def build_rft2_targeted_dataset(
    *,
    manifest: Path,
    zips_dir: Path,
    roll_p0_dir: Path,
    shard_files: list[Path],
    out_dir: Path,
    extra_roll_dirs: list[tuple[str, Path]] | None = None,
    tokenizer_model: str = BASE_INKLING,
    pa_share: float = 0.50,
    seed: int = 42,
    max_seq_cap: int = 28672,
    accum_override: int | None = 16,
    out_prefix: str = "rft2",
    exclude_git_probes: bool = False,
) -> dict[str, Any]:
    """Build pooled RFT-2 dataset with all 3 strict fixes:
    Fix 1: 0% Tier-2 wandering misses — Phase B requires verified_abstain==True AND opened_gt_file==True (prefer saw_diff_hunk==True).
    Fix 2: Strictly max 1 best trajectory per (alpha_id, phase) — zero duplicate advisories.
    Fix 3: Phase A requires format_valid, opened_gt_file, not has_unread_submit, file_f1 >= 0.50, precision >= 0.50,
           ranked by (file_f1, precision, recall, saw_diff_hunk, -term_calls).
    Balance: 50% PA / 50% PB by unique trajectory count, 0 overlap with local_val/fresh_2026_eval, 0 canned, 0 truncation.
    """
    from transformers import AutoTokenizer

    from halo.data.chat_render import render_chat_template

    forbidden = _load_manifest_ids(LOCAL_VAL_MANIFEST) | _load_fresh_eval_ids()
    with manifest.open(encoding="utf-8") as handle:
        manifest_rows = {row["alpha_id"]: row for row in csv.DictReader(handle)}
    if set(manifest_rows) & forbidden:
        raise RuntimeError("Manifest overlaps eval splits!")

    hunk_cache: dict[str, set[str]] = {}

    def hunks_for(aid: str, gt: list[str]) -> set[str]:
        if aid not in hunk_cache:
            pre = zips_dir / aid / "pre_push.zip"
            post = zips_dir / aid / "post_push.zip"
            acc: set[str] = set()
            for rel in gt:
                acc |= changed_lines(pre, post, rel)
            hunk_cache[aid] = acc
        return hunk_cache[aid]

    pa_by_id: dict[str, list[dict[str, Any]]] = {}
    pb_by_id: dict[str, list[dict[str, Any]]] = {}
    total_scanned = Counter()

    # 1. Load roll_p0 (k=0)
    for aid, row in sorted(manifest_rows.items()):
        gt = filter_ground_truth(_parse_json_list(row.get("ground_truth_files") or "[]"))
        if not gt:
            continue
        for phase in ("a", "b"):
            tp = roll_p0_dir / f"{aid}_phase_{phase}_trace.json"
            if not tp.is_file():
                continue
            raw = json.loads(tp.read_text(encoding="utf-8"))
            trace = normalize_messages(raw.get("messages", raw) if isinstance(raw, dict) else raw)
            meta = score_rollout_trace(trace, phase, gt, hunks_for(aid, gt))
            rec = {"alpha_id": aid, "phase": phase, "k": 0, "source": "roll_p0", "trace": trace, **meta}
            total_scanned[f"p{phase}"] += 1
            (pa_by_id if phase == "a" else pb_by_id).setdefault(aid, []).append(rec)

    # 2. Load ALL pooled shard files (RFT-1 P_0 + RFT-2 R2_GEN)
    for sf in shard_files:
        if not sf.is_file():
            continue
        with sf.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                aid = str(rec["alpha_id"])
                if aid in forbidden:
                    raise RuntimeError(f"EVAL LEAKAGE in shard {sf}: {aid}")
                if aid not in manifest_rows:
                    continue
                phase = str(rec["phase"]).lower()
                total_scanned[f"p{phase}"] += 1
                (pa_by_id if phase == "a" else pb_by_id).setdefault(aid, []).append(rec)

    # Track baseline unique qualifying PA / PB before extra_roll_dirs (for RFT-3 gain accounting)
    def _is_valid_pa_raw(c: dict[str, Any]) -> bool:
        return bool(
            c.get("format_valid")
            and float(c.get("file_f1") or 0.0) >= 0.50
            and float(c.get("precision") or 0.0) >= 0.50
            and c.get("opened_gt_file")
            and not c.get("has_unread_submit")
            and not c.get("api_error")
            and not _has_canned_verdict(c["trace"])
        )

    def _is_valid_pb_raw(c: dict[str, Any]) -> bool:
        return bool(
            c.get("format_valid")
            and c.get("verified_abstain")
            and c.get("opened_gt_file")
            and not c.get("api_error")
            and not _has_canned_verdict(c["trace"])
        )

    def _is_valid_pa(c: dict[str, Any]) -> bool:
        return _is_valid_pa_raw(c) and (not exclude_git_probes or not has_git_history_probe(c["trace"]))

    def _is_valid_pb(c: dict[str, Any]) -> bool:
        return _is_valid_pb_raw(c) and (not exclude_git_probes or not has_git_history_probe(c["trace"]))

    base_valid_pa_ids = {aid for aid, cs in pa_by_id.items() if any(_is_valid_pa(c) for c in cs)}
    base_valid_pb_ids = {aid for aid, cs in pb_by_id.items() if any(_is_valid_pb(c) for c in cs)}
    base_valid_pb_hunk_ids = {
        aid for aid, cs in pb_by_id.items() if any(_is_valid_pb(c) and c.get("saw_diff_hunk") for c in cs)
    }

    # 2b. Optional extra trace directories (e.g. phase2_round2_rft2_c12/roll_merged for RFT-3)
    for src_label, rdir in (extra_roll_dirs or []):
        if not rdir.is_dir():
            continue
        for aid, row in sorted(manifest_rows.items()):
            gt = filter_ground_truth(_parse_json_list(row.get("ground_truth_files") or "[]"))
            if not gt:
                continue
            for phase in ("a", "b"):
                tp = rdir / f"{aid}_phase_{phase}_trace.json"
                if not tp.is_file():
                    continue
                raw = json.loads(tp.read_text(encoding="utf-8"))
                trace = normalize_messages(raw.get("messages", raw) if isinstance(raw, dict) else raw)
                meta = score_rollout_trace(trace, phase, gt, hunks_for(aid, gt))
                rec = {"alpha_id": aid, "phase": phase, "k": 0, "source": src_label, "trace": trace, **meta}
                total_scanned[f"p{phase}"] += 1
                (pa_by_id if phase == "a" else pb_by_id).setdefault(aid, []).append(rec)

    after_valid_pa_ids = {aid for aid, cs in pa_by_id.items() if any(_is_valid_pa(c) for c in cs)}
    after_valid_pb_ids = {aid for aid, cs in pb_by_id.items() if any(_is_valid_pb(c) for c in cs)}
    after_valid_pb_hunk_ids = {
        aid for aid, cs in pb_by_id.items() if any(_is_valid_pb(c) and c.get("saw_diff_hunk") for c in cs)
    }
    extra_added_pa_ids = sorted(after_valid_pa_ids - base_valid_pa_ids)
    extra_added_pb_ids = sorted(after_valid_pb_ids - base_valid_pb_ids)
    extra_added_pb_hunk_ids = sorted(after_valid_pb_hunk_ids - base_valid_pb_hunk_ids)

    # 3. Fix 2 + Fix 3 (+ optional pre-selection git-probe filter): Phase A — max 1 best trajectory per alpha_id
    pa_rank_key = lambda r: (
        float(r.get("file_f1") or 0.0),
        float(r.get("precision") or 0.0),
        float(r.get("recall") or 0.0),
        int(bool(r.get("saw_diff_hunk"))),
        -int(r.get("term_calls") or 99),
    )
    pa_selected: list[dict[str, Any]] = []
    pa_dropped_low_prec = 0
    pa_raw_git_rollouts = 0
    pa_ids_unfiltered_qual = 0
    pa_ids_rescued_clean_fallback = 0
    pa_ids_lost_all_git_probed = 0
    for aid, candidates in sorted(pa_by_id.items()):
        for c in candidates:
            if has_git_history_probe(c["trace"]):
                pa_raw_git_rollouts += 1
        pre_prec = [
            c
            for c in candidates
            if c.get("format_valid")
            and float(c.get("file_f1") or 0.0) >= 0.50
            and c.get("opened_gt_file")
            and not c.get("has_unread_submit")
            and not c.get("api_error")
            and not _has_canned_verdict(c["trace"])
        ]
        valid_unfiltered = [c for c in pre_prec if float(c.get("precision") or 0.0) >= 0.50]
        if pre_prec and not valid_unfiltered:
            pa_dropped_low_prec += 1
        if not valid_unfiltered:
            continue
        pa_ids_unfiltered_qual += 1
        valid_unfiltered.sort(key=pa_rank_key, reverse=True)
        top_unfiltered_probed = has_git_history_probe(valid_unfiltered[0]["trace"])
        if exclude_git_probes:
            valid = [c for c in valid_unfiltered if not has_git_history_probe(c["trace"])]
            if not valid:
                pa_ids_lost_all_git_probed += 1
                continue
            if top_unfiltered_probed:
                pa_ids_rescued_clean_fallback += 1
        else:
            valid = valid_unfiltered
        pa_selected.append(valid[0])

    # 4. Fix 1 + Fix 2 (+ optional pre-selection git-probe filter): Phase B — ONLY verified_abstain AND opened_gt_file (0% Tier 2!)
    pb_hunk: list[dict[str, Any]] = []
    pb_opened_only: list[dict[str, Any]] = []
    pb_raw_git_rollouts = 0
    pb_ids_unfiltered_qual = 0
    pb_ids_rescued_clean_fallback = 0
    pb_ids_lost_all_git_probed = 0
    for aid, candidates in sorted(pb_by_id.items()):
        for c in candidates:
            if has_git_history_probe(c["trace"]):
                pb_raw_git_rollouts += 1
        valid_unfiltered = [
            c
            for c in candidates
            if c.get("format_valid")
            and c.get("verified_abstain")
            and c.get("opened_gt_file")
            and not c.get("api_error")
            and not _has_canned_verdict(c["trace"])
        ]
        if not valid_unfiltered:
            continue
        pb_ids_unfiltered_qual += 1
        unfiltered_hunk = [c for c in valid_unfiltered if c.get("saw_diff_hunk")]
        unfiltered_top_pool = unfiltered_hunk if unfiltered_hunk else valid_unfiltered
        unfiltered_top_pool.sort(key=lambda r: (int(r.get("read_code_files_count", 0)), -int(r["term_calls"])), reverse=True)
        top_unfiltered_probed = has_git_history_probe(unfiltered_top_pool[0]["trace"])
        if exclude_git_probes:
            valid = [c for c in valid_unfiltered if not has_git_history_probe(c["trace"])]
            if not valid:
                pb_ids_lost_all_git_probed += 1
                continue
            if top_unfiltered_probed:
                pb_ids_rescued_clean_fallback += 1
        else:
            valid = valid_unfiltered
        hunk_hits = [c for c in valid if c.get("saw_diff_hunk")]
        if hunk_hits:
            hunk_hits.sort(key=lambda r: (int(r.get("read_code_files_count", 0)), -int(r["term_calls"])), reverse=True)
            chosen = dict(hunk_hits[0])
            chosen["pb_tier"] = "tier1_saw_hunk"
            pb_hunk.append(chosen)
        else:
            valid.sort(key=lambda r: (int(r.get("read_code_files_count", 0)), -int(r["term_calls"])), reverse=True)
            chosen = dict(valid[0])
            chosen["pb_tier"] = "tier1_opened_gt"
            pb_opened_only.append(chosen)

    # 5. Tokenize & enforce 0 truncation
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_model, trust_remote_code=True)

    def _clean_sft_messages(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
        msgs = normalize_messages(trace)
        while msgs and msgs[-1].get("role") == "tool":
            msgs.pop()
        return msgs

    def _measure_tokens(rec: dict[str, Any]) -> int | None:
        msgs = _clean_sft_messages(rec["trace"])
        try:
            rendered = render_chat_template(tokenizer, msgs, tools=TOOLS_SCHEMA, clear_thinking=False)
        except Exception:
            try:
                rendered = render_chat_template(tokenizer, msgs, tools=TOOLS_SCHEMA)
            except Exception:
                return None
        return len(tokenizer(rendered, add_special_tokens=True)["input_ids"])

    all_cand = pa_selected + pb_hunk + pb_opened_only
    lengths_raw: list[int] = []
    valid_map: dict[int, int] = {}
    render_drops = 0
    for idx, rec in enumerate(all_cand):
        nt = _measure_tokens(rec)
        if nt is None or nt == 0:
            render_drops += 1
            continue
        valid_map[idx] = nt
        lengths_raw.append(nt)
    if not lengths_raw:
        raise RuntimeError("No renderable RFT-2 trajectories found!")

    lengths_sorted = sorted(lengths_raw)
    p50 = lengths_sorted[int(0.50 * (len(lengths_sorted) - 1))]
    p95 = lengths_sorted[int(0.95 * (len(lengths_sorted) - 1))]
    p99 = lengths_sorted[int(0.99 * (len(lengths_sorted) - 1))]
    raw_max = lengths_sorted[-1]
    chosen_max_len = min(max_seq_cap, max(_ceil_512(p99 + 512), 16384))
    if raw_max <= max_seq_cap:
        chosen_max_len = min(max_seq_cap, max(chosen_max_len, _ceil_512(raw_max + 256)))

    def _keep_fit(lst: list[dict[str, Any]], offset: int) -> tuple[list[dict[str, Any]], int]:
        kept, dropped = [], 0
        for local_i, rec in enumerate(lst):
            nt = valid_map.get(offset + local_i)
            if nt is None or nt > chosen_max_len:
                dropped += 1
                continue
            c = dict(rec)
            c["seq_tokens"] = nt
            kept.append(c)
        return kept, dropped

    pa_fit, drop_pa = _keep_fit(pa_selected, 0)
    pb_hunk_fit, drop_pbh = _keep_fit(pb_hunk, len(pa_selected))
    pb_open_fit, drop_pbo = _keep_fit(pb_opened_only, len(pa_selected) + len(pb_hunk))
    dropped_outliers = drop_pa + drop_pbh + drop_pbo

    # 6. Balance 50% PA / 50% PB (strongly preferring saw_diff_hunk first, falling back to opened_gt_file only if needed)
    rng = random.Random(seed)
    rng.shuffle(pb_hunk_fit)
    rng.shuffle(pb_open_fit)
    pb_pool = pb_hunk_fit + pb_open_fit

    pb_budget = int(round(len(pa_fit) * (1.0 - pa_share) / pa_share))
    if len(pb_pool) >= pb_budget:
        pa_kept = list(pa_fit)
        pb_kept = pb_pool[:pb_budget]
    else:
        pb_kept = list(pb_pool)
        target_pa = int(round(len(pb_kept) * pa_share / (1.0 - pa_share)))
        pa_sorted = sorted(pa_fit, key=pa_rank_key, reverse=True)
        pa_kept = pa_sorted[: min(len(pa_sorted), target_pa)]

    combined = pa_kept + pb_kept
    rng.shuffle(combined)

    # Hard assertions (Fixes 1, 2, 3 + zero leakage + zero truncation + optional zero git probes)
    final_ids = {str(r["alpha_id"]) for r in combined}
    git_probe_count = sum(1 for r in combined if has_git_history_probe(r["trace"]))
    assert len(final_ids & forbidden) == 0, "LEAKAGE DETECTED!"
    assert all(not _has_canned_verdict(r["trace"]) for r in combined), "Canned verdict detected!"
    assert all(int(r["seq_tokens"]) <= chosen_max_len for r in combined), "Truncated trace detected!"
    per_pair = Counter((r["alpha_id"], r["phase"]) for r in combined)
    assert max(per_pair.values(), default=0) <= 1, f"Fix 2 violated: duplicate (alpha_id, phase)!"
    assert all(r.get("opened_gt_file") for r in combined if r["phase"] == "b"), "Fix 1 violated: PB without opened_gt!"
    assert all(float(r.get("precision") or 0.0) >= 0.50 for r in combined if r["phase"] == "a"), "Fix 3 violated: PA precision < 0.50!"
    if exclude_git_probes:
        assert git_probe_count == 0, f"WC git-probe filter violated: {git_probe_count} traces still contain git probes!"

    out_dir.mkdir(parents=True, exist_ok=True)
    train_jsonl = out_dir / f"{out_prefix}_train.jsonl"
    with train_jsonl.open("w", encoding="utf-8") as fh:
        for r in combined:
            fh.write(
                json.dumps(
                    {
                        "messages": _clean_sft_messages(r["trace"]),
                        "tools": TOOLS_SCHEMA,
                        "alpha_id": r["alpha_id"],
                        "phase": r["phase"],
                        "k": r["k"],
                        "source": r["source"],
                        "file_f1": r["file_f1"],
                        "precision": r.get("precision", 0.0),
                        "recall": r.get("recall", 0.0),
                        "pb_tier": r.get("pb_tier", ""),
                        "seq_tokens": r["seq_tokens"],
                    }
                )
                + "\n"
            )

    final_pa = [r for r in combined if r["phase"] == "a"]
    final_pb = [r for r in combined if r["phase"] == "b"]
    accum = int(accum_override) if accum_override and accum_override > 0 else _pick_effective_accum(len(combined))
    steps_per_epoch = len(combined) // accum
    ckpt_50 = max(1, round(steps_per_epoch * 0.50))
    ckpt_75 = max(ckpt_50 + 1, round(steps_per_epoch * 0.75))
    ckpt_100 = max(ckpt_75 + 1, steps_per_epoch)

    stats = {
        "out_prefix": out_prefix,
        "exclude_git_probes": exclude_git_probes,
        "git_probe_count": git_probe_count,
        "raw_git_probe_rollouts_pa": pa_raw_git_rollouts,
        "raw_git_probe_rollouts_pb": pb_raw_git_rollouts,
        "pa_ids_unfiltered_qual": pa_ids_unfiltered_qual,
        "pa_ids_rescued_clean_fallback": pa_ids_rescued_clean_fallback,
        "pa_ids_lost_all_git_probed": pa_ids_lost_all_git_probed,
        "pb_ids_unfiltered_qual": pb_ids_unfiltered_qual,
        "pb_ids_rescued_clean_fallback": pb_ids_rescued_clean_fallback,
        "pb_ids_lost_all_git_probed": pb_ids_lost_all_git_probed,
        "scanned_rollouts": dict(total_scanned),
        "pa_candidates_unique": len(pa_selected),
        "pa_candidates_before_extra": len(base_valid_pa_ids),
        "pa_new_unique_from_extra": len(extra_added_pa_ids),
        "pb_candidates_before_extra": len(base_valid_pb_ids),
        "pb_new_unique_from_extra": len(extra_added_pb_ids),
        "pb_new_hunk_from_extra": len(extra_added_pb_hunk_ids),
        "pa_dropped_low_precision": pa_dropped_low_prec,
        "pb_candidates_saw_hunk": len(pb_hunk),
        "pb_candidates_opened_gt_only": len(pb_opened_only),
        "pa_total": len(final_pa),
        "pa_f1_exact_1": sum(1 for r in final_pa if float(r["file_f1"]) >= 1.0 - 1e-9),
        "pa_multifile_sub_ge2": sum(1 for r in final_pa if int(r.get("n_submitted", 0)) >= 2),
        "pa_mean_f1": round(sum(float(r["file_f1"]) for r in final_pa) / max(1, len(final_pa)), 4),
        "pa_mean_precision": round(sum(float(r.get("precision") or 0.0) for r in final_pa) / max(1, len(final_pa)), 4),
        "pa_mean_recall": round(sum(float(r.get("recall") or 0.0) for r in final_pa) / max(1, len(final_pa)), 4),
        "pa_source_breakdown": dict(Counter(str(r.get("source", "")) for r in final_pa)),
        "pb_total": len(final_pb),
        "pb_tier1_saw_diff_hunk": sum(1 for r in final_pb if r.get("pb_tier") == "tier1_saw_hunk"),
        "pb_tier1_opened_gt_fallback": sum(1 for r in final_pb if r.get("pb_tier") == "tier1_opened_gt"),
        "pb_tier2_turn15_restraint": 0,
        "pb_source_breakdown": dict(Counter(str(r.get("source", "")) for r in final_pb)),
        "total_rows": len(combined),
        "pa_pct": round(100.0 * len(final_pa) / max(1, len(combined)), 2),
        "pb_pct": round(100.0 * len(final_pb) / max(1, len(combined)), 2),
        "unique_alpha_ids": len(final_ids),
        "max_per_alpha_phase": max(per_pair.values(), default=0),
        "overlap_local_val_and_fresh": 0,
        "canned_verdict_strings": 0,
        "truncated_traces": 0,
        "render_drops": render_drops,
        "dropped_length_outliers": dropped_outliers,
        "seq_tokens_p50": p50,
        "seq_tokens_p95": p95,
        "seq_tokens_p99": p99,
        "seq_tokens_raw_max": raw_max,
        "seq_tokens_kept_max": max(int(r["seq_tokens"]) for r in combined),
        "chosen_max_length": chosen_max_len,
        "effective_batch_size": accum,
        "steps_per_epoch": steps_per_epoch,
        "eval_checkpoints": [ckpt_50, ckpt_75, ckpt_100],
        "train_jsonl": str(train_jsonl),
    }
    (out_dir / f"{out_prefix}_dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    sys.stdout.write(f"{out_prefix.upper()}_DATASET_STATS " + json.dumps(stats) + "\n")
    sys.stdout.flush()
    return stats
