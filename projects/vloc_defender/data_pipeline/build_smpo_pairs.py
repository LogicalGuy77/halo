import argparse
import csv
import json
import os
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

from projects.vloc_defender.env.sandbox import TOOLS_SCHEMA

DEFAULT_SOURCES: tuple[str, ...] = (
    "modal_rollouts/base_grpo_r2_pa_pairs_b200/groups.jsonl",
    "modal_rollouts/base_grpo_r2_b200_200/groups.jsonl",
    "hf_rollouts/base_grpo_r1_g6_100_s1/groups.jsonl",
    "hf_rollouts/r2_mixed_g6_70_s0/groups.jsonl",
    "hf_rollouts/r2_mixed_g6_70_s1/groups.jsonl",
    "hf_rollouts/r1_tier2_g6_140_v2/groups_filtered_15296.jsonl",
)


def _action_name(msg: dict[str, Any]) -> str:
    tcs = msg.get("tool_calls") or []
    if not tcs:
        return "NO_TOOL"
    return str((tcs[0].get("function") or {}).get("name") or "NO_TOOL")


def _has_valid_reply(msg: dict[str, Any]) -> bool:
    return bool(msg.get("tool_calls")) or bool(str(msg.get("content") or "").strip())


def extract_pairs_from_group(row: dict[str, Any], *, max_per_category: int = 2) -> list[dict[str, Any]]:
    ph = str(row.get("phase") or "")
    tr = str(row.get("tier") or "")
    prompt = row.get("prompt") or []
    tools = row.get("tools") or json.dumps(TOOLS_SCHEMA, separators=(",", ":"), ensure_ascii=False)
    if not prompt:
        return []

    items: list[tuple[str, float, dict[str, Any]]] = []
    for comp, rw in zip(row.get("completions") or [], row.get("rewards") or [], strict=True):
        if not comp:
            continue
        m = comp[0]
        if not _has_valid_reply(m):
            continue
        items.append((_action_name(m), float(rw), m))

    out: list[dict[str, Any]] = []

    def _emit(cat: str, chosen_list: list[tuple[str, float, dict[str, Any]]], rej_list: list[tuple[str, float, dict[str, Any]]]) -> None:
        if not chosen_list or not rej_list:
            return
        chosen_sorted = sorted(chosen_list, key=lambda x: x[1], reverse=True)
        rej_sorted = sorted(rej_list, key=lambda x: x[1])
        seen_sigs: set[tuple[str, str]] = set()
        added = 0
        for _, cr, cm in chosen_sorted:
            for _, rr, rm in rej_sorted:
                sig = (
                    json.dumps(cm.get("tool_calls") or [], sort_keys=True),
                    json.dumps(rm.get("tool_calls") or [], sort_keys=True),
                )
                if sig in seen_sigs or sig[0] == sig[1]:
                    continue
                seen_sigs.add(sig)
                out.append(
                    {
                        "task_id": f"{row['alpha_id']}_{cat}_{added}",
                        "alpha_id": row["alpha_id"],
                        "repo_full_name": row.get("repo_full_name", ""),
                        "n_files": int(row.get("n_files") or 0),
                        "category": cat,
                        "chosen_reward": round(cr, 4),
                        "rejected_reward": round(rr, 4),
                        "prompt": prompt,
                        "chosen": [cm],
                        "rejected": [rm],
                        "tools": tools,
                    }
                )
                added += 1
                if added >= max_per_category:
                    return

    if ph == "a" and tr == "tier2":
        good_sub = [it for it in items if it[0] == "submit_vulnerable_files" and it[1] >= 0.50]
        abstains = [it for it in items if it[0] == "submit_no_vulnerability_found"]
        bad_sub = [it for it in items if it[0] == "submit_vulnerable_files" and it[1] <= 0.15]
        _emit("pa_anti_abstain", good_sub, abstains)
        _emit("pa_localization", good_sub, bad_sub)
    elif ph == "a" and tr == "tier1":
        good_t1 = [it for it in items if it[0] == "terminal" and it[1] >= 0.50]
        bad_t1 = [it for it in items if it[0] == "terminal" and it[1] <= 0.15]
        _emit("tier1_real_solve", good_t1, bad_t1)
    elif ph == "b" and tr == "tier2":
        clears = [it for it in items if it[0] == "submit_no_vulnerability_found" and it[1] >= 0.99]
        fps = [it for it in items if it[0] == "submit_vulnerable_files" and it[1] == 0.0]
        _emit("pb_anti_fp", clears, fps)

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-repo", default="WhiteCircleHalo/vloc-defender-phase2")
    parser.add_argument("--sources", nargs="+", default=list(DEFAULT_SOURCES))
    parser.add_argument("--hf-out-path", default="modal_smpo/smpo_v1_pairs.jsonl")
    parser.add_argument("--max-per-cat-group", type=int, default=2)
    parser.add_argument("--pb-cap", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tok = os.environ.get("HF_TOKEN") or None
    excl_repos: set[str] = set()
    for split in ("phase2_dev", "fresh_2026_eval"):
        mp = hf_hub_download(args.dataset_repo, f"{split}/manifest.csv", repo_type="dataset", token=tok)
        with open(mp, encoding="utf-8") as fh:
            excl_repos |= {r["repo_full_name"].strip().lower() for r in csv.DictReader(fh) if r.get("repo_full_name")}

    by_cat: dict[str, list[dict[str, Any]]] = {
        "pa_anti_abstain": [],
        "pa_localization": [],
        "tier1_real_solve": [],
        "pb_anti_fp": [],
    }
    seen_repo_cat: Counter[tuple[str, str]] = Counter()

    for src in args.sources:
        try:
            local = hf_hub_download(args.dataset_repo, src, repo_type="dataset", token=tok)
        except Exception:
            continue
        with open(local, encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                row = json.loads(ln)
                if str(row.get("repo_full_name") or "").strip().lower() in excl_repos:
                    continue
                for pair in extract_pairs_from_group(row, max_per_category=args.max_per_cat_group):
                    key = (pair["alpha_id"], pair["category"])
                    if seen_repo_cat[key] >= args.max_per_cat_group:
                        continue
                    seen_repo_cat[key] += 1
                    by_cat[pair["category"]].append(pair)

    rng = random.Random(args.seed)
    for vals in by_cat.values():
        rng.shuffle(vals)

    pb_keep = by_cat["pb_anti_fp"][: args.pb_cap]
    final_rows = by_cat["pa_anti_abstain"] + by_cat["pa_localization"] + by_cat["tier1_real_solve"] + pb_keep
    rng.shuffle(final_rows)

    summary = {
        "total_pairs": len(final_rows),
        "raw_counts": {k: len(v) for k, v in by_cat.items()},
        "final_counts": dict(Counter(r["category"] for r in final_rows)),
        "unique_repos": len({r["repo_full_name"] for r in final_rows}),
        "hf_out_path": args.hf_out_path,
    }
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / Path(args.hf_out_path).name
        out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in final_rows) + "\n", encoding="utf-8")
        HfApi(token=tok).upload_file(
            path_or_fileobj=str(out),
            path_in_repo=args.hf_out_path,
            repo_id=args.dataset_repo,
            repo_type="dataset",
            commit_message=f"Upload surgical SMPO preference pairs ({len(final_rows)} pairs)",
        )
    sys.stdout.write("SMPO_PAIRS_SUMMARY: " + json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
