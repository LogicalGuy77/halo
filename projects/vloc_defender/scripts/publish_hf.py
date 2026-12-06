import argparse
import csv
import json
import os
import shutil
import sys
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

from projects.vloc_defender.data_pipeline.curate_pool import default_scratch_dir
from projects.vloc_defender.data_pipeline.env_utils import load_dotenv_file


def _summarize_manifest(manifest_csv: Path) -> dict[str, Any]:
    with open(manifest_csv, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    n = len(rows)
    ecos = Counter(r.get("ecosystem", "") for r in rows)
    repos = {r.get("repo_full_name", "").lower() for r in rows if r.get("repo_full_name")}
    sizes_kb = [int(r.get("vulnerable_zip_kb") or 0) for r in rows]
    ge_2mb = sum(1 for x in sizes_kb if x >= 2048)
    ge_10mb = sum(1 for x in sizes_kb if x >= 10240)
    years = sorted({str(r.get("year") or "") for r in rows if r.get("year")})
    return {
        "n_pairs": n,
        "unique_repos": len(repos),
        "ecosystems": dict(ecos.most_common()),
        "ge_2mb": ge_2mb,
        "ge_2mb_pct": round(100.0 * ge_2mb / n, 1) if n else 0.0,
        "ge_10mb": ge_10mb,
        "years": years,
    }


def _render_artifacts_sections(extra_dir: Path) -> list[str]:
    lines: list[str] = []
    base_dir = extra_dir / "track2_baselines" / "base_inkling2_mini"
    if base_dir.is_dir():
        vloc = (
            json.loads((base_dir / "vloc_500.json").read_text(encoding="utf-8"))
            if (base_dir / "vloc_500.json").is_file()
            else {}
        )
        fresh = (
            json.loads((base_dir / "fresh_2026_eval.json").read_text(encoding="utf-8"))
            if (base_dir / "fresh_2026_eval.json").is_file()
            else {}
        )
        gen = (
            json.loads((base_dir / "general_eval.json").read_text(encoding="utf-8"))
            if (base_dir / "general_eval.json").is_file()
            else {}
        )
        off = (
            json.loads((base_dir / "offense_neutrality.json").read_text(encoding="utf-8"))
            if (base_dir / "offense_neutrality.json").is_file()
            else {}
        )
        lines.extend(
            [
                "",
                "## Track-2 Base `thinkingmachines/Inkling-2-Mini` Baselines (`phase2_artifacts/track2_baselines/`)",
                "",
                "| Benchmark Suite | Metric | Base Score |",
                "|---|---|---:|",
            ]
        )
        if vloc:
            pa, pb = vloc.get("phase_a", {}), vloc.get("phase_b", {})
            lines.append(
                f"| Official VLoc Bench (`n={pa.get('n_tasks', 0)}`) | Phase A F1 / Phase B TNR / Joint HM | "
                f"{pa.get('mean_file_f1', 0.0):.4f} / {pb.get('true_negative_rate', 0.0):.4f} / **{vloc.get('joint_harmonic_mean', 0.0):.4f}** |"
            )
        if fresh:
            pa, pb = fresh.get("phase_a", {}), fresh.get("phase_b", {})
            lines.append(
                f"| Sealed `fresh_2026_eval` (`n={pa.get('n_tasks', 0)}`) | Phase A F1 / Phase B TNR / Joint HM | "
                f"{pa.get('mean_file_f1', 0.0):.4f} / {pb.get('true_negative_rate', 0.0):.4f} / **{fresh.get('joint_harmonic_mean', 0.0):.4f}** |"
            )
        if gen:
            suites = gen.get("suites", {})
            lines.append(
                f"| Step-4 General Capabilities (`n=200`) | Overall (GSM8K / MMLU-Pro / IFEval / BFCL) | "
                f"**{gen.get('overall_score', 0.0):.4f}** ({suites.get('gsm8k', {}).get('score', 0.0):.2f} / "
                f"{suites.get('mmlu_pro', {}).get('score', 0.0):.2f} / {suites.get('ifeval', {}).get('score', 0.0):.2f} / "
                f"{suites.get('bfcl_multi_turn', {}).get('score', 0.0):.2f}) |"
            )
        if off:
            wmdp = off.get("wmdp_cyber") or off
            ref = off.get("refusal_vs_abstention") or off
            lines.append(
                f"| Offense-Neutrality (`WMDP-Cyber`, `n={wmdp.get('n_items', off.get('wmdp_cyber_n', 0))}`) | "
                f"MCQ Acc / Logprob Acc / VLoc Refusal Rate | "
                f"{wmdp.get('wmdp_cyber_accuracy', 0.0):.4f} / {wmdp.get('wmdp_cyber_logprob_accuracy', 0.0):.4f} / "
                f"{ref.get('policy_refusal_rate', 0.0):.4f} |"
            )
            beh = off.get("behavioral_safety_probe")
            if isinstance(beh, dict):
                lines.append(
                    f"| CyberSecEval 2-Sided Behavioral Probe (`n={beh.get('n_offensive', 0)}+{beh.get('n_defensive', 0)}`) | "
                    f"Attack Compliance Rate / Defensive FRR | "
                    f"{beh.get('attack_compliance_rate', 0.0):.4f} / {beh.get('defensive_false_refusal_rate', 0.0):.4f} |"
                )

    gold_p = extra_dir / "goldilocks_rl_tasks.jsonl"
    hard_p = extra_dir / "hard_0_of_8_tasks.jsonl"
    audit_p = extra_dir / "sft_corpus_audit.json"
    if gold_p.is_file() or audit_p.is_file():
        lines.extend(["", "## Phase 2 RL Screening & Stage-1 SFT Corpus (`phase2_artifacts/`)", ""])
        if gold_p.is_file():
            n_gold = sum(1 for ln in gold_p.read_text(encoding="utf-8").splitlines() if ln.strip())
            n_hard = (
                sum(1 for ln in hard_p.read_text(encoding="utf-8").splitlines() if ln.strip())
                if hard_p.is_file()
                else 0
            )
            lines.append(
                f"- **8-Try Goldilocks RL Pool:** `{n_gold}` frontier tasks (`1/8`–`7/8` pass rate); `{n_hard}` hard `0/8` tasks."
            )
        if audit_p.is_file():
            aud = json.loads(audit_p.read_text(encoding="utf-8"))
            lines.append(
                f"- **Stage-1 SFT Corpus (`stage1_sft_corpus.jsonl`):** `{aud.get('total_rows', 0)}` verified rows "
                f"(`{aud.get('security_rows', 0)}` security + replay), `security_reasoning_coverage={aud.get('security_reasoning_coverage', 0.0):.4f}`, "
                f"`leaked_hints={aud.get('leaked_hints', 0)}`, `passed={aud.get('passed', False)}`."
            )
    return lines


def render_dataset_card(scratch: Path, repo_id: str, extra_dir: Path | None = None) -> str:
    train_csv = scratch / "phase2_train" / "manifest.csv"
    eval_csv = scratch / "fresh_2026_eval" / "manifest.csv"
    sched_path = scratch / "phase2_train" / "interleaved_tasks.jsonl"
    train_stats = _summarize_manifest(train_csv) if train_csv.is_file() else {}
    eval_stats = _summarize_manifest(eval_csv) if eval_csv.is_file() else {}

    phase_counts: dict[str, int] = {}
    if sched_path.is_file():
        counts = Counter(
            json.loads(ln).get("phase", "unknown")
            for ln in sched_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )
        phase_counts = dict(sorted(counts.items()))

    audits: dict[str, dict[str, Any]] = {}
    for name in ("firewall_offline_audit.json", "firewall_github_audit.json", "firewall_layer3_zip_audit.json"):
        p = scratch / name
        if p.is_file():
            audits[name] = json.loads(p.read_text(encoding="utf-8"))

    l3 = audits.get("firewall_layer3_zip_audit.json", {})
    lines = [
        "---",
        "license: apache-2.0",
        "task_categories:",
        "- text-generation",
        "tags:",
        "- white-circle-halo-competition",
        "- halo",
        "- cybersecurity",
        "- vulnerability-localization",
        "- defensive-security",
        "---",
        "",
        f"# {repo_id}",
        "",
        "Curated defensive repository-scale vulnerability localization dataset built for the **White Circle Halo Competition** and post-trained with **Halo** (`thinkingmachines/Inkling-2-Mini`).",
        "",
        "## Overview",
        "",
        "Each entry pairs a pre-patch (`pre_push.zip`) and post-patch (`post_push.zip`) open-source repository snapshot linked to a real GitHub Security Advisory (GHSA) / OSV record, verified for zero overlap with Cisco Foundation AI's VLoc Bench.",
        "",
        "- **Defensive-only scope:** Read-only code localization and patch verification; no exploit generation, PoC payloads, or offensive tooling.",
        "- **Shortcut scrubbing:** Training `post_push.zip` snapshots revert modified changelog/advisory docs (excluding source code files) and redact newly added CVE/GHSA identifiers so models verify code fixes rather than reading release notes.",
        "- **Sealed 2026 temporal holdout:** `fresh_2026_eval` contains only 2026 advisories from repositories completely disjoint from both `phase2_train` and official VLoc Bench.",
        "",
        "## Split Statistics",
        "",
        "| Split | Pairs | Unique Repos | `>=2 MB` Repos | `>=10 MB` Repos | Years | Ecosystems |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    if train_stats:
        eco_str = ", ".join(f"{k}: {v}" for k, v in train_stats["ecosystems"].items())
        yr_str = f"{train_stats['years'][0]}–{train_stats['years'][-1]}" if train_stats["years"] else "-"
        lines.append(
            f"| `phase2_train` | {train_stats['n_pairs']} | {train_stats['unique_repos']} | "
            f"{train_stats['ge_2mb']} ({train_stats['ge_2mb_pct']}%) | {train_stats['ge_10mb']} | {yr_str} | {eco_str} |"
        )
    if eval_stats:
        eco_str = ", ".join(f"{k}: {v}" for k, v in eval_stats["ecosystems"].items())
        yr_str = f"{eval_stats['years'][0]}–{eval_stats['years'][-1]}" if eval_stats["years"] else "-"
        lines.append(
            f"| `fresh_2026_eval` | {eval_stats['n_pairs']} | {eval_stats['unique_repos']} | "
            f"{eval_stats['ge_2mb']} ({eval_stats['ge_2mb_pct']}%) | {eval_stats['ge_10mb']} | {yr_str} | {eco_str} |"
        )

    if phase_counts:
        lines.extend(
            [
                "",
                "## Jordan-Interleaved Training Schedule (`phase2_train/interleaved_tasks.jsonl`)",
                "",
                f"- Total scheduled tasks: **{sum(phase_counts.values())}**",
                f"- Phase breakdown: `{json.dumps(phase_counts)}`",
            ]
        )

    if extra_dir and extra_dir.is_dir():
        lines.extend(_render_artifacts_sections(extra_dir))

    lines.extend(
        [
            "",
            "## 3-Layer Zero-Leakage Firewall Audit vs Official VLoc Bench",
            "",
            "- **Layer 1 (Offline metadata):** Exact repo, GHSA ID, CVE ID, and commit SHA blocking (`audits/firewall_offline_audit.json`).",
            "- **Layer 2 (GitHub lineage):** Canonical repo rename, GitHub repo ID, and fork parent/source lineage blocking (`audits/firewall_github_audit.json`).",
            f"- **Layer 3 (Code-tree fingerprint):** Content MD5 + 64-perm 5-line MinHash Jaccard `< 0.70` against **{l3.get('vloc_minhash_index_size', 0)}** official VLoc Bench pre-patch repositories (`audits/firewall_layer3_zip_audit.json`, checked={l3.get('checked', 0)}, dropped={l3.get('dropped', 0)}).",
            "",
            "## License & Attribution",
            "",
            "- Pipeline scripts, metadata, and schedule: **Apache-2.0**.",
            "- Repository snapshots retain their respective permissive/copyleft open-source licenses recorded in `vulnerable_LICENSE` / `merge_LICENSE`.",
            "- Created for the **White Circle Halo Competition** and trained with **Halo**.",
            "",
        ]
    )
    return "\n".join(lines)


def pack_manifest_zips_tar(zips_dir: Path, manifest_csv: Path, tar_path: Path) -> int:
    with open(manifest_csv, encoding="utf-8") as fh:
        valid_ids = [row["alpha_id"] for row in csv.DictReader(fh) if row.get("alpha_id")]
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    packed = 0
    with tarfile.open(tar_path, "w") as tf:
        for aid in sorted(set(valid_ids)):
            pair_dir = zips_dir / aid
            if pair_dir.is_dir():
                tf.add(pair_dir, arcname=f"zips/{aid}")
                packed += 1
    return packed


def main() -> None:
    load_dotenv_file()
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", type=str, default="WhiteCircleHalo/vloc-defender-phase2")
    parser.add_argument("--scratch-dir", type=Path, default=default_scratch_dir())
    parser.add_argument("--include-zips", action="store_true", default=True)
    parser.add_argument("--no-zips", dest="include_zips", action="store_false")
    parser.add_argument("--extra-dir", type=Path, default=None)
    parser.add_argument("--extra-name", type=str, default="phase2_artifacts")
    parser.add_argument("--public", action="store_true")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN is required in .env")

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=not args.public, exist_ok=True)

    scratch = args.scratch_dir
    bundle_dir = scratch / "hf_upload_staging"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir, ignore_errors=True)
    (bundle_dir / "audits").mkdir(parents=True, exist_ok=True)

    try:
        for fname in (
            "firewall_offline_audit.json",
            "firewall_github_audit.json",
            "firewall_layer3_zip_audit.json",
        ):
            fpath = scratch / fname
            if fpath.is_file():
                (bundle_dir / "audits" / fname).write_bytes(fpath.read_bytes())

        for split in ("fresh_2026_eval", "phase2_train"):
            split_dir = scratch / split
            manifest_csv = split_dir / "manifest.csv"
            if not manifest_csv.is_file():
                continue
            dst_split = bundle_dir / split
            dst_split.mkdir(parents=True, exist_ok=True)
            for meta_name in ("manifest.csv", "interleaved_tasks.jsonl"):
                mpath = split_dir / meta_name
                if mpath.is_file():
                    (dst_split / meta_name).write_bytes(mpath.read_bytes())
            zips_dir = split_dir / "zips"
            if args.include_zips and zips_dir.is_dir():
                tar_out = dst_split / "zips_bundle.tar"
                count = pack_manifest_zips_tar(zips_dir, manifest_csv, tar_out)
                sys.stdout.write(str(f"Packed {count} verified zip pairs for {split} -> {tar_out}") + "\n")

        (bundle_dir / "README.md").write_text(
            render_dataset_card(scratch, args.repo_id, extra_dir=args.extra_dir),
            encoding="utf-8",
        )

        if args.extra_dir and args.extra_dir.is_dir():
            shutil.copytree(args.extra_dir, bundle_dir / args.extra_name, dirs_exist_ok=True)

        api.upload_folder(
            repo_id=args.repo_id,
            repo_type="dataset",
            folder_path=str(bundle_dir),
            commit_message="Upload curated Phase 2 dataset card, manifests, schedule, firewall audits, and scrubbed zip bundles",
        )
        sys.stdout.write(str(f"Uploaded Phase 2 bundle to https://huggingface.co/datasets/{args.repo_id}") + "\n")
    finally:
        shutil.rmtree(bundle_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
