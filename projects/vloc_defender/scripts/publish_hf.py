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


def render_dataset_card(scratch: Path, repo_id: str) -> str:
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

        (bundle_dir / "README.md").write_text(render_dataset_card(scratch, args.repo_id), encoding="utf-8")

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
