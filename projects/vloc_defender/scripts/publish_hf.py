import argparse
import csv
import os
import shutil
import sys
import tarfile
from pathlib import Path

from huggingface_hub import HfApi

from projects.vloc_defender.data_pipeline.curate_pool import default_scratch_dir
from projects.vloc_defender.data_pipeline.env_utils import load_dotenv_file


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

        api.upload_folder(
            repo_id=args.repo_id,
            repo_type="dataset",
            folder_path=str(bundle_dir),
            commit_message="Upload curated Phase 2 manifests, Jordan-interleaved schedule, firewall audits, and scrubbed zip bundles",
        )
        sys.stdout.write(str(f"Uploaded Phase 2 bundle to https://huggingface.co/datasets/{args.repo_id}") + "\n")
    finally:
        shutil.rmtree(bundle_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
