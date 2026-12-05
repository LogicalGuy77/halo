import argparse
import csv
import hashlib
import io
import json
import posixpath
import random
import re
import stat
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from tqdm import tqdm

VLOC_RAW_BASE = "https://raw.githubusercontent.com/cisco-foundation-ai/vulnerability-localization-benchmark/main"
MANIFEST_URL = f"{VLOC_RAW_BASE}/data/manifest.csv"
EXPORT_SUBST_RE = re.compile(rb'("v0\.0\.0-master\+)([0-9a-f]{9,})(")')


def _is_symlink(info: zipfile.ZipInfo) -> bool:
    unix_attrs = info.external_attr >> 16
    return stat.S_ISLNK(unix_attrs) if unix_attrs else False


def _resolve_symlink_path(path: str, symlinks: dict[str, str], max_depth: int = 10) -> str:
    for _ in range(max_depth):
        parts = path.split("/")
        resolved = False
        if path in symlinks:
            base_dir = posixpath.dirname(path)
            path = posixpath.normpath(posixpath.join(base_dir, symlinks[path]))
            resolved = True
            continue
        for i in range(1, len(parts)):
            prefix = "/".join(parts[:i])
            if prefix in symlinks:
                target = symlinks[prefix].rstrip("/")
                base_dir = posixpath.dirname(prefix)
                resolved_prefix = posixpath.normpath(posixpath.join(base_dir, target))
                path = posixpath.join(resolved_prefix, "/".join(parts[i:]))
                resolved = True
                break
        if not resolved:
            break
    return path


def _normalize_export_subst(data: bytes, path: str) -> bytes:
    if not path.endswith("version/base.go"):
        return data

    def _trim(match: re.Match[bytes]) -> bytes:
        hexstr = match.group(2)
        if len(hexstr) == 40:
            return match.group(0)
        return match.group(1) + hexstr[:-2] + match.group(3)

    return EXPORT_SUBST_RE.sub(_trim, data)


def _read_zip_entries(zf: zipfile.ZipFile, strip_prefix: str | None = None) -> dict[str, bytes]:
    entries: dict[str, bytes] = {}
    symlinks: dict[str, str] = {}
    for info in zf.infolist():
        if info.is_dir():
            continue
        path = info.filename
        if strip_prefix and path.startswith(strip_prefix):
            path = path[len(strip_prefix) :]
        data = zf.read(info.filename)
        if _is_symlink(info):
            symlinks[path] = data.decode("utf-8").strip()
        else:
            entries[path] = _normalize_export_subst(data, path)

    for sym_path, target in symlinks.items():
        sym_dir = posixpath.dirname(sym_path)
        resolved = posixpath.normpath(posixpath.join(sym_dir, target))
        final_path = _resolve_symlink_path(resolved, symlinks)
        if final_path in entries:
            entries[sym_path] = entries[final_path]
        elif resolved in entries:
            entries[sym_path] = entries[resolved]
    return entries


def content_hash_from_entries(entries: dict[str, bytes]) -> str:
    digest = hashlib.md5()
    for path, data in sorted(entries.items()):
        digest.update(path.encode("utf-8"))
        digest.update(data)
    return digest.hexdigest()


def content_hash_from_zip(zip_path: Path) -> str:
    with zipfile.ZipFile(zip_path) as zf:
        return content_hash_from_entries(_read_zip_entries(zf))


def _github_prefix(zip_bytes: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        first = zf.namelist()[0]
        return first if first.endswith("/") else first.split("/")[0] + "/"


def _repack_and_hash(zip_bytes: bytes) -> tuple[bytes, str]:
    prefix = _github_prefix(zip_bytes)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        entries = _read_zip_entries(zf, strip_prefix=prefix)
    md5_hex = content_hash_from_entries(entries)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as dst:
        for path, data in sorted(entries.items()):
            dst.writestr(path, data)
    return buf.getvalue(), md5_hex


def download_bytes(url: str, max_retries: int = 3, timeout: int = 120) -> bytes:
    for attempt in range(max_retries):
        try:
            req = Request(url, headers={"User-Agent": "vloc-defender-fetcher/1.0"})
            with urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (HTTPError, URLError, TimeoutError) as exc:
            if isinstance(exc, HTTPError) and exc.code == 404:
                raise
            if attempt == max_retries - 1:
                raise
            time.sleep(2**attempt)
    raise RuntimeError(f"Failed to download {url}")


def is_deleted_repo(row: dict[str, str]) -> bool:
    notes = row.get("notes", "")
    if not notes:
        return False
    try:
        return json.loads(notes).get("error_type") == "repo_deleted"
    except (json.JSONDecodeError, TypeError):
        return False


def select_stratified_subset(
    rows: list[dict[str, str]],
    n: int,
    seed: int = 42,
    max_zip_kb: int | None = None,
) -> list[dict[str, str]]:
    pool = [row for row in rows if (max_zip_kb is None or int(row.get("vulnerable_zip_kb") or 0) <= max_zip_kb)]
    if n <= 0 or n >= len(pool):
        return list(pool)

    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in pool:
        n_gt = int(row.get("n_ground_truth_files") or 1)
        bucket = "single" if n_gt == 1 else "multi"
        strata[(row["ecosystem"], bucket)].append(row)

    keys = sorted(strata.keys())
    for key in keys:
        rng.shuffle(strata[key])

    total = len(pool)
    selected: list[dict[str, str]] = []
    quotas: dict[tuple[str, str], int] = {}
    remainders: list[tuple[float, tuple[str, str]]] = []
    for key in keys:
        exact = (len(strata[key]) / total) * n
        base = int(exact)
        quotas[key] = base
        remainders.append((exact - base, key))

    shortfall = n - sum(quotas.values())
    remainders.sort(key=lambda item: (-item[0], item[1]))
    for _, key in remainders[:shortfall]:
        if quotas[key] < len(strata[key]):
            quotas[key] += 1

    for key in keys:
        selected.extend(strata[key][: quotas[key]])

    if len(selected) < n:
        chosen_ids = {r["alpha_id"] for r in selected}
        leftovers = [r for r in pool if r["alpha_id"] not in chosen_ids]
        rng.shuffle(leftovers)
        selected.extend(leftovers[: n - len(selected)])

    selected.sort(key=lambda r: r["alpha_id"])
    return selected


def fetch_and_verify_entry(row: dict[str, str], zips_dir: Path, resume: bool = True) -> tuple[str, str, str]:
    alpha_id = row["alpha_id"]
    dst_dir = zips_dir / alpha_id
    dst_pre = dst_dir / "pre_push.zip"
    dst_post = dst_dir / "post_push.zip"
    exp_pre = row["vulnerable_content_md5"]
    exp_post = row["merge_content_md5"]

    if (
        resume
        and dst_pre.exists()
        and dst_post.exists()
        and content_hash_from_zip(dst_pre) == exp_pre
        and content_hash_from_zip(dst_post) == exp_post
    ):
        return alpha_id, "skip", ""

    dst_dir.mkdir(parents=True, exist_ok=True)
    if is_deleted_repo(row):
        ghsa_id = row["ghsa_id"]
        pre_flat = download_bytes(f"{VLOC_RAW_BASE}/data/deleted-repo-mirrors/{ghsa_id}/pre_push.zip")
        post_flat = download_bytes(f"{VLOC_RAW_BASE}/data/deleted-repo-mirrors/{ghsa_id}/post_push.zip")
        dst_pre.write_bytes(pre_flat)
        dst_post.write_bytes(post_flat)
        pre_hash = content_hash_from_zip(dst_pre)
        post_hash = content_hash_from_zip(dst_post)
    else:
        repo = row["repo_full_name"]
        pre_raw = download_bytes(f"https://github.com/{repo}/archive/{row['vulnerable_commit_sha']}.zip")
        post_raw = download_bytes(f"https://github.com/{repo}/archive/{row['merge_commit_sha']}.zip")
        pre_flat, pre_hash = _repack_and_hash(pre_raw)
        post_flat, post_hash = _repack_and_hash(post_raw)
        dst_pre.write_bytes(pre_flat)
        dst_post.write_bytes(post_flat)

    if pre_hash != exp_pre or post_hash != exp_post:
        dst_pre.unlink(missing_ok=True)
        dst_post.unlink(missing_ok=True)
        return alpha_id, "fail", f"md5 mismatch pre={pre_hash}!={exp_pre} post={post_hash}!={exp_post}"
    return alpha_id, "ok", ""


def load_or_fetch_manifest(manifest_path: Path) -> list[dict[str, str]]:
    if not manifest_path.exists():
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_bytes(download_bytes(MANIFEST_URL))
    with open(manifest_path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_manifest(rows: list[dict[str, str]], output_path: Path) -> None:
    if not rows:
        raise ValueError("Cannot write empty manifest")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--n-tasks", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-zip-kb", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    full_manifest = args.manifest or (out_dir / "manifest_full.csv")
    all_rows = load_or_fetch_manifest(full_manifest)
    selected = select_stratified_subset(all_rows, args.n_tasks, seed=args.seed, max_zip_kb=args.max_zip_kb)
    subset_manifest = out_dir / "manifest.csv"
    write_manifest(selected, subset_manifest)

    zips_dir = out_dir / "zips"
    zips_dir.mkdir(parents=True, exist_ok=True)
    ok = skip = 0
    failures: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(fetch_and_verify_entry, row, zips_dir, not args.no_resume): row["alpha_id"] for row in selected
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="VLoc Fetch+Verify"):
            aid = futures[fut]
            try:
                _, status, detail = fut.result()
            except Exception as exc:
                status, detail = "fail", str(exc)
            if status == "ok":
                ok += 1
            elif status == "skip":
                skip += 1
            else:
                failures.append((aid, detail))

    if failures and args.allow_partial:
        failed_ids = {aid for aid, _ in failures}
        kept = [row for row in selected if row["alpha_id"] not in failed_ids]
        write_manifest(kept, subset_manifest)

    summary = {
        "n_requested": len(selected),
        "verified_ok": ok,
        "skipped_cached": skip,
        "failed": len(failures),
        "failures": failures,
        "manifest": str(subset_manifest),
        "zips_dir": str(zips_dir),
    }
    sys.stdout.write(str(json.dumps(summary, indent=2)) + "\n")
    if failures and not args.allow_partial:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
