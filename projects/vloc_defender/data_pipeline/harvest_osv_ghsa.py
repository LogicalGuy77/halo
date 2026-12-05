import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from tqdm import tqdm

from projects.vloc_defender.data_pipeline.dedup_firewall import VLocFirewall, normalize_repo_name
from projects.vloc_defender.data_pipeline.env_utils import load_dotenv_file
from projects.vloc_defender.env.scoring import filter_ground_truth
from projects.vloc_defender.eval.prepare_vloc_data import download_bytes, load_or_fetch_manifest

OSV_TO_VLOC_ECOSYSTEM = {
    "Go": "go",
    "Maven": "maven",
    "npm": "npm",
    "PyPI": "pip",
    "crates.io": "rust",
    "Packagist": "composer",
}

ECOSYSTEM_DEFAULT_LANG = {
    "go": "Go",
    "maven": "Java",
    "npm": "TypeScript",
    "pip": "Python",
    "rust": "Rust",
    "composer": "PHP",
}

TARGET_ECOSYSTEM_SHARES = {
    "go": 0.40,
    "maven": 0.22,
    "npm": 0.16,
    "pip": 0.10,
    "rust": 0.10,
    "composer": 0.02,
}

PRIORITY_CWES = frozenset(
    {
        "CWE-20",
        "CWE-22",
        "CWE-79",
        "CWE-89",
        "CWE-200",
        "CWE-287",
        "CWE-347",
        "CWE-362",
        "CWE-400",
        "CWE-502",
        "CWE-770",
        "CWE-918",
    }
)

ALLOWED_LICENSES = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "MPL-2.0",
        "EPL-2.0",
        "EPL-1.0",
        "LGPL-2.1",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
        "GPL-2.0",
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-3.0",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "AGPL-3.0",
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "0BSD",
        "Unlicense",
        "CC0-1.0",
        "Zlib",
        "Artistic-2.0",
        "Python-2.0",
    }
)

VENDOR_OR_GENERATED_SEGMENTS = (
    "vendor/",
    "node_modules/",
    "third_party/",
    "third-party/",
    "external/",
    "dist/",
    "build/",
    "generated/",
    "__generated__/",
)

GENERATED_SUFFIXES = (
    ".pb.go",
    ".pb.gw.go",
    "_generated.go",
    ".gen.go",
    ".min.js",
    ".bundle.js",
)

COMMIT_URL_RE = re.compile(r"https?://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/commit/([0-9a-f]{40})\b")
PR_URL_RE = re.compile(r"https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/pull/\d+\b")
CWE_ID_RE = re.compile(r"^CWE-\d+$")
MITRE_CWE_ZIP_URL = "https://cwe.mitre.org/data/xml/cwec_latest.xml.zip"


def is_vendor_or_generated(path: str) -> bool:
    norm = path.replace("\\", "/").lstrip("./").lower()
    if any(norm.startswith(seg) or f"/{seg}" in norm for seg in VENDOR_OR_GENERATED_SEGMENTS):
        return True
    return any(norm.endswith(suf) for suf in GENERATED_SUFFIXES)


def filter_clean_source_files(paths: list[str]) -> list[str]:
    non_vendor = [p for p in paths if not is_vendor_or_generated(p)]
    return filter_ground_truth(non_vendor)


def make_alpha_id(ghsa_id: str, fix_sha: str) -> str:
    digest = hashlib.sha256(f"{ghsa_id}:{fix_sha}".encode()).hexdigest()
    return f"p2_{digest[:8]}"


def ensure_ghsa_database(scratch_dir: Path) -> Path:
    db_dir = scratch_dir / "advisory-database"
    reviewed_dir = db_dir / "advisories" / "github-reviewed"
    if reviewed_dir.is_dir() and any(reviewed_dir.iterdir()):
        return db_dir
    db_dir.parent.mkdir(parents=True, exist_ok=True)
    if db_dir.exists():
        subprocess.run(["rm", "-rf", str(db_dir)], check=True)
    subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--filter=blob:none",
            "--sparse",
            "https://github.com/github/advisory-database.git",
            str(db_dir),
        ],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(db_dir), "sparse-checkout", "set", "advisories/github-reviewed"],
        check=True,
    )
    return db_dir


def load_cwe_catalog(scratch_dir: Path, vloc_rows: list[dict[str, str]]) -> dict[str, str]:
    catalog: dict[str, str] = {}
    for row in vloc_rows:
        try:
            cwes = json.loads(row.get("cwes") or "[]")
            descs = json.loads(row.get("cwe_description") or "[]")
            for cwe, desc in zip(cwes, descs, strict=False):
                if isinstance(cwe, str) and isinstance(desc, str) and desc.startswith(cwe):
                    catalog[cwe.strip().upper()] = desc
        except json.JSONDecodeError:
            continue

    cache_json = scratch_dir / "cwe_catalog.json"
    if cache_json.is_file():
        cached = json.loads(cache_json.read_text(encoding="utf-8"))
        catalog.update(cached)
        return catalog

    zip_cache = scratch_dir / "cwec_latest.xml.zip"
    if not zip_cache.is_file():
        zip_cache.parent.mkdir(parents=True, exist_ok=True)
        zip_cache.write_bytes(download_bytes(MITRE_CWE_ZIP_URL, timeout=180))

    with zipfile.ZipFile(zip_cache) as zf:
        xml_names = [n for n in zf.namelist() if n.endswith(".xml")]
        if xml_names:
            raw_xml = zf.read(xml_names[0])
            root = ET.fromstring(raw_xml)
            for elem in root.iter():
                if elem.tag.endswith("Weakness"):
                    cid = elem.attrib.get("ID", "").strip()
                    name = elem.attrib.get("Name", "").strip()
                    desc_text = ""
                    for child in elem:
                        if child.tag.endswith("Description"):
                            desc_text = " ".join("".join(child.itertext()).split())
                            break
                    key = f"CWE-{cid}"
                    if cid and name and desc_text and key not in catalog:
                        catalog[key] = f"{key}: {name} \u2014 {desc_text}"

    cache_json.write_text(json.dumps(catalog, indent=2, sort_keys=True), encoding="utf-8")
    return catalog


def parse_osv_advisory(
    osv_data: dict[str, Any],
    cwe_catalog: dict[str, str],
) -> dict[str, Any] | None:
    ghsa_id = str(osv_data.get("id") or "").strip().upper()
    if not ghsa_id.startswith("GHSA-"):
        return None
    if osv_data.get("withdrawn"):
        return None

    db_spec = osv_data.get("database_specific") or {}
    raw_cwes = [
        str(c).strip().upper() for c in (db_spec.get("cwe_ids") or []) if CWE_ID_RE.match(str(c).strip().upper())
    ]
    cwes = [c for c in dict.fromkeys(raw_cwes) if c in cwe_catalog]
    if not cwes:
        return None

    ecosystems: list[str] = []
    for aff in osv_data.get("affected") or []:
        pkg = aff.get("package") or {}
        eco_raw = str(pkg.get("ecosystem") or "")
        if eco_raw in OSV_TO_VLOC_ECOSYSTEM:
            ecosystems.append(OSV_TO_VLOC_ECOSYSTEM[eco_raw])
    if not ecosystems:
        return None
    ecosystem = ecosystems[0]

    commits_by_repo: dict[str, list[str]] = defaultdict(list)
    pr_urls: list[str] = []
    for ref in osv_data.get("references") or []:
        url = str(ref.get("url") or "")
        for repo_match, sha_match in COMMIT_URL_RE.findall(url):
            norm_repo = normalize_repo_name(repo_match)
            sha_low = sha_match.lower()
            if sha_low not in commits_by_repo[norm_repo]:
                commits_by_repo[norm_repo].append(sha_low)
        for pr_match in PR_URL_RE.findall(url):
            if pr_match not in pr_urls:
                pr_urls.append(pr_match)

    single_commit_repos = [(r, shas[0]) for r, shas in commits_by_repo.items() if len(shas) == 1]
    if len(single_commit_repos) != 1:
        return None
    repo_full_name, fix_sha = single_commit_repos[0]

    aliases = [
        str(a).strip().upper() for a in (osv_data.get("aliases") or []) if str(a).strip().upper().startswith("CVE-")
    ]
    published = str(osv_data.get("published") or "")
    year = published[:4] if len(published) >= 4 and published[:4].isdigit() else ""
    summary = str(osv_data.get("summary") or "").strip()
    details = str(osv_data.get("details") or "").strip()
    severity = str(db_spec.get("severity") or "").lower()

    cvss_score = ""
    for sev_entry in osv_data.get("severity") or []:
        score_val = str(sev_entry.get("score") or "")
        if score_val and score_val.replace(".", "", 1).isdigit():
            cvss_score = score_val
            break

    return {
        "ghsa_id": ghsa_id,
        "cves": aliases,
        "ecosystem": ecosystem,
        "language": ECOSYSTEM_DEFAULT_LANG[ecosystem],
        "repo_full_name": repo_full_name,
        "merge_commit_sha": fix_sha,
        "pr_url": pr_urls[0] if pr_urls else f"https://github.com/{repo_full_name}/commit/{fix_sha}",
        "cwes": cwes,
        "cwe_descriptions": [cwe_catalog[c] for c in cwes],
        "severity": severity,
        "cvss_score": cvss_score,
        "published": published,
        "year": year,
        "summary": summary,
        "ghsa_description": f"# {summary}\n\n{details}".strip() if summary else details,
        "has_priority_cwe": any(c in PRIORITY_CWES for c in cwes),
    }


def scan_offline_candidates(
    db_dir: Path,
    firewall: VLocFirewall,
    cwe_catalog: dict[str, str],
) -> list[dict[str, Any]]:
    reviewed_dir = db_dir / "advisories" / "github-reviewed"
    json_files = sorted(reviewed_dir.rglob("GHSA-*.json"))
    candidates: list[dict[str, Any]] = []
    seen_repo_commit: set[tuple[str, str]] = set()

    for path in tqdm(json_files, desc="Scanning GHSA JSONs"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        parsed = parse_osv_advisory(data, cwe_catalog)
        if parsed is None:
            continue
        ok, _ = firewall.check_advisory(
            ghsa_id=parsed["ghsa_id"],
            cves=parsed["cves"],
            repo_full_name=parsed["repo_full_name"],
            commit_shas=[parsed["merge_commit_sha"]],
        )
        if not ok:
            continue
        dedup_key = (parsed["repo_full_name"], parsed["merge_commit_sha"])
        if dedup_key in seen_repo_commit:
            continue
        seen_repo_commit.add(dedup_key)
        candidates.append(parsed)

    return candidates


def select_stratified_candidates(
    candidates: list[dict[str, Any]],
    target_total: int,
    *,
    max_per_repo: int = 3,
    ecosystems: set[str] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_eco: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in candidates:
        if ecosystems and item["ecosystem"] not in ecosystems:
            continue
        by_eco[item["ecosystem"]].append(item)

    raw_shares = {
        eco: share for eco, share in TARGET_ECOSYSTEM_SHARES.items() if not ecosystems or eco in ecosystems
    }
    share_sum = sum(raw_shares.values()) or 1.0
    shares = {eco: share / share_sum for eco, share in raw_shares.items()}

    selected: list[dict[str, Any]] = []
    for eco, share in shares.items():
        pool = by_eco.get(eco, [])
        rng.shuffle(pool)
        pool.sort(
            key=lambda x: (
                1 if x["year"] >= "2022" else 0,
                1 if x["has_priority_cwe"] else 0,
                x["published"],
            ),
            reverse=True,
        )
        quota = max(1, int(round(target_total * share)))
        repo_counts: Counter[str] = Counter()
        picked = 0
        for cand in pool:
            repo = cand["repo_full_name"]
            if repo_counts[repo] >= max_per_repo:
                continue
            repo_counts[repo] += 1
            selected.append(cand)
            picked += 1
            if picked >= quota:
                break
    return selected


class GitHubAPIClient:
    def __init__(self, token: str):
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "vloc-defender-harvester/1.0",
            }
        )
        self._repo_cache: dict[str, dict[str, Any] | None] = {}

    def _get_json(self, url: str) -> dict[str, Any] | None:
        for _ in range(4):
            resp = self.session.get(url, timeout=30)
            if resp.status_code in (404, 422, 451):
                return None
            if resp.status_code in (403, 429):
                reset_ts = int(resp.headers.get("X-RateLimit-Reset") or (time.time() + 15))
                wait_s = min(60, max(2, reset_ts - int(time.time()) + 1))
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            return resp.json()
        return None

    def get_repo(self, repo_full_name: str) -> dict[str, Any] | None:
        key = normalize_repo_name(repo_full_name)
        if key not in self._repo_cache:
            self._repo_cache[key] = self._get_json(f"https://api.github.com/repos/{repo_full_name}")
        return self._repo_cache[key]

    def get_commit(self, repo_full_name: str, sha: str) -> dict[str, Any] | None:
        return self._get_json(f"https://api.github.com/repos/{repo_full_name}/commits/{sha}")


def extract_commit_ground_truth(commit_json: dict[str, Any]) -> dict[str, Any] | None:
    parents = commit_json.get("parents") or []
    if not parents:
        return None
    vulnerable_sha = str(parents[0].get("sha") or "").strip().lower()
    if len(vulnerable_sha) != 40:
        return None

    files = commit_json.get("files") or []
    if not files:
        return None

    pre_push_paths: list[str] = []
    total_changes = 0
    patch_chunks: list[str] = []
    vendor_code_touched = False

    for fobj in files:
        status = str(fobj.get("status") or "")
        filename = str(fobj.get("filename") or "")
        prev_filename = str(fobj.get("previous_filename") or filename)
        changes = int(fobj.get("changes") or 0)
        total_changes += changes

        target_path = prev_filename if status == "renamed" else filename
        if is_vendor_or_generated(filename) or is_vendor_or_generated(target_path):
            if filter_ground_truth([filename]):
                vendor_code_touched = True
            continue

        if status in ("modified", "removed", "renamed"):
            pre_push_paths.append(target_path)

        patch = str(fobj.get("patch") or "")
        if patch and filter_ground_truth([target_path]):
            snippet = f"--- a/{target_path}\n+++ b/{filename}\n{patch[:1200]}"
            patch_chunks.append(snippet)

    if vendor_code_touched:
        return None

    gt_files = sorted(dict.fromkeys(filter_clean_source_files(pre_push_paths)))
    if not (1 <= len(gt_files) <= 12):
        return None
    if not (1 <= total_changes <= 1500):
        return None

    commit_msg = str((commit_json.get("commit") or {}).get("message") or "").strip()
    joined_patch = "\n\n".join(patch_chunks)[:8000]
    return {
        "vulnerable_commit_sha": vulnerable_sha,
        "ground_truth_files": gt_files,
        "n_ground_truth_files": len(gt_files),
        "total_diff_lines": total_changes,
        "commit_message": commit_msg[:1000],
        "patch_excerpt": joined_patch,
    }


def resolve_blocked_vloc_repo_ids(
    vloc_rows: list[dict[str, str]],
    gh_client: GitHubAPIClient,
    cache_path: Path,
) -> set[int]:
    if cache_path.is_file():
        return set(json.loads(cache_path.read_text(encoding="utf-8")))
    unique_repos = sorted({normalize_repo_name(r["repo_full_name"]) for r in vloc_rows if r.get("repo_full_name")})
    repo_ids: set[int] = set()
    for repo in tqdm(unique_repos, desc="Resolving VLoc repo IDs"):
        meta = gh_client.get_repo(repo)
        if isinstance(meta, dict) and isinstance(meta.get("id"), int):
            repo_ids.add(meta["id"])
    cache_path.write_text(json.dumps(sorted(repo_ids)), encoding="utf-8")
    return repo_ids


def verify_single_candidate_github(
    cand: dict[str, Any],
    gh_client: GitHubAPIClient,
    firewall: VLocFirewall,
    *,
    min_repo_kb: int = 50,
    max_repo_kb: int = 100_000,
) -> tuple[str, dict[str, Any] | None]:
    repo_meta = gh_client.get_repo(cand["repo_full_name"])
    if not isinstance(repo_meta, dict):
        return "repo_missing", None

    ok, reason = firewall.check_github_repo_lineage(cand["ghsa_id"], repo_meta)
    if not ok:
        return reason, None

    lic = repo_meta.get("license") or {}
    spdx = str(lic.get("spdx_id") or "")
    if spdx not in ALLOWED_LICENSES:
        return f"license_rejected:{spdx}", None

    size_kb = int(repo_meta.get("size") or 0)
    if size_kb < min_repo_kb or size_kb > max_repo_kb:
        return "repo_size_out_of_bounds", None

    canonical_repo = str(repo_meta.get("full_name") or cand["repo_full_name"])
    commit_json = gh_client.get_commit(canonical_repo, cand["merge_commit_sha"])
    if not isinstance(commit_json, dict):
        return "commit_missing", None

    gt_info = extract_commit_ground_truth(commit_json)
    if gt_info is None:
        return "gate2_tangled_or_empty_gt", None

    ok_sha, reason_sha = firewall.check_advisory(
        ghsa_id=cand["ghsa_id"],
        cves=cand["cves"],
        repo_full_name=canonical_repo,
        commit_shas=[cand["merge_commit_sha"], gt_info["vulnerable_commit_sha"]],
    )
    if not ok_sha:
        return reason_sha, None

    enriched = {
        **cand,
        "alpha_id": make_alpha_id(cand["ghsa_id"], cand["merge_commit_sha"]),
        "repo_full_name": canonical_repo,
        "repo_id": int(repo_meta["id"]),
        "repo_size_kb": size_kb,
        "language": str(repo_meta.get("language") or cand["language"]),
        "spdx_license": spdx,
        **gt_info,
    }
    return "ok", enriched


def main() -> None:
    load_dotenv_file()
    default_scratch = Path(os.environ.get("VLOC_SCRATCH_DIR") or (Path.home() / ".cache" / "vloc_defender"))
    parser = argparse.ArgumentParser()
    parser.add_argument("--scratch-dir", type=Path, default=default_scratch)
    parser.add_argument("--target-candidates", type=int, default=2000)
    parser.add_argument("--max-per-repo", type=int, default=3)
    parser.add_argument("--min-repo-kb", type=int, default=50)
    parser.add_argument("--max-repo-kb", type=int, default=100_000)
    parser.add_argument("--ecosystems", type=str, default=None)
    parser.add_argument("--min-year", type=str, default=None)
    parser.add_argument("--exclude-manifests", type=str, default=None)
    parser.add_argument("--resolve-github", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    scratch = args.scratch_dir
    scratch.mkdir(parents=True, exist_ok=True)
    vloc_rows = load_or_fetch_manifest(scratch / "vloc_manifest.csv")
    cwe_catalog = load_cwe_catalog(scratch, vloc_rows)
    db_dir = ensure_ghsa_database(scratch)

    firewall = VLocFirewall(vloc_rows)
    all_candidates = scan_offline_candidates(db_dir, firewall, cwe_catalog)
    excluded_ghsas: set[str] = set()
    if args.exclude_manifests:
        for raw_mp in args.exclude_manifests.split(","):
            mp = Path(raw_mp.strip())
            if mp.is_file():
                for erow in load_or_fetch_manifest(mp):
                    gid = str(erow.get("ghsa_id") or "").strip().upper()
                    if gid:
                        excluded_ghsas.add(gid)
    if excluded_ghsas:
        all_candidates = [c for c in all_candidates if c["ghsa_id"].strip().upper() not in excluded_ghsas]
    if args.min_year:
        all_candidates = [c for c in all_candidates if str(c.get("year") or "") >= args.min_year]
    eco_filter = {e.strip().lower() for e in args.ecosystems.split(",") if e.strip()} if args.ecosystems else None
    selected = select_stratified_candidates(
        all_candidates,
        args.target_candidates,
        max_per_repo=args.max_per_repo,
        ecosystems=eco_filter,
        seed=args.seed,
    )

    offline_out = scratch / "phase2_offline_candidates.jsonl"
    with open(offline_out, "w", encoding="utf-8") as fh:
        for row in selected:
            fh.write(json.dumps(row) + "\n")
    firewall.save_audit(scratch / "firewall_offline_audit.json")

    eco_counts = Counter(r["ecosystem"] for r in selected)
    summary: dict[str, Any] = {
        "total_clean_ghsa_scanned": len(all_candidates),
        "selected_stratified": len(selected),
        "ecosystem_breakdown": dict(sorted(eco_counts.items())),
        "offline_candidates_path": str(offline_out),
    }

    if args.resolve_github:
        token = os.environ.get("GITHUB_TOKEN", "").strip()
        if not token:
            raise RuntimeError("GITHUB_TOKEN is required for --resolve-github")
        gh_client = GitHubAPIClient(token)
        firewall.blocked_repo_ids = resolve_blocked_vloc_repo_ids(
            vloc_rows,
            gh_client,
            scratch / "vloc_repo_ids.json",
        )

        verified_path = scratch / "phase2_github_verified.jsonl"
        already_done: dict[str, dict[str, Any]] = {}
        if verified_path.is_file():
            for line in verified_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    already_done[obj["ghsa_id"]] = obj

        todo = [c for c in selected if c["ghsa_id"] not in already_done]
        drop_reasons: Counter[str] = Counter()
        newly_verified: list[dict[str, Any]] = []

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(
                    verify_single_candidate_github,
                    c,
                    gh_client,
                    firewall,
                    min_repo_kb=args.min_repo_kb,
                    max_repo_kb=args.max_repo_kb,
                ): c["ghsa_id"]
                for c in todo
            }
            with open(verified_path, "a", encoding="utf-8") as out_fh:
                for fut in tqdm(as_completed(futs), total=len(futs), desc="GitHub Gate-2 Verify"):
                    status, rec = fut.result()
                    if status == "ok" and rec is not None:
                        newly_verified.append(rec)
                        out_fh.write(json.dumps(rec) + "\n")
                        out_fh.flush()
                    else:
                        drop_reasons[status] += 1

        all_verified = list(already_done.values()) + newly_verified
        firewall.save_audit(scratch / "firewall_github_audit.json")
        summary["github_verified_total"] = len(all_verified)
        summary["github_verified_ecosystems"] = dict(sorted(Counter(r["ecosystem"] for r in all_verified).items()))
        summary["github_drop_reasons"] = dict(sorted(drop_reasons.items()))
        summary["github_verified_path"] = str(verified_path)

    sys.stdout.write(str(json.dumps(summary, indent=2)) + "\n")


if __name__ == "__main__":
    main()
