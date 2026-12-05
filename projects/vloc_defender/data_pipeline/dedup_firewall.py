import hashlib
import json
import os
import posixpath
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from projects.vloc_defender.env.scoring import CODE_EXTS

MASK64 = (1 << 64) - 1
PRIME64 = (1 << 61) - 1
GITHUB_REPO_URL_RE = re.compile(r"github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)")
ADVISORY_ID_BYTES_RE = re.compile(
    rb"\b(?:CVE-\d{4}-\d{4,8}|GHSA-[A-Za-z0-9]{4}-[A-Za-z0-9]{4}-[A-Za-z0-9]{4})\b",
    re.IGNORECASE,
)
CHANGELOG_BASENAME_PREFIXES = (
    "changelog",
    "changes",
    "history",
    "releases",
    "release_notes",
    "releasenotes",
    "security",
    "news",
    "whatsnew",
)


def _make_hash_coeffs(num_perm: int = 64) -> tuple[tuple[int, int], ...]:
    coeffs: list[tuple[int, int]] = []
    for idx in range(num_perm):
        seed_bytes = hashlib.blake2b(f"vloc_minhash_{idx}".encode(), digest_size=16).digest()
        a = (int.from_bytes(seed_bytes[:8], "little") % (PRIME64 - 1)) + 1
        b = int.from_bytes(seed_bytes[8:], "little") % PRIME64
        coeffs.append((a, b))
    return tuple(coeffs)


HASH_COEFFS_64 = _make_hash_coeffs(64)


def _parse_str_list(raw: str | list[str] | None) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(x) for x in raw if x]
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(x) for x in parsed if x]
    except json.JSONDecodeError:
        pass
    return [s.strip() for s in str(raw).split(",") if s.strip()]


def normalize_repo_name(repo_full_name: str) -> str:
    return repo_full_name.strip().lower().removesuffix(".git").strip("/")


def is_changelog_or_advisory_doc(path: str) -> bool:
    norm = path.replace("\\", "/").lower()
    if posixpath.splitext(norm)[1] in CODE_EXTS:
        return False
    if "/.changeset/" in f"/{norm}" or "/changelogs/" in f"/{norm}" or "/release-notes/" in f"/{norm}":
        return True
    stem = posixpath.splitext(posixpath.basename(norm))[0]
    return any(
        stem == pref or stem.startswith(f"{pref}.") or stem.startswith(f"{pref}-") or stem.startswith(f"{pref}_")
        for pref in CHANGELOG_BASENAME_PREFIXES
    )


def _redact_new_advisory_ids(pre_bytes: bytes | None, post_bytes: bytes) -> tuple[bytes, int]:
    pre_ids = {m.group(0).lower() for m in ADVISORY_ID_BYTES_RE.finditer(pre_bytes or b"")}
    replaced = 0

    def _replace(match: re.Match[bytes]) -> bytes:
        nonlocal replaced
        if match.group(0).lower() in pre_ids:
            return match.group(0)
        replaced += 1
        return b"issue"

    return ADVISORY_ID_BYTES_RE.sub(_replace, post_bytes), replaced


def scrub_post_push_shortcuts(
    pre_entries: dict[str, bytes],
    post_entries: dict[str, bytes],
) -> tuple[dict[str, bytes], dict[str, int]]:
    scrubbed: dict[str, bytes] = {}
    reverted_docs = 0
    redacted_files = 0
    redacted_matches = 0

    for path, post_bytes in post_entries.items():
        pre_bytes = pre_entries.get(path)
        if is_changelog_or_advisory_doc(path) and pre_bytes != post_bytes:
            reverted_docs += 1
            if pre_bytes is not None:
                scrubbed[path] = pre_bytes
            continue

        if pre_bytes != post_bytes and b"\x00" not in post_bytes[:4096]:
            new_bytes, replaced_here = _redact_new_advisory_ids(pre_bytes, post_bytes)
            if replaced_here > 0:
                redacted_files += 1
                redacted_matches += replaced_here
                scrubbed[path] = new_bytes
                continue

        scrubbed[path] = post_bytes

    stats = {
        "reverted_changelog_docs": reverted_docs,
        "redacted_files": redacted_files,
        "redacted_advisory_ids": redacted_matches,
    }
    return scrubbed, stats


def compute_tree_minhash(
    entries: dict[str, bytes],
    *,
    shingle_lines: int = 5,
    max_files: int = 400,
) -> tuple[int, ...]:
    shingle_hashes: set[int] = set()
    code_paths = [p for p in sorted(entries.keys()) if os.path.splitext(p)[1].lower() in CODE_EXTS][:max_files]
    for path in code_paths:
        text = entries[path].decode("utf-8", errors="ignore")
        lines = [" ".join(ln.split()) for ln in text.splitlines() if ln.strip()]
        if len(lines) < shingle_lines:
            if lines:
                digest = hashlib.blake2b("\n".join(lines).encode(), digest_size=8).digest()
                shingle_hashes.add(int.from_bytes(digest, "little") % PRIME64)
            continue
        for i in range(len(lines) - shingle_lines + 1):
            window = "\n".join(lines[i : i + shingle_lines])
            digest = hashlib.blake2b(window.encode(), digest_size=8).digest()
            shingle_hashes.add(int.from_bytes(digest, "little") % PRIME64)

    if not shingle_hashes:
        return ()

    sig: list[int] = []
    for a, b in HASH_COEFFS_64:
        min_val = min(((a * h + b) % PRIME64) & MASK64 for h in shingle_hashes)
        sig.append(min_val)
    return tuple(sig)


def minhash_jaccard(sig_a: tuple[int, ...] | list[int], sig_b: tuple[int, ...] | list[int]) -> float:
    if not sig_a or not sig_b or len(sig_a) != len(sig_b):
        return 0.0
    matches = sum(1 for x, y in zip(sig_a, sig_b, strict=True) if x == y)
    return matches / len(sig_a)


@dataclass
class FirewallAudit:
    checked: int = 0
    passed: int = 0
    reason_counts: Counter[str] = field(default_factory=Counter)
    dropped_samples: list[dict[str, str]] = field(default_factory=list)

    def record_pass(self) -> None:
        self.checked += 1
        self.passed += 1

    def record_drop(self, candidate_id: str, repo: str, reason: str) -> None:
        self.checked += 1
        self.reason_counts[reason] += 1
        if len(self.dropped_samples) < 500:
            self.dropped_samples.append({"id": candidate_id, "repo": repo, "reason": reason})

    def to_dict(self) -> dict[str, Any]:
        return {
            "checked": self.checked,
            "passed": self.passed,
            "dropped": self.checked - self.passed,
            "reason_counts": dict(sorted(self.reason_counts.items())),
            "dropped_samples": self.dropped_samples,
        }


class VLocFirewall:
    def __init__(
        self,
        vloc_rows: list[dict[str, str]],
        *,
        blocked_repo_ids: set[int] | None = None,
        vloc_minhashes: dict[str, tuple[int, ...]] | None = None,
        minhash_threshold: float = 0.70,
    ):
        self.blocked_repos: set[str] = set()
        self.blocked_repo_basenames: set[str] = set()
        self.blocked_ghsas: set[str] = set()
        self.blocked_cves: set[str] = set()
        self.blocked_content_md5s: set[str] = set()
        self.blocked_commits: set[str] = set()
        self.blocked_repo_ids: set[int] = set(blocked_repo_ids or ())
        self.vloc_minhashes: dict[str, tuple[int, ...]] = dict(vloc_minhashes or {})
        self.minhash_threshold = minhash_threshold
        self.audit = FirewallAudit()

        for row in vloc_rows:
            repo = normalize_repo_name(row.get("repo_full_name", ""))
            if repo:
                self.blocked_repos.add(repo)
                if "/" in repo:
                    self.blocked_repo_basenames.add(repo.split("/", 1)[1])
            pr_url = row.get("pr_url", "")
            for match in GITHUB_REPO_URL_RE.findall(pr_url):
                self.blocked_repos.add(normalize_repo_name(match))
            ghsa_id = row.get("ghsa_id", "").strip().upper()
            if ghsa_id:
                self.blocked_ghsas.add(ghsa_id)
            for cve in _parse_str_list(row.get("cves")):
                self.blocked_cves.add(cve.strip().upper())
            for md5_col in ("vulnerable_content_md5", "merge_content_md5"):
                val = row.get(md5_col, "").strip().lower()
                if val:
                    self.blocked_content_md5s.add(val)
            for sha_col in ("vulnerable_commit_sha", "merge_commit_sha"):
                sha = row.get(sha_col, "").strip().lower()
                if sha:
                    self.blocked_commits.add(sha)

    def check_advisory(
        self,
        *,
        ghsa_id: str,
        cves: list[str],
        repo_full_name: str,
        commit_shas: list[str] | None = None,
    ) -> tuple[bool, str]:
        gid = ghsa_id.strip().upper()
        norm_repo = normalize_repo_name(repo_full_name)
        if gid in self.blocked_ghsas:
            self.audit.record_drop(gid, norm_repo, "vloc_ghsa_id")
            return False, "vloc_ghsa_id"
        for cve in cves:
            if cve.strip().upper() in self.blocked_cves:
                self.audit.record_drop(gid, norm_repo, "vloc_cve_id")
                return False, "vloc_cve_id"
        if norm_repo in self.blocked_repos:
            self.audit.record_drop(gid, norm_repo, "vloc_repo_exact")
            return False, "vloc_repo_exact"
        for sha in commit_shas or ():
            if sha.strip().lower() in self.blocked_commits:
                self.audit.record_drop(gid, norm_repo, "vloc_commit_sha")
                return False, "vloc_commit_sha"
        self.audit.record_pass()
        return True, "ok"

    def check_github_repo_lineage(self, ghsa_id: str, repo_meta: dict[str, Any]) -> tuple[bool, str]:
        norm_repo = normalize_repo_name(str(repo_meta.get("full_name", "")))
        if norm_repo in self.blocked_repos:
            self.audit.record_drop(ghsa_id, norm_repo, "vloc_repo_renamed")
            return False, "vloc_repo_renamed"
        repo_id = repo_meta.get("id")
        if isinstance(repo_id, int) and repo_id in self.blocked_repo_ids:
            self.audit.record_drop(ghsa_id, norm_repo, "vloc_repo_id")
            return False, "vloc_repo_id"
        for lineage_key in ("parent", "source"):
            ancestor = repo_meta.get(lineage_key)
            if isinstance(ancestor, dict):
                anc_name = normalize_repo_name(str(ancestor.get("full_name", "")))
                anc_id = ancestor.get("id")
                if anc_name in self.blocked_repos or (isinstance(anc_id, int) and anc_id in self.blocked_repo_ids):
                    self.audit.record_drop(ghsa_id, norm_repo, "vloc_fork_lineage")
                    return False, "vloc_fork_lineage"
        return True, "ok"

    def check_tree_fingerprint(
        self,
        ghsa_id: str,
        repo_full_name: str,
        content_md5: str,
        entries: dict[str, bytes],
    ) -> tuple[bool, str, tuple[int, ...]]:
        norm_repo = normalize_repo_name(repo_full_name)
        if content_md5.strip().lower() in self.blocked_content_md5s:
            self.audit.record_drop(ghsa_id, norm_repo, "vloc_content_md5")
            return False, "vloc_content_md5", ()
        sig = compute_tree_minhash(entries)
        if sig and self.vloc_minhashes:
            best_sim = max(minhash_jaccard(sig, ref_sig) for ref_sig in self.vloc_minhashes.values())
            if best_sim >= self.minhash_threshold:
                self.audit.record_drop(ghsa_id, norm_repo, f"vloc_minhash_sim>={self.minhash_threshold}")
                return False, "vloc_minhash_near_dup", sig
        self.audit.record_pass()
        return True, "ok", sig

    def save_audit(self, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            **self.audit.to_dict(),
            "vloc_minhash_index_size": len(self.vloc_minhashes),
            "blocked_repo_ids_count": len(self.blocked_repo_ids),
        }
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
