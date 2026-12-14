"""Scrub coding-agent trajectories for secrets and package trajectories.tar.gz for Halo Competition submission."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

SECRET_PATTERNS = [
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), "[REDACTED_HF_TOKEN]"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "[REDACTED_GH_PAT]"),
    (re.compile(r"ak-[A-Za-z0-9_-]{16,}"), "[REDACTED_MODAL_TOKEN_ID]"),
    (re.compile(r"as-[A-Za-z0-9_-]{16,}"), "[REDACTED_MODAL_TOKEN_SECRET]"),
    (re.compile(r"sk-[A-Za-z0-9_-]{20,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}"), "[REDACTED_JWT]"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._-]{16,}", re.IGNORECASE), r"\1[REDACTED_BEARER]"),
    (
        re.compile(
            r"((?:HF_TOKEN|NEBIUS_API_KEY|OPENAI_API_KEY|OPENROUTER_API_KEY|MODAL_TOKEN_ID|MODAL_TOKEN_SECRET|"
            r"WHITE_CIRCLE_API_KEY|FIRECRAWL_API_KEY|BASETEN_API_KEY|WANDB_API_KEY)\s*[=:]\s*['\"]?)([^\s'\"\\,;]+)",
            re.IGNORECASE,
        ),
        r"\1[REDACTED_ENV_SECRET]",
    ),
]


def load_env_literals(env_path: Path | None) -> list[str]:
    if env_path is None or not env_path.is_file():
        return []
    literals: list[str] = []
    for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        _, _, val = line.partition("=")
        val = val.strip().strip('"').strip("'")
        if len(val) >= 12:
            literals.append(val)
    return literals


def scrub_text(text: str, env_literals: list[str]) -> tuple[str, int]:
    hits = 0
    for lit in env_literals:
        if lit in text:
            hits += text.count(lit)
            text = text.replace(lit, "[REDACTED_ENV_LITERAL]")
    for pat, repl in SECRET_PATTERNS:
        text, n = pat.subn(repl, text)
        hits += n
    return text, hits


def scrub_directory(src_dir: Path, dst_dir: Path, env_path: Path | None = None) -> dict[str, int]:
    env_literals = load_env_literals(env_path)
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    files_copied = 0
    redactions = 0
    for path in sorted(src_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(src_dir)
        out = dst_dir / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            raw = path.read_text(encoding="utf-8")
            cleaned, n = scrub_text(raw, env_literals)
            out.write_text(cleaned, encoding="utf-8")
            redactions += n
        except UnicodeDecodeError:
            shutil.copy2(path, out)
        files_copied += 1
    return {"files_copied": files_copied, "redactions": redactions}


def run_trufflehog(target_dir: Path) -> tuple[int, str]:
    th = shutil.which("trufflehog") or str(Path.home() / ".local/bin/trufflehog")
    if not Path(th).is_file():
        raise FileNotFoundError(f"trufflehog binary not found at {th}")
    proc = subprocess.run(
        [th, "filesystem", "--fail", "--no-update", str(target_dir)],
        capture_output=True,
        text=True,
    )
    return proc.returncode, (proc.stdout + "\n" + proc.stderr).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tar-out", type=Path, default=None)
    parser.add_argument("--env-file", type=Path, default=None)
    args = parser.parse_args()

    stats = scrub_directory(args.src, args.out_dir, args.env_file)
    print(f"SCRUB_STATS: {stats}", flush=True)
    code, out = run_trufflehog(args.out_dir)
    print(f"TRUFFLEHOG_EXIT: {code}", flush=True)
    if out:
        print(out[-1000:], flush=True)
    if code != 0:
        raise SystemExit(f"trufflehog detected unredacted secrets (exit {code})!")
    if args.tar_out is not None:
        args.tar_out.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(args.tar_out, "w:gz") as tf:
            tf.add(args.out_dir, arcname="trajectories")
        size_mb = round(args.tar_out.stat().st_size / (1024 * 1024), 2)
        print(f"TAR_WRITTEN: {args.tar_out} ({size_mb} MB)", flush=True)


if __name__ == "__main__":
    main()
