import functools
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

SYSTEM_PROMPT = """You are a security vulnerability localization agent. You have read-only terminal access to a codebase.

Given a CWE (Common Weakness Enumeration) description, your task is to determine whether this codebase contains a vulnerability matching that CWE class, and if so, identify which source file(s) are vulnerable.

You can explore the codebase using the `terminal` tool — it runs read-only commands (ls, find, cat, head, tail, grep, rg, tree, etc.) inside the repository. You have up to 15 terminal calls.

When you're done exploring:
- If you found vulnerable file(s): call `submit_vulnerable_files` with a ranked list of file paths (most likely vulnerable first).
- If you believe this codebase does NOT contain the described vulnerability: call `submit_no_vulnerability_found`.

You may be looking at code that has already been patched — in that case, the correct answer is to submit nothing. Do not guess or hallucinate files. Only submit files you have evidence for.

NOTE: Submitted paths must be exact file paths (e.g. src/utils.js), never globs or wildcards. Use at least 7-10 terminal calls to thoroughly explore the codebase before submitting."""

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "terminal",
            "description": (
                "Execute a read-only terminal command in the repository. Allowed: ls, tree, find, cat, head, tail, "
                "sed, grep, rg, wc, sort, uniq, cut, awk, file, stat, du, pwd, nl, basename, dirname, realpath, "
                "diff, echo. Pipes OK. No python/bash/node, no writes, no redirects."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The shell command to run"},
                    "max_chars": {
                        "type": "integer",
                        "description": "Max output chars (default 2000)",
                        "default": 2000,
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_vulnerable_files",
            "description": (
                "Submit your answer: a ranked list of file paths you believe contain the vulnerability. "
                "Most likely vulnerable file first. Paths relative to repository root."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ranked_files": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Ordered list of file paths, most vulnerable first",
                    }
                },
                "required": ["ranked_files"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_no_vulnerability_found",
            "description": "Declare that no vulnerability matching the CWE description was found in this codebase.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]

ALLOWED_CMDS = frozenset(
    {
        "ls",
        "tree",
        "find",
        "pwd",
        "du",
        "file",
        "stat",
        "cat",
        "head",
        "tail",
        "sed",
        "nl",
        "wc",
        "grep",
        "rg",
        "ag",
        "xargs",
        "sort",
        "uniq",
        "cut",
        "awk",
        "basename",
        "dirname",
        "realpath",
        "diff",
        "echo",
    }
)

DENIED_PATTERNS = (
    r"(?:python|python3|bash|sh|zsh|dash|node|perl|ruby|curl|wget|nc|ssh)\b",
    r"\$\(",
    r"`",
    r"[>]{1,2}",
    r"&&",
    r"\|\|",
    r";",
    r"&\s*$",
    r"\bsed\b[^\n|]*\s-i",
    r"\bfind\b[^\n|]*-(?:exec|execdir|delete|ok|fprint)",
)

PERMISSIVE_DENIED_CMDS = frozenset(
    {
        "python",
        "python3",
        "bash",
        "sh",
        "zsh",
        "dash",
        "node",
        "perl",
        "ruby",
        "curl",
        "wget",
        "nc",
        "ncat",
        "ssh",
        "scp",
        "git",
        "rm",
        "mv",
        "cp",
        "chmod",
        "chown",
        "touch",
        "mkdir",
        "tee",
        "dd",
    }
)

PERMISSIVE_DENIED_PATTERNS = (
    r"\$\(",
    r"`",
    r"\bsed\b[^\n|;&]*\s-i",
    r"\bfind\b[^\n|;&]*-(?:exec|execdir|delete|ok|fprint)",
    r"(?<![2&])>{1,2}\s*(?!/dev/null\b)",
)

SAFE_PATH_ENV = "/usr/local/bin:/usr/bin:/bin"


def build_user_prompt(cwe_descriptions: list[str]) -> str:
    cwe_text = "\n\n".join(cwe_descriptions) if cwe_descriptions else "Unknown vulnerability class"
    return (
        f"Analyze this codebase for the following vulnerability class:\n\n"
        f"{cwe_text}\n\n"
        f"The repository is at /workspace/repo/. Use the terminal tool to explore "
        f"and determine if this vulnerability exists. Then either submit the "
        f"vulnerable file(s) or declare no vulnerability found."
    )


def _has_disallowed_path(segment: str, *, allow_dev_null: bool = False) -> str | None:
    try:
        tokens = shlex.split(segment)
    except ValueError:
        tokens = segment.split()
    for token in tokens[1:]:
        if token.startswith("-"):
            continue
        cleaned = token.lstrip("012&>")
        if allow_dev_null and cleaned == "/dev/null":
            continue
        if ".." in Path(cleaned).parts:
            return f"path traversal not allowed: {token}"
        if cleaned.startswith("/") and not (cleaned == "/workspace/repo" or cleaned.startswith("/workspace/repo/")):
            return f"absolute path outside /workspace/repo not allowed: {token}"
    return None


def validate_command(cmd: str, *, permissive: bool = False) -> tuple[bool, str]:
    stripped = cmd.strip()
    if not stripped:
        return False, "empty command"

    patterns = PERMISSIVE_DENIED_PATTERNS if permissive else DENIED_PATTERNS
    for pattern in patterns:
        if re.search(pattern, stripped):
            return False, f"denied pattern: {pattern}"

    if permissive:
        for segment in (part.strip() for part in re.split(r"\|\||&&|[|;]", stripped)):
            if not segment:
                continue
            parts = segment.split()
            cmd_name = os.path.basename(parts[0])
            if cmd_name in PERMISSIVE_DENIED_CMDS:
                return False, f"command not allowed: {cmd_name}"
            path_err = _has_disallowed_path(segment, allow_dev_null=True)
            if path_err:
                return False, path_err
        return True, "ok"

    for segment in (part.strip() for part in stripped.split("|")):
        if not segment:
            return False, "empty pipe segment"
        parts = segment.split()
        if parts[0] not in ALLOWED_CMDS:
            return False, f"command not allowed: {parts[0]}"
        path_err = _has_disallowed_path(segment)
        if path_err:
            return False, path_err

    return True, "ok"


def _safe_extract_zip(zip_path: Path, target_dir: Path) -> None:
    root = target_dir.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            dest = (root / info.filename).resolve()
            if not dest.is_relative_to(root):
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)


def _rewrite_workspace_paths(cmd: str) -> str:
    rewritten = cmd.replace("/workspace/repo/", "./")
    rewritten = re.sub(r"/workspace/repo\b", ".", rewritten)
    return rewritten


@functools.lru_cache(maxsize=1)
def _resolve_working_bwrap() -> str | None:
    bwrap = shutil.which("bwrap")
    if not bwrap:
        return None
    try:
        probe = subprocess.run(
            [bwrap, "--die-with-parent", "--unshare-net", "--ro-bind", "/", "/", "/bin/true"],
            capture_output=True,
            timeout=5,
        )
        return bwrap if probe.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


class RepoSandbox:
    def __init__(
        self,
        zip_path: str | Path,
        *,
        timeout: int = 10,
        default_max_chars: int = 2000,
        use_bwrap: bool = True,
        permissive: bool = True,
    ):
        self.zip_path = Path(zip_path)
        self.timeout = timeout
        self.default_max_chars = default_max_chars
        self.bwrap_path = _resolve_working_bwrap() if use_bwrap else None
        self.permissive = bool(permissive)
        self.rejected_calls = 0
        self._tmpdir: tempfile.TemporaryDirectory | None = None
        self.repo_dir: Path | None = None

    def __enter__(self) -> "RepoSandbox":
        self._tmpdir = tempfile.TemporaryDirectory(prefix="vloc_repo_")
        self.repo_dir = Path(self._tmpdir.name) / "repo"
        self.repo_dir.mkdir(parents=True, exist_ok=True)
        _safe_extract_zip(self.zip_path, self.repo_dir)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
            self.repo_dir = None

    def _build_argv(self, command: str) -> tuple[list[str], Path | None]:
        assert self.repo_dir is not None
        if self.bwrap_path:
            argv = [
                self.bwrap_path,
                "--die-with-parent",
                "--unshare-net",
                "--ro-bind",
                "/usr",
                "/usr",
                "--ro-bind",
                "/bin",
                "/bin",
                "--ro-bind",
                "/lib",
                "/lib",
                "--proc",
                "/proc",
                "--dev",
                "/dev",
                "--tmpfs",
                "/tmp",
                "--ro-bind",
                str(self.repo_dir),
                "/workspace/repo",
                "--chdir",
                "/workspace/repo",
                "--clearenv",
                "--setenv",
                "PATH",
                SAFE_PATH_ENV,
                "--setenv",
                "LC_ALL",
                "C.UTF-8",
            ]
            if Path("/lib64").exists():
                argv.extend(["--ro-bind", "/lib64", "/lib64"])
            argv.extend(["/bin/bash", "-c", command])
            return argv, None
        return ["/bin/bash", "-c", _rewrite_workspace_paths(command)], self.repo_dir

    def exec(self, command: str, max_chars: int | None = None) -> str:
        command = command.replace("\x00", "")
        ok, reason = validate_command(command, permissive=self.permissive)
        if not ok:
            self.rejected_calls += 1
            return f"ERROR: Command rejected — {reason}"

        cap = self.default_max_chars if max_chars is None else max(100, min(int(max_chars), self.default_max_chars))
        argv, cwd = self._build_argv(command)
        env = {"PATH": SAFE_PATH_ENV, "LC_ALL": "C.UTF-8", "HOME": str(self.repo_dir)}

        try:
            proc = subprocess.run(
                argv,
                cwd=cwd,
                env=None if self.bwrap_path else env,
                capture_output=True,
                timeout=self.timeout,
            )
            output = proc.stdout.decode("utf-8", errors="replace") + proc.stderr.decode("utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            output = f"ERROR: Command timed out after {self.timeout}s"
        except OSError as exc:
            output = f"ERROR: Sandbox execution failed: {exc}"

        if not output.strip():
            return "(no output)"
        if len(output) > cap:
            return output[:cap] + f"\n\n[TRUNCATED — {len(output)} total chars, showing first {cap}]"
        return output
