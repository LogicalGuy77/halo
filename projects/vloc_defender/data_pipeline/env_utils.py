import os
from pathlib import Path


def load_dotenv_file(dotenv_path: Path | None = None) -> dict[str, str]:
    candidates = (
        [dotenv_path]
        if dotenv_path
        else [
            Path.cwd() / ".env",
            Path(__file__).resolve().parents[3] / ".env",
            Path(__file__).resolve().parents[4] / ".env",
        ]
    )
    loaded: dict[str, str] = {}
    for path in candidates:
        if path is None or not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip("'").strip('"')
            if key and key not in os.environ:
                os.environ[key] = val
            if key:
                loaded[key] = os.environ.get(key, val)
        break
    return loaded
