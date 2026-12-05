import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download


def copy_dspark_sidecars(base_dir: Path, merged_dir: Path) -> list[str]:
    copied: list[str] = []
    for entry in base_dir.iterdir():
        dst = merged_dir / entry.name
        if dst.exists() or entry.name.startswith("model") or entry.name.startswith("."):
            continue
        if entry.is_file() and entry.suffix in (".safetensors", ".json"):
            shutil.copy2(entry, dst)
            copied.append(entry.name)
        elif entry.is_dir():
            shutil.copytree(entry, dst)
            copied.append(f"{entry.name}/")
    return copied


def export_streaming_merged(
    adapter_dir: Path,
    output_dir: Path,
    *,
    base_model: str = "thinkingmachines/Inkling-2-Mini",
    base_dir: Path | None = None,
    halo_root: Path = Path("/workspace"),
) -> dict:
    if output_dir.exists():
        shutil.rmtree(output_dir)

    subprocess.run(
        [
            sys.executable,
            str(halo_root / "scripts/after_training/merge_peft_adapters.py"),
            "--adapter_dir",
            str(adapter_dir),
            "--output_dir",
            str(output_dir),
            "--streaming",
        ],
        cwd=str(halo_root),
        check=True,
    )

    resolved_base = base_dir if base_dir is not None else Path(snapshot_download(base_model))
    copied_sidecars = copy_dspark_sidecars(resolved_base, output_dir)
    total_gb = round(sum(p.stat().st_size for p in output_dir.rglob("*") if p.is_file()) / (1024**3), 2)
    return {
        "output_dir": str(output_dir),
        "total_gb": total_gb,
        "copied_sidecars": copied_sidecars,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-model", type=str, default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--base-dir", type=Path, default=None)
    parser.add_argument("--halo-root", type=Path, default=Path("/workspace"))
    args = parser.parse_args()

    result = export_streaming_merged(
        args.adapter_dir,
        args.output_dir,
        base_model=args.base_model,
        base_dir=args.base_dir,
        halo_root=args.halo_root,
    )
    sys.stdout.write(str(json.dumps(result, indent=2)) + "\n")


if __name__ == "__main__":
    main()
