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


def _read_safetensors_dtypes(model_dir: Path) -> dict[str, str]:
    from safetensors import safe_open

    dtypes: dict[str, str] = {}
    for sf in sorted(model_dir.glob("model*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as fh:
            for key in fh.keys():
                dtypes[key] = str(fh.get_slice(key).get_dtype())
    return dtypes


def verify_merged_dtypes(merged_dir: Path, base_dir: Path) -> dict:
    """Assert every F32 tensor in base_dir (including loop/message query tensors) stays F32 in merged_dir."""
    if not (merged_dir / "config.json").is_file():
        raise RuntimeError(f"Merged checkpoint missing config.json: {merged_dir}")
    if (base_dir / "mtp.safetensors").is_file() and not (merged_dir / "mtp.safetensors").is_file():
        raise RuntimeError(f"Merged checkpoint missing mtp.safetensors copied from {base_dir}")

    base_dtypes = _read_safetensors_dtypes(base_dir)
    merged_dtypes = _read_safetensors_dtypes(merged_dir)
    if not base_dtypes or not merged_dtypes:
        raise RuntimeError(
            f"Empty safetensors dtype map: base={len(base_dtypes)} ({base_dir}), merged={len(merged_dtypes)} ({merged_dir})"
        )

    f32_keys = [k for k, dt in base_dtypes.items() if dt == "F32"]
    loop_query_keys = [k for k in f32_keys if "query" in k.lower() or "loop" in k.lower() or "message" in k.lower()]
    mismatches = []
    for key in f32_keys:
        got = merged_dtypes.get(key)
        if got != "F32":
            mismatches.append((key, "F32", got))
    if mismatches:
        preview = ", ".join(f"{k}: expected {exp} got {got}" for k, exp, got in mismatches[:8])
        raise RuntimeError(f"Pre-eval dtype check failed on {merged_dir} ({len(mismatches)} F32 mismatches): {preview}")

    return {
        "base_tensors": len(base_dtypes),
        "merged_tensors": len(merged_dtypes),
        "f32_tensors_verified": len(f32_keys),
        "loop_query_f32_verified": len(loop_query_keys),
        "loop_query_sample": loop_query_keys[:4],
    }


def export_streaming_merged(
    adapter_dir: Path,
    output_dir: Path,
    *,
    base_model: str = "thinkingmachines/Inkling-2-Mini",
    base_dir: Path | None = None,
    expected_base_model: str | None = None,
    halo_root: Path = Path("/workspace"),
) -> dict:
    adapter_cfg_path = adapter_dir / "adapter_config.json"
    if not adapter_cfg_path.is_file():
        raise RuntimeError(f"Missing adapter_config.json in {adapter_dir}")
    adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
    recorded_base = str(adapter_cfg.get("base_model_name_or_path") or "")
    if expected_base_model is not None and recorded_base != expected_base_model:
        raise RuntimeError(
            f"Adapter {adapter_dir} base_model_name_or_path is {recorded_base!r}, expected {expected_base_model!r}"
        )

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
    dtype_report = verify_merged_dtypes(output_dir, resolved_base)
    total_gb = round(sum(p.stat().st_size for p in output_dir.rglob("*") if p.is_file()) / (1024**3), 2)
    return {
        "output_dir": str(output_dir),
        "base_model_verified": recorded_base,
        "total_gb": total_gb,
        "copied_sidecars": copied_sidecars,
        "dtype_report": dtype_report,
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
