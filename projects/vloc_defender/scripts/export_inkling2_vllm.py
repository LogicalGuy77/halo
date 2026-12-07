import argparse
import importlib
import json
import shutil
import sys
from pathlib import Path

import torch

_E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_OUTER_DENOM = 2688.0


def _quantize_nvfp4_experts(weight_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    w = weight_bf16.to(dtype=torch.float32)
    e_dim, n_dim, k_dim = w.shape
    amax = w.abs().amax(dim=(1, 2)).clamp(min=1e-12)
    outer_denom = torch.tensor([_OUTER_DENOM], dtype=torch.float32, device=w.device)
    global_scale = (amax / _OUTER_DENOM).view(e_dim, 1, 1)

    wb = w.view(e_dim, n_dim, k_dim // 16, 16)
    block_max = wb.abs().amax(dim=-1)
    scales_fp8 = (block_max / (6.0 * global_scale)).clamp(max=448.0).to(torch.float8_e4m3fn)
    denom = (scales_fp8.to(torch.float32) * global_scale).clamp(min=1e-30).unsqueeze(-1)
    scaled = wb / denom

    a = scaled.abs()
    code = torch.zeros_like(a, dtype=torch.uint8)
    code = torch.where(a > 0.25, torch.tensor(1, dtype=torch.uint8, device=w.device), code)
    code = torch.where(a >= 0.75, torch.tensor(2, dtype=torch.uint8, device=w.device), code)
    code = torch.where(a > 1.25, torch.tensor(3, dtype=torch.uint8, device=w.device), code)
    code = torch.where(a >= 1.75, torch.tensor(4, dtype=torch.uint8, device=w.device), code)
    code = torch.where(a > 2.5, torch.tensor(5, dtype=torch.uint8, device=w.device), code)
    code = torch.where(a >= 3.5, torch.tensor(6, dtype=torch.uint8, device=w.device), code)
    code = torch.where(a > 5.0, torch.tensor(7, dtype=torch.uint8, device=w.device), code)
    sign = (scaled < 0).to(torch.uint8) << 3
    nibbles = (code | sign).view(e_dim, n_dim, k_dim // 2, 2)
    packed = (nibbles[..., 0] | (nibbles[..., 1] << 4)).contiguous()
    return packed, scales_fp8.contiguous(), amax.contiguous(), outer_denom.contiguous()


def _dequantize_nvfp4_experts(
    packed: torch.Tensor, scales_fp8: torch.Tensor, amax: torch.Tensor, outer_denom: torch.Tensor
) -> torch.Tensor:
    table = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=packed.device)
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    nibbles = torch.stack((low, high), dim=-1).view(packed.shape[0], packed.shape[1], -1)
    mag = table[(nibbles & 0x07).to(torch.long)]
    val = torch.where((nibbles & 0x08) != 0, -mag, mag)
    wb = val.view(packed.shape[0], packed.shape[1], -1, 16)
    gs = (amax / outer_denom).view(packed.shape[0], 1, 1, 1)
    return (wb * scales_fp8.to(torch.float32).unsqueeze(-1) * gs).view(packed.shape[0], packed.shape[1], -1)


def _quantize_mxfp8_experts(weight_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    e_dim, n_dim, k_dim = weight_bf16.shape
    if weight_bf16.is_cuda:
        try:
            mxfp8_mod = importlib.import_module("vllm.models.inkling2.nvidia.ops.mxfp8")
            vals, sc = mxfp8_mod.mxfp8_quantize(weight_bf16.reshape(-1, k_dim).contiguous())
            return vals.view(e_dim, n_dim, k_dim).contiguous(), sc.view(e_dim, n_dim, k_dim // 32).contiguous()
        except Exception:
            pass
    w = weight_bf16.to(dtype=torch.float32).view(e_dim, n_dim, k_dim // 32, 32)
    amax = w.abs().amax(dim=-1).clamp(min=torch.finfo(torch.float32).tiny)
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-127.0, 127.0)
    scales_u8 = (exp + 127.0).to(torch.uint8)
    inv_scale = torch.pow(2.0, -exp).unsqueeze(-1)
    vals = (w * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(e_dim, n_dim, k_dim)
    return vals.contiguous(), scales_u8.contiguous()


def _dequantize_mxfp8_experts(vals: torch.Tensor, scales_u8: torch.Tensor) -> torch.Tensor:
    e_dim, n_dim, k_dim = vals.shape
    scale = torch.pow(2.0, scales_u8.to(torch.float32) - 127.0).unsqueeze(-1)
    return (vals.to(torch.float32).view(e_dim, n_dim, k_dim // 32, 32) * scale).view(e_dim, n_dim, k_dim)


def find_hub_snapshot(hub_root: Path = Path("/mnt/halo/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots")) -> Path:
    snaps = sorted(p for p in hub_root.iterdir() if p.is_dir() and (p / "model.safetensors.index.json").is_file())
    if not snaps:
        raise FileNotFoundError(f"No cached Inkling-2-Mini snapshot found under {hub_root}")
    return snaps[-1]


_ST_DTYPE_MAP = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "U8": torch.uint8,
    "F8_E4M3": torch.float8_e4m3fn,
}


def _read_safetensors_meta(shard_path: Path) -> dict[str, tuple[torch.dtype, tuple[int, ...]]]:
    with open(shard_path, "rb") as fh:
        header_len = int.from_bytes(fh.read(8), "little")
        header = json.loads(fh.read(header_len).decode("utf-8"))
    meta: dict[str, tuple[torch.dtype, tuple[int, ...]]] = {}
    for k, info in header.items():
        if k == "__metadata__":
            continue
        meta[k] = (_ST_DTYPE_MAP[info["dtype"]], tuple(info["shape"]))
    return meta


def export_vllm_quantized_checkpoint(
    bf16_ckpt_dir: Path,
    output_dir: Path,
    hub_dir: Path | None = None,
    shard_max_gb: float = 4.5,
) -> dict:
    safetensors_mod = importlib.import_module("safetensors")
    safetensors_torch = importlib.import_module("safetensors.torch")
    safe_open = safetensors_mod.safe_open
    save_file = safetensors_torch.save_file

    resolved_hub = hub_dir if hub_dir is not None else find_hub_snapshot()
    hub_wm: dict[str, str] = json.loads((resolved_hub / "model.safetensors.index.json").read_text(encoding="utf-8"))[
        "weight_map"
    ]
    ckpt_wm: dict[str, str] = json.loads((bf16_ckpt_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))[
        "weight_map"
    ]

    hub_meta: dict[str, tuple[torch.dtype, tuple[int, ...], str]] = {}
    for sh in sorted(set(hub_wm.values())):
        for k, (dt, shp) in _read_safetensors_meta(resolved_hub / sh).items():
            hub_meta[k] = (dt, shp, sh)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tmp_dir = output_dir.parent / f".{output_dir.name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    out_tensors: dict[str, torch.Tensor] = {}
    nvfp4_relerrs: list[float] = []
    mxfp8_relerrs: list[float] = []
    nvfp4_exact_copies = 0
    mxfp8_exact_copies = 0

    ckpt_by_shard: dict[str, list[str]] = {}
    for k, sh in ckpt_wm.items():
        ckpt_by_shard.setdefault(sh, []).append(k)

    for sh, ks in sorted(ckpt_by_shard.items()):
        with safe_open(str(bf16_ckpt_dir / sh), framework="pt") as sf:
            for k in ks:
                if k not in hub_meta:
                    continue
                target_dt, target_shape, hub_sh = hub_meta[k]
                if ".mlp.experts." in k and target_dt == torch.uint8:
                    w = sf.get_tensor(k).to(device=device)
                    with safe_open(str(resolved_hub / hub_sh), framework="pt") as hsf:
                        h_packed = hsf.get_tensor(k).to(device=device)
                        h_sc = hsf.get_tensor(f"{k}_scale").to(device=device)
                        h_amax = hsf.get_tensor(f"{k}_amax").to(device=device)
                        h_denom = hsf.get_tensor(f"{k}_outer_scale_denominator").to(device=device)
                    h_bf16 = _dequantize_nvfp4_experts(h_packed, h_sc, h_amax, h_denom).to(dtype=torch.bfloat16)
                    if (w.float() - h_bf16.float()).abs().max().item() <= 1e-5:
                        out_tensors[k] = h_packed.cpu()
                        out_tensors[f"{k}_scale"] = h_sc.cpu()
                        out_tensors[f"{k}_amax"] = h_amax.cpu()
                        out_tensors[f"{k}_outer_scale_denominator"] = h_denom.cpu()
                        nvfp4_exact_copies += 1
                        nvfp4_relerrs.append(0.0)
                        del w, h_packed, h_sc, h_amax, h_denom, h_bf16
                        continue
                    del h_packed, h_sc, h_amax, h_denom, h_bf16
                    packed, sc, amax, denom = _quantize_nvfp4_experts(w)
                    deq = _dequantize_nvfp4_experts(packed, sc, amax, denom)
                    rel = float((deq - w.float()).norm() / w.float().norm().clamp(min=1e-12))
                    nvfp4_relerrs.append(rel)
                    out_tensors[k] = packed.cpu()
                    out_tensors[f"{k}_scale"] = sc.cpu()
                    out_tensors[f"{k}_amax"] = amax.cpu()
                    out_tensors[f"{k}_outer_scale_denominator"] = denom.cpu()
                    del w, deq
                elif ".mlp.experts." in k and target_dt == torch.float8_e4m3fn:
                    w = sf.get_tensor(k).to(device=device)
                    with safe_open(str(resolved_hub / hub_sh), framework="pt") as hsf:
                        h_vals = hsf.get_tensor(k).to(device=device)
                        h_sc = hsf.get_tensor(f"{k}_scale").to(device=device)
                    h_bf16 = _dequantize_mxfp8_experts(h_vals, h_sc).to(dtype=torch.bfloat16)
                    if (w.float() - h_bf16.float()).abs().max().item() <= 1e-5:
                        out_tensors[k] = h_vals.cpu()
                        out_tensors[f"{k}_scale"] = h_sc.cpu()
                        mxfp8_exact_copies += 1
                        mxfp8_relerrs.append(0.0)
                        del w, h_vals, h_sc, h_bf16
                        continue
                    del h_vals, h_sc, h_bf16
                    vals, sc = _quantize_mxfp8_experts(w)
                    deq = _dequantize_mxfp8_experts(vals, sc)
                    rel = float((deq - w.float()).norm() / w.float().norm().clamp(min=1e-12))
                    mxfp8_relerrs.append(rel)
                    out_tensors[k] = vals.cpu()
                    out_tensors[f"{k}_scale"] = sc.cpu()
                    del w, deq
                elif target_dt == torch.float32:
                    with safe_open(str(resolved_hub / hub_sh), framework="pt") as hsf:
                        out_tensors[k] = hsf.get_tensor(k)
                else:
                    t = sf.get_tensor(k)
                    if t.dtype != target_dt:
                        t = t.to(dtype=target_dt)
                    if tuple(t.shape) != target_shape:
                        raise ValueError(f"Shape mismatch for {k}: got {tuple(t.shape)}, expected {target_shape}")
                    if k == "model.llm.unembed.weight" and t.shape[0] > 200058:
                        with safe_open(str(resolved_hub / hub_sh), framework="pt") as hsf:
                            t = t.clone()
                            t[200058:] = hsf.get_tensor(k)[200058:]
                    out_tensors[k] = t

    missing = sorted(set(hub_wm.keys()) - set(out_tensors.keys()))
    if missing:
        raise ValueError(f"Missing {len(missing)} Hub keys after conversion: {missing[:10]}")

    for k in sorted(hub_wm.keys()):
        target_dt, target_shape, _ = hub_meta[k]
        t = out_tensors[k]
        if t.dtype != target_dt or tuple(t.shape) != target_shape:
            raise ValueError(
                f"Parity mismatch on {k}: got ({t.dtype}, {tuple(t.shape)}), expected ({target_dt}, {target_shape})"
            )

    max_bytes = int(shard_max_gb * (1024**3))
    shards: list[dict[str, torch.Tensor]] = []
    cur: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    for k in sorted(out_tensors.keys()):
        t = out_tensors[k]
        nbytes = t.numel() * t.element_size()
        if cur and cur_bytes + nbytes > max_bytes:
            shards.append(cur)
            cur = {}
            cur_bytes = 0
        cur[k] = t
        cur_bytes += nbytes
    if cur:
        shards.append(cur)

    new_wm: dict[str, str] = {}
    total_size = 0
    n_shards = len(shards)
    for idx, shard_dict in enumerate(shards, start=1):
        fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
        save_file(shard_dict, str(tmp_dir / fname), metadata={"format": "pt"})
        for k, t in shard_dict.items():
            new_wm[k] = fname
            total_size += t.numel() * t.element_size()

    index_payload = {"metadata": {"total_size": total_size}, "weight_map": new_wm}
    (tmp_dir / "model.safetensors.index.json").write_text(json.dumps(index_payload, indent=2) + "\n", encoding="utf-8")

    for entry in resolved_hub.iterdir():
        if entry.name.startswith(".") or entry.name.startswith("model") or entry.name == "mtp.safetensors":
            continue
        dst = tmp_dir / entry.name
        if entry.is_file():
            shutil.copy2(entry, dst)
        elif entry.is_dir():
            shutil.copytree(entry, dst)

    if output_dir.exists():
        shutil.rmtree(output_dir)
    tmp_dir.rename(output_dir)

    report = {
        "input_bf16_dir": str(bf16_ckpt_dir),
        "output_vllm_dir": str(output_dir),
        "num_tensors": len(new_wm),
        "num_shards": n_shards,
        "total_gb": round(total_size / (1024**3), 2),
        "nvfp4_experts_quantized": len(nvfp4_relerrs),
        "nvfp4_experts_copied_exact": nvfp4_exact_copies,
        "nvfp4_max_relerr": round(max(nvfp4_relerrs), 5) if nvfp4_relerrs else 0.0,
        "mxfp8_experts_quantized": len(mxfp8_relerrs),
        "mxfp8_experts_copied_exact": mxfp8_exact_copies,
        "mxfp8_max_relerr": round(max(mxfp8_relerrs), 5) if mxfp8_relerrs else 0.0,
    }
    (output_dir / "vllm_export_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hub-dir", type=Path, default=None)
    args = parser.parse_args()
    report = export_vllm_quantized_checkpoint(args.input_dir, args.output_dir, hub_dir=args.hub_dir)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
