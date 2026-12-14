"""Step 2 & Step 3: Unmerged LoRA export, exact FP32 sum -> rank-64 SVD composer, and vLLM non-noop smoke verifier
for thinkingmachines/Inkling-2-Mini (Inkling2LoopForConditionalGeneration).
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
BASE_INKLING = "thinkingmachines/Inkling-2-Mini"
PROJ_TO_HUB = {
    "q_proj": "wq_du",
    "k_proj": "wk_dv",
    "v_proj": "wv_dv",
    "o_proj": "wo_ud",
}
ATTN_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?model\.language_model\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear$"
)


def try_halo_export_engine_adapter(adapter_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Run Halo's official scripts/after_training/export_engine_adapter.py and capture exact stdout/stderr."""
    if output_dir.exists():
        shutil.rmtree(output_dir)
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts/after_training/export_engine_adapter.py"),
        "--adapter_dir",
        str(adapter_dir),
        "--output_dir",
        str(output_dir),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    return {
        "returncode": proc.returncode,
        "succeeded": proc.returncode == 0 and (output_dir / "adapter_model.safetensors").is_file(),
        "stdout": proc.stdout[-2500:],
        "stderr": proc.stderr[-2500:],
        "output_dir": str(output_dir),
    }


def _load_peft_ab_fp32(adapter_dir: Path) -> tuple[dict[str, tuple[Any, Any]], float, int]:
    """Load PEFT LoRA (A, B) pairs in FP32 keyed by hub path `model.llm.layers.N.attn.{wq_du,wk_dv,wv_dv,wo_ud}`."""
    from safetensors import safe_open

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / r

    raw_pairs: dict[str, dict[str, Any]] = {}
    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as fh:
        for k in fh.keys():
            if ".lora_A." in k:
                base = k.split(".lora_A.")[0]
                raw_pairs.setdefault(base, {})["A"] = fh.get_tensor(k).float()
            elif ".lora_B." in k:
                base = k.split(".lora_B.")[0]
                raw_pairs.setdefault(base, {})["B"] = fh.get_tensor(k).float()

    hub_pairs: dict[str, tuple[Any, Any]] = {}
    for base, ab in sorted(raw_pairs.items()):
        m = ATTN_KEY_RE.match(base)
        if not m:
            raise ValueError(f"Unsupported LoRA key for Inkling-2-Mini vLLM export: {base!r}")
        lid, proj = m.group(1), m.group(2)
        hub_path = f"model.llm.layers.{lid}.attn.{PROJ_TO_HUB[proj]}"
        hub_pairs[hub_path] = (ab["A"], ab["B"])
    return hub_pairs, scale, r


def export_vllm_engine_adapter_direct(
    adapter_dir: Path,
    output_dir: Path,
    *,
    wire_dtype: str = "bf16",
) -> dict[str, Any]:
    """Convert a single Halo PEFT attention adapter on Inkling-2-Mini to vLLM hub-keyed engine adapter format.

    Folds alpha/r into lora_B in FP32 before single cast (matching halo.weight_sync.adapter_payload.wire_adapter_tensors)
    and sets lora_alpha == r in adapter_config.json so vLLM scaling is 1.0.
    """
    import torch
    from safetensors.torch import save_file

    hub_pairs, scale, r = _load_peft_ab_fp32(adapter_dir)
    dt = torch.bfloat16 if wire_dtype == "bf16" else torch.float32
    wire: dict[str, torch.Tensor] = {}
    targets: set[str] = set()
    for hub_path, (A, B) in sorted(hub_pairs.items()):
        targets.add(hub_path.rsplit(".", 1)[-1])
        wire[f"base_model.model.{hub_path}.lora_A.weight"] = A.to(dtype=dt).contiguous()
        wire[f"base_model.model.{hub_path}.lora_B.weight"] = (B * scale).to(dtype=dt).contiguous()

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(wire, str(output_dir / "adapter_model.safetensors"))
    engine_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": BASE_INKLING,
        "r": int(r),
        "lora_alpha": int(r),
        "target_modules": sorted(targets),
        "use_dora": False,
        "use_rslora": False,
        "lora_dropout": 0.0,
        "bias": "none",
    }
    (output_dir / "adapter_config.json").write_text(json.dumps(engine_cfg, indent=2), encoding="utf-8")
    return {
        "output_dir": str(output_dir),
        "rank": int(r),
        "tensors": len(wire),
        "target_modules": sorted(targets),
        "wire_dtype": wire_dtype,
        "sample_keys": sorted(wire.keys())[:4],
    }


def export_composed_svd_engine_adapter(
    adapter_a_dir: Path,
    adapter_b_dir: Path,
    output_dir: Path,
    *,
    weight_a: float = 1.0,
    weight_b: float = 1.0,
    target_rank: int = 64,
    wire_dtype: str = "bf16",
) -> dict[str, Any]:
    """Compute exact FP32 sum Delta_total = w_a * Delta_A + w_b * Delta_B (zero BF16 folding loss!)
    and SVD-factor into a single rank-64 vLLM engine adapter on thinkingmachines/Inkling-2-Mini.

    Since rank(Delta_A) <= 32 and rank(Delta_B) <= 32, rank(Delta_A + Delta_B) <= 64, so rank-64 SVD
    is algebraically EXACT (relative Frobenius reconstruction error ~ 1e-6 in FP32, ~1e-3 after BF16 wire cast).
    """
    import torch
    from safetensors.torch import save_file

    pairs_a, scale_a, rank_a = _load_peft_ab_fp32(adapter_a_dir)
    pairs_b, scale_b, rank_b = _load_peft_ab_fp32(adapter_b_dir)
    all_keys = sorted(set(pairs_a) | set(pairs_b))
    dt = torch.bfloat16 if wire_dtype == "bf16" else torch.float32

    wire: dict[str, torch.Tensor] = {}
    targets: set[str] = set()
    total_true_sq = 0.0
    total_err_fp32_sq = 0.0
    total_err_wire_sq = 0.0
    total_dot_wire = 0.0
    total_wire_sq = 0.0

    for hub_path in all_keys:
        targets.add(hub_path.rsplit(".", 1)[-1])
        dw = None
        if hub_path in pairs_a and weight_a != 0.0:
            Aa, Ba = pairs_a[hub_path]
            dw = (Ba @ Aa) * (scale_a * weight_a)
        if hub_path in pairs_b and weight_b != 0.0:
            Ab, Bb = pairs_b[hub_path]
            part_b = (Bb @ Ab) * (scale_b * weight_b)
            dw = part_b if dw is None else (dw + part_b)
        assert dw is not None

        # Exact thin SVD via QR/SVD on concatenated low-rank factors (or direct torch.linalg.svd on ~[2304, 2304])
        # Direct SVD on [out, in] <= [4608, 2304] takes ~0.15s per module -> ~14s total on CPU, exact!
        U, S, Vh = torch.linalg.svd(dw, full_matrices=False)
        k = min(int(target_rank), S.numel())
        sqrt_s = torch.sqrt(S[:k].clamp(min=0.0))
        B_new = U[:, :k] * sqrt_s.unsqueeze(0)  # [out, k]
        A_new = sqrt_s.unsqueeze(1) * Vh[:k, :]  # [k, in]

        # Pad to exact target_rank if k < target_rank
        if k < target_rank:
            B_pad = torch.zeros(dw.shape[0], target_rank, dtype=torch.float32)
            A_pad = torch.zeros(target_rank, dw.shape[1], dtype=torch.float32)
            B_pad[:, :k] = B_new
            A_pad[:k, :] = A_new
            B_new, A_new = B_pad, A_pad

        recon_fp32 = B_new @ A_new
        A_wire = A_new.to(dtype=dt).contiguous()
        B_wire = B_new.to(dtype=dt).contiguous()
        recon_wire = B_wire.float() @ A_wire.float()

        total_true_sq += float((dw * dw).sum(dtype=torch.float64).item())
        total_err_fp32_sq += float(((dw - recon_fp32) ** 2).sum(dtype=torch.float64).item())
        total_err_wire_sq += float(((dw - recon_wire) ** 2).sum(dtype=torch.float64).item())
        total_wire_sq += float((recon_wire * recon_wire).sum(dtype=torch.float64).item())
        total_dot_wire += float((dw * recon_wire).sum(dtype=torch.float64).item())

        wire[f"base_model.model.{hub_path}.lora_A.weight"] = A_wire
        wire[f"base_model.model.{hub_path}.lora_B.weight"] = B_wire

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(wire, str(output_dir / "adapter_model.safetensors"))
    engine_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": BASE_INKLING,
        "r": int(target_rank),
        "lora_alpha": int(target_rank),
        "target_modules": sorted(targets),
        "use_dora": False,
        "use_rslora": False,
        "lora_dropout": 0.0,
        "bias": "none",
    }
    (output_dir / "adapter_config.json").write_text(json.dumps(engine_cfg, indent=2), encoding="utf-8")

    true_n = math.sqrt(max(0.0, total_true_sq))
    wire_n = math.sqrt(max(0.0, total_wire_sq))
    rel_fp32 = math.sqrt(max(0.0, total_err_fp32_sq)) / max(1e-12, true_n)
    rel_wire = math.sqrt(max(0.0, total_err_wire_sq)) / max(1e-12, true_n)
    cos_wire = total_dot_wire / max(1e-12, true_n * wire_n)
    return {
        "output_dir": str(output_dir),
        "adapter_a": str(adapter_a_dir),
        "adapter_b": str(adapter_b_dir),
        "weights": [weight_a, weight_b],
        "rank_in": [rank_a, rank_b],
        "target_rank": int(target_rank),
        "tensors": len(wire),
        "true_delta_frob": round(true_n, 6),
        "wire_delta_frob": round(wire_n, 6),
        "retention_ratio": round(wire_n / max(1e-12, true_n), 6),
        "cosine_sim": round(cos_wire, 6),
        "rel_err_fp32": round(rel_fp32, 8),
        "rel_err_wire": round(rel_wire, 6),
    }


def run_vllm_non_noop_smoke(
    *,
    api_base: str,
    base_model: str,
    lora_name: str,
    manifest_csv: Path,
    n_prompts: int = 3,
) -> dict[str, Any]:
    """Verify clean <|content_thinking|> + tool-call generation AND non-noop proof on n_prompts fixed local_val prompts at temp=0."""
    import csv
    import requests

    from projects.vloc_defender.env.sandbox import SYSTEM_PROMPT, TOOLS_SCHEMA, build_user_prompt

    with manifest_csv.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))[:n_prompts]

    comparisons = []
    any_token_diff = False
    any_logprob_diff = False
    max_abs_lp_diff = 0.0
    all_lora_valid_think_and_tool = True

    for row in rows:
        aid = row["alpha_id"]
        raw_cwe = row.get("cwe_description") or row.get("cwe_descriptions") or "[]"
        try:
            cwe_list = json.loads(raw_cwe) if isinstance(raw_cwe, str) else list(raw_cwe)
        except Exception:
            cwe_list = [str(raw_cwe)]
        user_msg = build_user_prompt([str(x) for x in cwe_list])
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

        def _query(model_name: str) -> dict[str, Any]:
            resp = requests.post(
                f"{api_base}/chat/completions",
                json={
                    "model": model_name,
                    "messages": messages,
                    "tools": TOOLS_SCHEMA,
                    "temperature": 0.0,
                    "max_tokens": 512,
                    "logprobs": True,
                    "top_logprobs": 1,
                },
                timeout=180,
            )
            resp.raise_for_status()
            data = resp.json()
            ch = data["choices"][0]
            msg = ch["message"]
            lp_items = (ch.get("logprobs") or {}).get("content") or []
            toks = [x.get("token", "") for x in lp_items[:24]]
            lps = [float(x.get("logprob", 0.0)) for x in lp_items[:24]]
            return {
                "reasoning": str(msg.get("reasoning_content") or msg.get("reasoning") or ""),
                "content": str(msg.get("content") or ""),
                "tool_calls": msg.get("tool_calls") or [],
                "finish_reason": ch.get("finish_reason"),
                "first_tokens": toks,
                "first_logprobs": lps,
            }

        base_out = _query(base_model)
        lora_out = _query(lora_name)

        tok_diff = (
            base_out["reasoning"] != lora_out["reasoning"]
            or base_out["content"] != lora_out["content"]
            or json.dumps(base_out["tool_calls"], sort_keys=True) != json.dumps(lora_out["tool_calls"], sort_keys=True)
        )
        lp_diffs = [
            abs(a - b)
            for a, b in zip(base_out["first_logprobs"], lora_out["first_logprobs"], strict=False)
        ]
        max_lp = max(lp_diffs) if lp_diffs else 0.0
        mean_lp = sum(lp_diffs) / max(1, len(lp_diffs))
        if tok_diff:
            any_token_diff = True
        if max_lp > 1e-4:
            any_logprob_diff = True
        max_abs_lp_diff = max(max_abs_lp_diff, max_lp)

        has_think = bool(lora_out["reasoning"].strip())
        has_tool = bool(lora_out["tool_calls"])
        if not (has_think and has_tool):
            all_lora_valid_think_and_tool = False

        comparisons.append(
            {
                "alpha_id": aid,
                "tokens_differ": tok_diff,
                "max_abs_logprob_diff": round(max_lp, 6),
                "mean_abs_logprob_diff": round(mean_lp, 6),
                "lora_has_thinking": has_think,
                "lora_has_tool_call": has_tool,
                "base_tool_call": (base_out["tool_calls"][0]["function"]["arguments"][:120] if base_out["tool_calls"] else ""),
                "lora_tool_call": (lora_out["tool_calls"][0]["function"]["arguments"][:120] if lora_out["tool_calls"] else ""),
                "base_reasoning_head": base_out["reasoning"][:120],
                "lora_reasoning_head": lora_out["reasoning"][:120],
            }
        )

    return {
        "n_prompts": len(comparisons),
        "any_token_diff": any_token_diff,
        "any_logprob_diff": any_logprob_diff,
        "max_abs_logprob_diff": round(max_abs_lp_diff, 6),
        "all_lora_valid_think_and_tool": all_lora_valid_think_and_tool,
        "non_noop_verified": bool(any_token_diff or any_logprob_diff) and all_lora_valid_think_and_tool,
        "comparisons": comparisons,
    }
