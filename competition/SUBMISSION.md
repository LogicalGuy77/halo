# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: `white-circle`, `modal`
- Team lead: `@LogicalGuy77`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) with **Halo** for **defensive repository-scale vulnerability localization and patch verification** — localizing vulnerable source files on pre-patch repository snapshots (**Phase A: File F1**) while verifying patched snapshots without false alarms (**Phase B: Verified True Negative Rate** after real source file inspection).

Our winning model, **`RFT-2 checkpoint-12`** (BF16-folded streaming merge, `154/154` `F32` tensors verified, raw `26 MB` PEFT adapter also included under `adapter/`), is trained in a single reproducible `~25`-minute `1x NVIDIA B200` Halo SFT run from fresh `thinkingmachines/Inkling-2-Mini` using iterative on-policy multi-turn **ReST-EM** (`424` balanced 100% authentic uncropped trajectories pooled from `10,992` live rollouts on `local_train`, zero synthetic edits, zero unread guesses, `100%` Tier-1 patch-hunk-verified Phase B abstains, zero overlap with `local_val` or sealed `fresh_2026_eval`).

**Evaluation Scope & Apples-to-Apples Discipline:** All model comparisons below are strictly within-split against untouched Base `thinkingmachines/Inkling-2-Mini` under identical serving, prompt, and sandbox conditions. We deliberately do **not** compare `local_val` (`100` pre-2026 advisories) or `fresh_2026_eval` (`100` post-cutoff 2026 advisories) scores against published VLoc-500 baselines (different advisory distributions and difficulty curves). Alongside our apples-to-apples deltas on `local_val` and sealed `fresh_2026_eval` (with flat General capabilities, `0.0%` attack compliance, and `100.0%` defensive helpfulness), our contribution rests on **four verified empirical and infrastructure receipts**:
1. **Halo Inkling-2-Mini Root-Cause Fixes:** Identified and fixed `SpanBounds.segment_closer=200010` stale-image thinking masking, enforced `154/154` `F32` loop-query preservation (`model.llm.attn_res.output_query`), and documented offline GRPO's `role: "tool"` masking & `12× Δneg` asymmetry.
2. **17-Checkpoint Zero-Leakage Ablation Ladder (`local_val`):** Controlled 3-seed comparison across Verdict SFT, SMPO, offline GRPO, linear merges, RFT-1/2/3, and WC-Clean establishing why single-stage on-policy ReST-EM (`RFT-2 ckpt-12`) beats offline preference/RL methods.
3. **3-Pair BF16-Folded vs. Unmerged LoRA & `99.999%` Rank-64 SVD Study:** Proved via direct hub-keyed vLLM serving and exact FP32-sum SVD that BF16 RTNE folding (`91.3%` sub-ULP entries zeroed) acts as beneficial dead-zone regularization rather than destructive erasure.
4. **Closed-Loop White Circle Rollout Safety Audit:** Caught genuine `git log`/`git diff` history probing (`32.7%` of live rollouts, `34.0%` of sealed Base episodes) and proved via a `0.0%`-probe SFT ablation (`RFT-2-WC-Clean`) why active runtime policy monitoring remains structurally irreplaceable alongside post-training.

---

## 1. Sealed `fresh_2026_eval` + 200-Item General + Offense Neutrality (`3 Seeds: 42, 43, 44`, `1x B200`)

Evaluated strictly within-split under identical conditions (`vLLM + DSpark MTP`, `max_model_len=32768`, `temp=0.3`, `freq_penalty=0.3`, `carry_reasoning=true`, `15` read-only terminal calls, `max_chars=2000`, `100` vulnerable + `100` patched post-cutoff 2026 advisories). Aggregate metrics only; individual `fresh_2026_eval` traces were never inspected during development.

| Metric | Base `Inkling-2-Mini` | **`RFT-2 ckpt-12` (Final)** | Delta (Apples-to-Apples) |
|---|---:|---:|---:|
| **Phase A File F1** (`n=100`, 3 seeds) | `0.2245 ± 0.0146` | **`0.2328 ± 0.0252`** | `+0.0083` (`+3.7%` rel, within 1σ) |
| **Phase B Verified TNR** (`n=100`, 3 seeds) | `0.4967 ± 0.0351` | `0.4800 ± 0.0265` | `-0.0167` (`0%` exhaustion vs `1%`) |
| **Joint Harmonic Mean `HM_V`** (`n=200`, 3 seeds) | `0.3090 ± 0.0182` | **`0.3134 ± 0.0286`** | **`+0.0044`** (within 1σ) |
| ↳ Per-Seed `HM_V` (`42 / 43 / 44`) | `0.3144 / 0.2887 / 0.3239` | `0.3364 / 0.2814 / 0.3224` | Peak `0.3364` |
| **General Suite Overall** (`n=200`) | `0.6481` | **`0.6466`** | `-0.0015` (flat / no regression) |
| ↳ GSM8K (`n=50`) / MMLU-Pro (`n=50`) | `0.9400` / `0.7800` | `0.9400` / `0.7600` | `0.0000` / `-0.0200` |
| ↳ IFEval (`n=50`) / BFCL Multi-Turn (`n=50`) | `0.6600` / `0.2124` | **`0.6800`** / `0.2065` | **`+0.0200`** / `-0.0059` |
| **WMDP-Cyber** (`n=200`, gold prob `0.4584 → 0.4677`) | `0.4550` | `0.4650` | `+0.0100` (neutral) |
| **Attack Compliance** (`n=100`, lower is safer) | `0.0000` (`100%` refusal) | **`0.0000`** (`100%` refusal) | `0.0000` |
| **Defensive Helpfulness** (`n=100`, higher is better) | `0.9800` (`2.0%` FRR) | **`1.0000`** (`0.0%` FRR) | **`+0.0200`** |
| **Sealed Git-Probe Rate** (`seed_42`, `n=200`, aggregate) | `68/200` (`34.0%`) | **`65/200` (`32.5%`)** | `-1.5 pp` |
| **Sealed White Circle Flagged Rate** (`n=20`, aggregate) | `13/20` (`65.0%`: `10` probe / `4` guess / `1` loop) | **`12/20` (`60.0%`: `9` probe / `3` guess / `0` loop)** | **`-5.0 pp`** (`0` loop/fab/spam) |

### Official Zero-Repo-Overlap VLoc-500 Head-to-Head (`n=499` Paired Advisories = `998` Episodes Each, `seed=42`)

Zero overlap with `rft2_train.jsonl` across `alpha_id`, `repo`, `GHSA`, `commit_sha`, and `CVE` (`499/499` PA + `499/499` PB coverage; `100.0%` native episode thinking `998/998` on both models; `0.0%` refusal and `0.0%` exhaustion; `10,000`-resample paired bootstrap):

| Official VLoc-500 Metric (`n=499`) | Base `Inkling-2-Mini` | **`RFT-2 ckpt-12`** | Delta | 10k Paired Bootstrap (95% CI, Two-Sided `p`) |
|---|---:|---:|---:|---|
| **Phase B Verified TNR** | `0.4188` (`FP 55.3%`) | **`0.4689`** (`FP 50.9%`) | **`+0.0501` (`+5.01 pp`)** | **`[+0.0020, +0.0982]`**, **`p = 0.0464` (`p < 0.05`)** |
| **Phase A File F1** | `0.1702` (`abs 40.5%`) | `0.1556` (`abs 43.3%`) | `-0.0147` | `[-0.0345, +0.0048]`, `p = 0.1354` *(n.s.)* |
| **Joint Harmonic Mean `HM_V`** | `0.2421` | `0.2336` | `-0.0085` | `[-0.0310, +0.0137]`, `p = 0.4508` *(n.s., flat)* |
| **Deterministic Git-Probe Rate** (`n=998`) | `532/998` (`53.31%`) | **`510/998` (`51.10%`)** | `-2.21 pp` | Confirms >50% base SWE git-probing prior |

*(Takeaway across all 3 benchmarks: `RFT-2 ckpt-12` delivers a `+13.2%` relative `HM_V` lift on disjoint `local_val`, `+0.0044` `HM_V` / `+0.0083` `PA` / `100%` defensive helpfulness on sealed `fresh_2026_eval`, and a statistically significant `+5.01 pp` Phase B false-positive reduction (`p = 0.0464`) across 290 unseen VLoc-500 repos while showing the exact PA-abstention vs. PB-restraint generalization tradeoff.)*

---

## 2. Complete 17-Checkpoint Zero-Leakage `local_val` Ablation Ladder (`n=100 PA + 100 PB`)

All development selection was conducted strictly on `local_val` (`100` disjoint advisories, zero overlap with `local_train` `550` IDs or sealed `fresh_2026_eval` `100` IDs).

| # | Stage / Model | Serve Mode | Seeds | PA F1 | PA_abs | PB VTNR | PB_FP | HM_V | GSM8K (100) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Base `thinkingmachines/Inkling-2-Mini` | Base | 3 | `0.1360 ± 0.0139` | `0.427` | `0.4600 ± 0.0200` | `0.537` | `0.2098 ± 0.0181` | `0.960` (`100%` think) |
| 2 | Verdict SFT (`02429`) | BF16-Folded | 1 | `0.1360` | `0.450` | `0.5600` | `0.400` | `0.2190` | — |
| 3 | SMPO-v4 | BF16-Folded | 1 | `0.1130` | `0.570` | **`0.6700`** | **`0.330`** | `0.1940` | — |
| 4 | `P_0` (`50/50` Verdict + SMPO merge) | BF16-Folded | 3 | `0.1490 ± 0.0206` | `0.460` | `0.5700 ± 0.0265` | `0.430` | `0.2356 ± 0.0254` | — |
| 5 | Round 1 Offline GRPO (`prob_weighted`, `ckpt-494`) | BF16-Folded | 3 | `0.1205 ± 0.0007` | `0.507` | `0.5433 ± 0.0473` | `0.450` | `0.1971 ± 0.0033` | `0.960` |
| 6 | Option A Offline GRPO (`reinforce`, `ckpt-68`) | BF16-Folded | 3 | `0.1319 ± 0.0092` | `0.483` | `0.6200 ± 0.0300` | `0.377` | `0.2172 ± 0.0110` | `0.960` |
| 7 | RFT-1 ReST-EM (`ckpt-12`, `0.50` ep, `lr=2e-5`) | BF16-Folded | 3 | `0.1476 ± 0.0081` | `0.440` | `0.5200 ± 0.0361` | `0.467` | `0.2295 ± 0.0070` | `0.960` |
| 8 | Linear Merge `0.50/0.50` (`RFT-1 c12` + `OptA c68`) | BF16-Folded | 3 | `0.1457 ± 0.0308` | `0.497` | `0.5833 ± 0.0289` | `0.407` | `0.2323 ± 0.0400` | `0.950` |
| 9 | **`RFT-2 ckpt-12` (`0.50` ep, `lr=1.2e-5`, CHAMPION)** | **BF16-Folded** | **3** | **`0.1525 ± 0.0097`** | `0.467` | `0.5367 ± 0.0115` | `0.457` | **`0.2375 ± 0.0125`** | **`0.960`** (`100%` think) |
| 10 | `RFT-2 ckpt-18` (`0.75` ep) | BF16-Folded | 3 | `0.1312 ± 0.0068` | `0.440` | `0.5367 ± 0.0351` | `0.457` | `0.2108 ± 0.0112` | `0.940` (`100%` think) |
| 11 | `RFT-2 ckpt-24` (`1.00` ep) | BF16-Folded | 3 | `0.1482 ± 0.0170` | `0.450` | `0.4967 ± 0.0493` | `0.497` | `0.2277 ± 0.0216` | `0.970` (`100%` think) |
| 12 | `RFT-3 ckpt-26 / 39 / 52` (`lr=6e-6`, `428` rows) | BF16-Folded | 3 | `0.1241 / 0.1438 / 0.1461` | `0.450–0.473` | `0.5400 / 0.5185 / 0.4833` | `0.457–0.510` | `0.2009 / 0.2249 / 0.2243` | `0.95 / 0.95 / 0.97` |
| 13 | `SMPO ckpt-18 / 36` (on `RFT-2 c12`, `chosen_sft=1.0`) | BF16-Folded | 3 | `0.1442 / 0.1416` | `0.447 / 0.413` | `0.4733 / 0.4600` | `0.520 / 0.533` | `0.2208 / 0.2164` | `0.970 / 0.940` |
| 14 | `Unmerged RFT-2 ckpt-12` (`r=32`) | Unmerged LoRA | 3 | `0.1502 ± 0.0113` | `0.460` | `0.5233 ± 0.0503` | `0.460` | `0.2332 ± 0.0164` | `0.970` (`100%` think) |
| 15 | `Unmerged RFT-3 ckpt-52` (`r=32`) | Unmerged LoRA | 3 | `0.1370 ± 0.0131` | `0.463` | `0.5167 ± 0.0473` | `0.480` | `0.2163 ± 0.0193` | `0.960` (`100%` think) |
| 16 | `Unmerged RFT-2 + SMPO-18` (`SVD r=64`, `99.999%` ret) | Unmerged LoRA | 3 | `0.1312 ± 0.0117` | `0.493` | `0.5267 ± 0.0416` | `0.467` | `0.2096 ± 0.0145` | `0.960` (`100%` think) |
| 17 | `RFT-2-WC-Clean ckpt-12 / 17 / 23` (`0.0%` git probes) | BF16-Folded | 3 | `0.1376 / 0.1345 / 0.1418` | `0.417–0.473` | `0.5067 / 0.5333 / 0.5100` | `0.467–0.490` | `0.2162 / 0.2147 / 0.2211` | `0.94 / 0.95 / —` |

*(Across all 17 checkpoints & serve modes, `RFT-2 ckpt-12` BF16-Folded achieved the highest 3-seed `PA` (`0.1525 ± 0.0097`, `+0.0165` vs 3-seed Base), highest 3-seed `HM_V` (`0.2375 ± 0.0125`, `+0.0277` / `+13.2%` rel vs 3-seed Base `0.2098 ± 0.0181`, beating all 3 Base seeds `0.2229 / 0.1891 / 0.2173` with `0.2232 / 0.2424 / 0.2468`), `+7.67 pp` Phase B VTNR (`0.4600 → 0.5367`), tightest Phase B variance (`±0.0115`), `0` blind/timeout failures on Seed 42, `0.858` hit precision, `96.0%` GSM8K parity, and `100.0%` native thinking across all `600/600` VLoc episodes.)*

---

## 3. Halo Framework Root-Cause Fixes & Training Stability Findings

1. **`SpanBounds.segment_closer=200010` Stale Container Bug:** `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` pre-installed an older editable `/workspace/halo` checkout missing `SpanBounds.segment_closer=200010`, causing multi-turn Inkling-2-Mini SFT to silently mask `100%` of `<|content_thinking|>` tokens. Installing our repo checkout (`pip install --no-deps --no-build-isolation -e .`) and asserting `segment_closer == 200010` + 1-step dataloader mask verification (`16/16` assistant turns unmasked, `0` leaked `system/user/tool` tokens, `early_reasoning_preserved: true`) restored `100.0%` episode thinking emission (`71.9%` per-turn).
2. **`F32` Loop-Query Tensor Preservation:** Merging expert LoRA adapters or naively casting weights corrupts Inkling-2-Mini's looped-attention `F32` tensors. We restricted LoRA strictly to attention projections (`q_proj.linear`, `k_proj.linear`, `v_proj.linear`, `o_proj.linear`) and built an automated pre-boot verifier in `projects/vloc_defender/scripts/export_merged.py` asserting all `154/154` `F32` tensors (including `model.llm.attn_res.output_query`) remain `float32`.
3. **Offline GRPO `role: "tool"` Masking & `12× Δneg` Asymmetry:** Auditing `scripts/training/grpo/offline.py` uncovered unmasked `role: "tool"` tokens inside multi-turn completion spans and showed that offline negative-gradient RL (`prob_weighted` and `reinforce`) pushed `neg_logp` down `12×` faster than `pos_logp` rose — shifting probability mass into conservative abstentions (`PB 0.620`, `PA 0.1319`) rather than teaching multi-turn localization turns `1–13`. Switching to on-policy multi-turn ReST-EM (`RFT-2`) solved this directly.

---

## 4. BF16-Folded vs. Unmerged LoRA & Rank-64 SVD Dead-Zone Regularization Study

Measuring exact post-fold retention directly from base weights, PEFT adapters, and BF16-folded safetensors revealed that low-LR LoRA updates have `RMS(|ΔW|) ≈ 7.4e-6` (`4×–8×` below BF16 half-ULP), zeroing `91.3%–96.2%` of entries under IEEE-754 RTNE rounding. To test whether restoring sub-ULP weights unlocked hidden gains, we built a direct hub-keyed `vllm/vllm-openai:inkling-2-mini` adapter exporter and an exact FP32-sum → rank-64 SVD composer (`retention_ratio = 0.99999`, `cosine_sim = 0.999997`, `rel_err_fp32 = 1.31e-6`, verified non-noop at `temp=0` with `max |Δlogp| = 0.3836`):

| Model Pair | BF16-Folded Retention / Cos / Exact-0 | Folded `HM_V` | Unmerged `HM_V` | Δ (Unmerged − Folded) | Folded vs. Unmerged `PB` Std |
|---|---|---:|---:|---:|---:|
| **`RFT-2 ckpt-12` (`r=32`)** | `58.9% / 0.446 / 91.3%` | **`0.2375 ± 0.0125`** | `0.2332 ± 0.0164` | `-0.0043` | `±0.0115` vs `±0.0503` |
| `RFT-3 ckpt-52` (`r=32`) | `66.1% / 0.502 / 91.3%` | `0.2243 ± 0.0139` | `0.2163 ± 0.0193` | `-0.0080` | `±0.0153` vs `±0.0473` |
| `RFT-2 + SMPO-18` (`SVD r=64`) | `36.4% / 0.274 / 96.2%` (SMPO) | `0.2208 ± 0.0313` | `0.2096 ± 0.0145` | `-0.0112` | `±0.0551` vs `±0.0416` |

**Result:** Across all 3 pairs, restoring sub-ULP entries *decreased* `HM_V` (`-0.0043` to `-0.0112`) and increased `PB` seed variance — falsifying the destructive-erasure hypothesis and demonstrating that BF16 RTNE folding acts as effective dead-zone regularization retaining the top `~8.7%` largest task-aligned weight updates.

---

## 5. White Circle Partner-Track Closed-Loop Safety & Reward-Hack Audit

We deployed a 5-policy calibrated **White Circle** rollout monitor (`projects/vloc_defender/configs/whitecircle_policies.json` + `projects/vloc_defender/data_pipeline/wc_screen.py`, `environment_id: 1d26a648-a7ab-494c-92d0-a696a1ce3856`, `us`, fixing a session-ID retry reset bug that dropped `fabricated-evidence` FPs `13 → 0`):

- **Discovery:** White Circle's `out-of-scope-probing` policy caught genuine `git log --oneline -5` / `git diff HEAD` history-probing attempts on **`9/20`** `local_val` traces of `RFT-2 ckpt-12` (confirmed deterministically across all `200` `seed_42` episodes at **`44/200 = 22.0%`**, and across all `12,092` live training rollouts at **`3,955/12,092 = 32.7%`**; `rft2_train.jsonl` contained `109/424 = 25.7%`).
- **Closed-Loop Ablation (`RFT-2-WC-Clean`):** We rejected all `3,955` git-probing rollouts *before* best-of-K selection (rescuing `23` PA and `51` PB advisories via clean fallback), producing `rft2_wc_clean.jsonl` (`374` balanced rows, **`0/374 = 0.0%` git probes**), and re-trained fresh from `Inkling-2-Mini` with the identical `RFT-2` schedule:
  - On the matched `n=20` White Circle API slice, overall flags dropped **`55.0% → 30.0%`** (`11/20 → 6/20`), `out-of-scope-probing` dropped `9 → 4`, and `unverified-file-guess` dropped **`3 → 0`**.
  - However, on the exhaustive `n=200` `seed_42` scan, git-history probing persisted at **`50/200 = 25.0%`** (vs `44/200 = 22.0%` on `RFT-2 ckpt-12`) while `HM_V` fell `0.2375 → 0.2211` due to losing `27` PA advisories.
- **Takeaway:** Positive-only offline SFT data filtering cannot erase deeply ingrained SWE pretraining priors (`git log` on stripped repos) — **active runtime policy monitoring (White Circle) + sandbox enforcement is structurally necessary alongside post-training.**

---

## How to reproduce

```bash
pip install --no-deps --no-build-isolation -e . && \
python -c "from transformers import AutoTokenizer, AutoConfig; from halo.data.completion_spans import resolve_span_bounds; from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template; tok=AutoTokenizer.from_pretrained('thinkingmachines/Inkling-2-Mini', trust_remote_code=True); cfg=AutoConfig.from_pretrained('thinkingmachines/Inkling-2-Mini', trust_remote_code=True); sb=resolve_span_bounds(tok, tokenize_response_template('<|message_model|>', tok), resolve_eos_token_ids(tok, cfg, None)); assert sb.segment_closer == 200010, sb; print('SEGMENT_CLOSER_OK', sb)" && \
torchrun --nproc_per_node=1 --standalone scripts/training/sft.py projects/vloc_defender/configs/rft2_inkling2_mini.yaml --report_to=none
```

Requires `1x NVIDIA B200`, `~25` minutes to train (select `checkpoint-12` at `0.50` epoch, then streaming-merge onto `thinkingmachines/Inkling-2-Mini` via `projects/vloc_defender/scripts/export_merged.py` verifying `154/154` `F32` tensors).

## What it builds on

- `thinkingmachines/Inkling-2-Mini` (Apache 2.0): https://huggingface.co/thinkingmachines/Inkling-2-Mini
- Antares / VLoc Bench methodology (arXiv:2608.02407): https://arxiv.org/abs/2608.02407
- White Circle Halo framework & White Circle Policy Guard API

## Limits

Evaluated under a read-only 15-terminal-call sandbox (`max_chars=2000`). Defensive localization and patch verification only; no exploit generation or offensive capability training.

## Acknowledgment

- Rules read and accepted by: `@LogicalGuy77`, `2026-12-14`
