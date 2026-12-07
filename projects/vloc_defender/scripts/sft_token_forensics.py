import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from trl import SFTConfig

from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.data.collators.factory import select_data_collator
from halo.data.pipeline.text_rows import text_render_kwargs, tokenize_training_row
from halo.data.turn_markers import resolve_eos_token_ids
from halo.entrypoints.model_setup import apply_max_length, load_policy_model
from halo.entrypoints.script import init_training_script, parse_script_args
from halo.runtime.ranks import is_global_main_process
from halo.trainers.sft import DistributedSFTTrainer


def _classify_spans(ids: list[int], labels: list[int], tokenizer) -> list[str]:
    model_id = tokenizer.convert_tokens_to_ids("<|message_model|>")
    think_id = tokenizer.convert_tokens_to_ids("<|content_thinking|>")
    tool_id = tokenizer.convert_tokens_to_ids("<|content_invoke_tool_json|>")
    text_id = tokenizer.convert_tokens_to_ids("<|content_text|>")
    end_msg_id = tokenizer.convert_tokens_to_ids("<|end_message|>")
    end_samp_id = tokenizer.convert_tokens_to_ids("<|content_model_end_sampling|>")
    specials = {model_id, think_id, tool_id, text_id, end_msg_id, end_samp_id}

    kinds = ["masked"] * len(ids)
    mode = "other"
    for i, (tid, lb) in enumerate(zip(ids, labels, strict=True)):
        if tid == think_id:
            mode = "thinking"
        elif tid == tool_id:
            mode = "tool_json"
        elif tid == text_id:
            mode = "text"
        elif tid == model_id:
            mode = "tool_name_or_header"
        if lb != -100:
            kinds[i] = "special_marker" if tid in specials else mode
        if tid in (end_msg_id, end_samp_id):
            mode = "other"
    return kinds


def _score_batch(model, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    dev = next(model.parameters()).device
    inp = {k: v.to(dev) for k, v in batch.items() if k in ("input_ids", "attention_mask", "position_ids")}
    labels = batch["labels"].to(dev)
    with torch.no_grad():
        logits = model(**inp, use_cache=False).logits
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    valid = shift_labels != -100
    nll = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).view_as(shift_labels)
    return nll.cpu(), valid.cpu()


def main() -> None:
    cfg_path = sys.argv[1]
    corpus_path = Path(sys.argv[2])
    out_path = Path(sys.argv[3])

    sys.argv = ["sft_token_forensics.py", cfg_path]
    args, sft_config, model_config, dist_args = parse_script_args(
        SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments
    )
    context = init_training_script(
        args,
        sft_config,
        model_config,
        dist_args,
        script_prefix="sft",
        trainer_cls=DistributedSFTTrainer,
    )
    policy = load_policy_model(context, sft_config, model_config, args, vlm_run=False, attn_default=None)
    model = policy.model.eval()
    tokenizer = apply_max_length(sft_config, args, model, policy.tokenizer)
    eos_ids = resolve_eos_token_ids(tokenizer, model.config, model.generation_config)
    render_kwargs = text_render_kwargs(args)

    rows = [json.loads(line) for line in corpus_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    onpolicy_pa = [r for r in rows if r.get("phase") == "a" and r.get("source") == "onpolicy_scaffold_distill"][:8]
    frontier_pa = [
        r for r in rows if r.get("phase") == "a" and str(r.get("source", "")).startswith(("plain_teacher:", "zeroprior_teacher:"))
    ][:8]
    onpolicy_pb = [r for r in rows if r.get("phase") == "b"][:6]
    replay_rows = [r for r in rows if r.get("phase") == "general_replay" and "self_mini" in str(r.get("source", ""))][:6]

    unpacked_collator = select_data_collator(
        tokenizer=tokenizer,
        packing=False,
        train_on_completions_only=args.train_on_completions_only,
        assistant_message_template=args.assistant_message_template,
        model_config=model.config,
        generation_config=model.generation_config,
    )
    packed_collator = select_data_collator(
        tokenizer=tokenizer,
        packing=True,
        train_on_completions_only=args.train_on_completions_only,
        assistant_message_template=args.assistant_message_template,
        model_config=model.config,
        generation_config=model.generation_config,
    )

    groups = {
        "onpolicy_pa": onpolicy_pa,
        "frontier_pa": frontier_pa,
        "onpolicy_pb": onpolicy_pb,
        "self_replay": replay_rows,
    }
    report: dict = {"groups": {}, "packing_parity": {}, "top_spikes": {}}

    tokenized_for_pack: list[dict] = []
    unpacked_ref_nlls: list[float] = []
    unpacked_ref_counts: list[int] = []

    for gname, grows in groups.items():
        span_sum: dict[str, float] = defaultdict(float)
        span_cnt: dict[str, int] = defaultdict(int)
        total_sum = 0.0
        total_cnt = 0
        spikes: list[dict] = []

        for idx, row in enumerate(grows):
            tok = tokenize_training_row(row, tokenizer, eos_ids, **render_kwargs)
            ids = tok["input_ids"]
            batch = unpacked_collator([{"input_ids": ids, "attention_mask": [1] * len(ids)}])
            nll, valid = _score_batch(model, batch)
            labels_list = batch["labels"][0].tolist()
            kinds = _classify_spans(ids, labels_list, tokenizer)

            nll_row = nll[0].tolist()
            valid_row = valid[0].tolist()
            row_sum = 0.0
            row_cnt = 0
            for pos in range(len(nll_row)):
                if not valid_row[pos]:
                    continue
                target_pos = pos + 1
                val = float(nll_row[pos])
                kind = kinds[target_pos]
                span_sum[kind] += val
                span_cnt[kind] += 1
                row_sum += val
                row_cnt += 1
                if idx == 0 and val > 4.0:
                    spikes.append(
                        {
                            "pos": target_pos,
                            "kind": kind,
                            "nll": round(val, 3),
                            "prev": tokenizer.decode(ids[max(0, target_pos - 4) : target_pos], skip_special_tokens=False),
                            "target": tokenizer.decode([ids[target_pos]], skip_special_tokens=False),
                        }
                    )
            total_sum += row_sum
            total_cnt += row_cnt

            if gname == "onpolicy_pa" and len(tokenized_for_pack) < 2 and len(ids) <= 10500:
                tokenized_for_pack.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
                unpacked_ref_nlls.append(row_sum)
                unpacked_ref_counts.append(row_cnt)

        report["groups"][gname] = {
            "n_rows": len(grows),
            "mean_nll": round(total_sum / max(total_cnt, 1), 4),
            "trained_tokens": total_cnt,
            "by_span": {
                k: {"mean_nll": round(span_sum[k] / span_cnt[k], 4), "tokens": span_cnt[k]}
                for k in sorted(span_cnt.keys())
            },
        }
        spikes.sort(key=lambda x: x["nll"], reverse=True)
        report["top_spikes"][gname] = spikes[:20]

    if len(tokenized_for_pack) == 2:
        cat_ids = tokenized_for_pack[0]["input_ids"] + tokenized_for_pack[1]["input_ids"]
        seq_lens = [len(tokenized_for_pack[0]["input_ids"]), len(tokenized_for_pack[1]["input_ids"])]
        p_batch = packed_collator([{"input_ids": cat_ids, "seq_lengths": seq_lens}])
        p_nll, p_valid = _score_batch(model, p_batch)
        p_sum = float(p_nll[p_valid].sum().item())
        p_cnt = int(p_valid.sum().item())
        u_sum = sum(unpacked_ref_nlls)
        u_cnt = sum(unpacked_ref_counts)
        report["packing_parity"] = {
            "seq_lengths": seq_lens,
            "unpacked_mean_nll": round(u_sum / max(u_cnt, 1), 5),
            "unpacked_tokens": u_cnt,
            "packed_mean_nll": round(p_sum / max(p_cnt, 1), 5),
            "packed_tokens": p_cnt,
            "abs_diff": round(abs(u_sum / max(u_cnt, 1) - p_sum / max(p_cnt, 1)), 5),
        }

    if is_global_main_process():
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
