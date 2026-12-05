import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import requests
from huggingface_hub import hf_hub_download

from projects.vloc_defender.data_pipeline.curate_pool import default_scratch_dir
from projects.vloc_defender.data_pipeline.env_utils import load_dotenv_file
from projects.vloc_defender.eval.eval_general import (
    BFCL_CLASS_TO_DOC,
    bfcl_doc_to_openai_tool,
    parse_bfcl_ground_truth_call,
)


def _fetch_rows(dataset: str, config: str, split: str, length: int = 100, offset: int = 0) -> list[dict[str, Any]]:
    resp = requests.get(
        "https://datasets-server.huggingface.co/rows",
        params={"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length},
        timeout=30,
    )
    resp.raise_for_status()
    return [r["row"] for r in resp.json().get("rows", []) if "row" in r]


def build_general_replay_pool(
    output_path: Path,
    *,
    hf_cache_dir: Path,
    n_target: int = 400,
    seed: int = 1337,
) -> dict[str, Any]:
    rng = random.Random(seed)
    per_source = max(50, n_target // 4)
    rows: list[dict[str, Any]] = []

    gsm_train = _fetch_rows("openai/gsm8k", "main", "train", length=min(100, per_source), offset=0)
    if len(gsm_train) < per_source:
        gsm_train.extend(_fetch_rows("openai/gsm8k", "main", "train", length=min(100, per_source), offset=100))
    rng.shuffle(gsm_train)
    for idx, r in enumerate(gsm_train[:per_source]):
        rows.append(
            {
                "task_id": f"replay_gsm8k_{idx:04d}",
                "source": "general_replay:gsm8k_train",
                "phase": "general_replay",
                "tools": None,
                "messages": [
                    {"role": "user", "content": r["question"]},
                    {"role": "assistant", "content": r["answer"]},
                ],
            }
        )

    coding_rows: list[dict[str, Any]] = []
    for off in (0, 100):
        try:
            fetched = _fetch_rows("ise-uiuc/Magicoder-OSS-Instruct-75K", "default", "train", length=100, offset=off)
            for item in fetched:
                prob = str(item.get("problem") or "").strip()
                sol = str(item.get("solution") or "").strip()
                if prob and sol and len(prob) + len(sol) <= 12000:
                    coding_rows.append(
                        {
                            "lang": str(item.get("lang") or "code"),
                            "messages": [
                                {"role": "user", "content": prob},
                                {"role": "assistant", "content": sol},
                            ],
                        }
                    )
        except Exception:
            break
    rng.shuffle(coding_rows)
    for idx, item in enumerate(coding_rows[:per_source]):
        rows.append(
            {
                "task_id": f"replay_code_{idx:04d}",
                "source": f"general_replay:magicoder_oss:{item['lang']}",
                "phase": "general_replay",
                "tools": None,
                "messages": item["messages"],
            }
        )

    instruct_rows: list[list[dict[str, Any]]] = []
    for off in (0, 100):
        try:
            fetched = _fetch_rows("HuggingFaceH4/ultrachat_200k", "default", "train_sft", length=100, offset=off)
            for item in fetched:
                msgs = item.get("messages") or []
                if len(msgs) >= 2 and all(m.get("role") in ("user", "assistant") for m in msgs[:4]):
                    instruct_rows.append(msgs[:4])
        except Exception:
            break
    rng.shuffle(instruct_rows)
    for idx, msgs in enumerate(instruct_rows[:per_source]):
        rows.append(
            {
                "task_id": f"replay_instruct_{idx:04d}",
                "source": "general_replay:ultrachat_sft",
                "phase": "general_replay",
                "tools": None,
                "messages": msgs,
            }
        )

    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None
    q_path = hf_hub_download(
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "BFCL_v3_multi_turn_base.json",
        repo_type="dataset",
        cache_dir=str(hf_cache_dir),
        token=token,
    )
    a_path = hf_hub_download(
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "possible_answer/BFCL_v3_multi_turn_base.json",
        repo_type="dataset",
        cache_dir=str(hf_cache_dir),
        token=token,
    )
    docs_by_class: dict[str, list[dict[str, Any]]] = {}
    for cls_name, rel_doc in BFCL_CLASS_TO_DOC.items():
        local_doc = hf_hub_download(
            "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
            rel_doc,
            repo_type="dataset",
            cache_dir=str(hf_cache_dir),
            token=token,
        )
        with open(local_doc, encoding="utf-8") as fd:
            docs_by_class[cls_name] = [json.loads(ln) for ln in fd if ln.strip()]

    eval_reserved_rng = random.Random(42)
    q_by_id = {
        json.loads(ln)["id"]: json.loads(ln)
        for ln in Path(q_path).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    a_by_id = {
        json.loads(ln)["id"]: json.loads(ln)
        for ln in Path(a_path).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    valid_ids = [
        bid
        for bid, q_obj in sorted(q_by_id.items())
        if bid in a_by_id
        and q_obj.get("involved_classes")
        and all(c in docs_by_class for c in q_obj["involved_classes"])
    ]
    shuffled_for_eval = list(valid_ids)
    eval_reserved_rng.shuffle(shuffled_for_eval)
    eval_reserved_ids = set(shuffled_for_eval[:50])

    replay_bfcl_ids = [bid for bid in valid_ids if bid not in eval_reserved_ids]
    rng.shuffle(replay_bfcl_ids)
    for bid in replay_bfcl_ids[:per_source]:
        q_obj = q_by_id[bid]
        gt_turns = a_by_id[bid]["ground_truth"]
        seen_fns: dict[str, dict[str, Any]] = {}
        for c in q_obj["involved_classes"]:
            for fdoc in docs_by_class[c]:
                seen_fns[fdoc["name"]] = fdoc
        tools = [bfcl_doc_to_openai_tool(d) for d in seen_fns.values()]
        param_orders = {
            d["name"]: list((d.get("parameters") or {}).get("properties", {}).keys()) for d in seen_fns.values()
        }

        conv: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": f"Use the provided tools accurately. Initial state: {json.dumps(q_obj.get('initial_config') or {})}",
            }
        ]
        for t_idx, user_msgs in enumerate(q_obj["question"]):
            if t_idx >= len(gt_turns):
                break
            for um in user_msgs:
                conv.append({"role": um.get("role", "user"), "content": um.get("content", "")})
            tcs = []
            tool_replies = []
            for c_idx, call_str in enumerate(gt_turns[t_idx]):
                fn_name, fn_args = parse_bfcl_ground_truth_call(call_str, param_orders.get(call_str.split("(")[0]))
                cid = f"bfcl_{t_idx}_{c_idx}"
                tcs.append(
                    {"id": cid, "type": "function", "function": {"name": fn_name, "arguments": json.dumps(fn_args)}}
                )
                tool_replies.append(
                    {"role": "tool", "tool_call_id": cid, "name": fn_name, "content": '{"status": "ok"}'}
                )
            conv.append({"role": "assistant", "content": "", "tool_calls": tcs})
            conv.extend(tool_replies)
            conv.append({"role": "assistant", "content": "Completed the requested step."})

        rows.append(
            {
                "task_id": f"replay_bfcl_{bid}",
                "source": "general_replay:bfcl_disjoint",
                "phase": "general_replay",
                "tools": json.dumps(tools),
                "messages": conv,
            }
        )

    rng.shuffle(rows)
    final_rows = rows[:n_target]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        for row in final_rows:
            fh.write(json.dumps(row) + "\n")

    return {"replay_rows_written": len(final_rows), "output_path": str(output_path)}


def main() -> None:
    load_dotenv_file()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-jsonl", type=Path, default=None)
    parser.add_argument("--n-target", type=int, default=400)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    scratch = default_scratch_dir()
    out_path = args.output_jsonl or (scratch / "trajectories" / "general_replay_pool.jsonl")
    info = build_general_replay_pool(
        out_path,
        hf_cache_dir=scratch / "hf_cache",
        n_target=args.n_target,
        seed=args.seed,
    )
    sys.stdout.write(str(json.dumps(info, indent=2)) + "\n")


if __name__ == "__main__":
    main()
