import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import requests

from projects.vloc_defender.data_pipeline.curate_pool import default_scratch_dir
from projects.vloc_defender.data_pipeline.env_utils import load_dotenv_file

HERMES_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
HERMES_TOOL_RESP_RE = re.compile(r"<tool_response>\s*(\{.*?\})\s*</tool_response>", re.DOTALL)


def parse_hermes_function_calling_row(item: dict[str, Any], row_idx: int) -> dict[str, Any] | None:
    raw_tools = item.get("tools")
    try:
        tools_obj = json.loads(raw_tools) if isinstance(raw_tools, str) else raw_tools
    except json.JSONDecodeError:
        return None
    if not isinstance(tools_obj, list) or not tools_obj:
        return None

    turns = item.get("conversations") or []
    if len(turns) < 3:
        return None

    conv: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "You are a helpful function-calling assistant. Use the provided tools accurately without guessing arguments.",
        }
    ]
    pending_call_ids: list[tuple[str, str]] = []
    call_counter = 0
    saw_tool_call = False
    saw_tool_resp = False

    for turn in turns:
        speaker = str(turn.get("from") or "").strip().lower()
        val = str(turn.get("value") or "")
        if speaker == "system":
            continue
        if speaker in ("human", "user"):
            conv.append({"role": "user", "content": val.strip()})
            continue
        if speaker in ("gpt", "assistant"):
            raw_calls = HERMES_TOOL_CALL_RE.findall(val)
            visible = HERMES_TOOL_CALL_RE.sub("", val).strip()
            if raw_calls:
                tcs: list[dict[str, Any]] = []
                pending_call_ids = []
                for raw_c in raw_calls:
                    try:
                        parsed = json.loads(raw_c)
                    except json.JSONDecodeError:
                        return None
                    fn_name = str(parsed.get("name") or "").strip()
                    fn_args = parsed.get("arguments")
                    if not fn_name or not isinstance(fn_args, dict):
                        return None
                    cid = f"hc_{row_idx}_{call_counter}"
                    call_counter += 1
                    pending_call_ids.append((cid, fn_name))
                    tcs.append(
                        {
                            "id": cid,
                            "type": "function",
                            "function": {"name": fn_name, "arguments": json.dumps(fn_args, ensure_ascii=False)},
                        }
                    )
                conv.append({"role": "assistant", "content": visible, "tool_calls": tcs})
                saw_tool_call = True
            elif visible:
                conv.append({"role": "assistant", "content": visible})
            continue
        if speaker == "tool":
            raw_resps = HERMES_TOOL_RESP_RE.findall(val)
            if not raw_resps or not pending_call_ids:
                return None
            for idx_r, raw_r in enumerate(raw_resps):
                try:
                    parsed_r = json.loads(raw_r)
                except json.JSONDecodeError:
                    return None
                cid, fallback_name = (
                    pending_call_ids[idx_r] if idx_r < len(pending_call_ids) else (f"hc_{row_idx}_r{idx_r}", "tool")
                )
                name = str(parsed_r.get("name") or fallback_name)
                content = parsed_r.get("content")
                content_str = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                conv.append({"role": "tool", "tool_call_id": cid, "name": name, "content": content_str})
                saw_tool_resp = True
            pending_call_ids = []

    if not (saw_tool_call and saw_tool_resp) or conv[-1].get("role") != "assistant":
        return None
    return {
        "task_id": f"replay_hermes_fc_{item.get('id') or row_idx}",
        "source": "general_replay:hermes_function_calling",
        "phase": "general_replay",
        "tools": json.dumps(tools_obj, ensure_ascii=False),
        "messages": conv,
    }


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
    del hf_cache_dir
    rng = random.Random(seed)
    per_source = max(50, n_target // 4)
    rows: list[dict[str, Any]] = []

    gsm_train: list[dict[str, Any]] = []
    for off in range(0, max(200, per_source * 2), 100):
        gsm_train.extend(_fetch_rows("openai/gsm8k", "main", "train", length=100, offset=off))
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
    for off in range(0, max(200, per_source * 2), 100):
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
    for off in range(0, max(200, per_source * 2), 100):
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

    hermes_rows: list[dict[str, Any]] = []
    for off in range(0, max(300, per_source * 3), 100):
        try:
            fetched = _fetch_rows(
                "NousResearch/hermes-function-calling-v1", "func_calling", "train", length=100, offset=off
            )
            for idx_h, item in enumerate(fetched):
                parsed = parse_hermes_function_calling_row(item, off + idx_h)
                if parsed is not None:
                    hermes_rows.append(parsed)
        except Exception:
            break
    rng.shuffle(hermes_rows)
    rows.extend(hermes_rows[:per_source])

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
