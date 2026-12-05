import argparse
import ast
import json
import math
import os
import random
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from huggingface_hub import hf_hub_download
from tqdm import tqdm

from projects.vloc_defender.data_pipeline.curate_pool import default_scratch_dir
from projects.vloc_defender.data_pipeline.env_utils import load_dotenv_file

BFCL_CLASS_TO_DOC = {
    "GorillaFileSystem": "multi_turn_func_doc/gorilla_file_system.json",
    "MathAPI": "multi_turn_func_doc/math_api.json",
    "MessageAPI": "multi_turn_func_doc/message_api.json",
    "TwitterAPI": "multi_turn_func_doc/posting_api.json",
    "PostingAPI": "multi_turn_func_doc/posting_api.json",
    "TicketAPI": "multi_turn_func_doc/ticket_api.json",
    "TradingBot": "multi_turn_func_doc/trading_bot.json",
    "TravelAPI": "multi_turn_func_doc/travel_booking.json",
    "TravelBooking": "multi_turn_func_doc/travel_booking.json",
    "VehicleControlAPI": "multi_turn_func_doc/vehicle_control.json",
    "VehicleControl": "multi_turn_func_doc/vehicle_control.json",
}

SUPPORTED_IFEVAL_INSTRUCTIONS = frozenset(
    {
        "punctuation:no_comma",
        "detectable_format:json_format",
        "detectable_format:number_bullet_lists",
        "detectable_format:number_highlighted_sections",
        "detectable_format:title",
        "detectable_format:multiple_sections",
        "detectable_content:number_placeholders",
        "detectable_content:postscript",
        "keywords:existence",
        "keywords:forbidden_words",
        "keywords:frequency",
        "length_constraints:number_words",
        "length_constraints:number_paragraphs",
        "length_constraints:number_sentences",
        "change_case:english_capital",
        "change_case:english_lowercase",
        "change_case:capital_word_frequency",
        "startend:quotation",
        "startend:end_checker",
        "combination:repeat_prompt",
    }
)

GSM_HASH_RE = re.compile(r"\x23{4}\s*([-+]?\d[\d,]*(?:\.\d+)?)")
BOXED_NUM_RE = re.compile(r"\\boxed\{([-+]?\d[\d,]*(?:\.\d+)?)\}")
FINAL_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
MMLU_ANS_RE = re.compile(
    r"(?:answer\s*(?:is|:)\s*\(?([A-J])\)?|\\boxed\{([A-J])\}|\*\*([A-J])\*\*)",
    re.IGNORECASE,
)


def _compare_relation(actual: int, target: int, relation: str) -> bool:
    rel = (relation or "at least").strip().lower()
    if rel in ("less than", "<"):
        return actual < target
    if rel in ("at most", "<="):
        return actual <= target
    if rel in ("exact", "equal to", "=="):
        return actual == target
    return actual >= target


def check_ifeval_instruction(inst_id: str, response: str, kwargs: dict[str, Any]) -> bool:
    text = response or ""
    stripped = text.strip()
    if not stripped:
        return False

    if inst_id == "punctuation:no_comma":
        return "," not in text

    if inst_id == "detectable_format:json_format":
        candidate = stripped
        fence = re.search(r"```(?:json)?\s*(.*?)```", candidate, re.DOTALL | re.IGNORECASE)
        if fence:
            candidate = fence.group(1).strip()
        try:
            json.loads(candidate)
            return True
        except ValueError:
            return False

    if inst_id == "detectable_format:number_bullet_lists":
        bullets = len(re.findall(r"(?m)^\s*(?:\*|-)\s+\S+", text))
        return bullets == int(kwargs.get("num_bullets") or 0)

    if inst_id == "detectable_format:number_highlighted_sections":
        highlights = len(re.findall(r"\*[^*\n]+\*", text))
        return highlights >= int(kwargs.get("num_highlights") or 1)

    if inst_id == "detectable_format:title":
        return bool(re.search(r"<<[^>\n]+>>", text))

    if inst_id == "detectable_format:multiple_sections":
        spl = str(kwargs.get("section_spliter") or "SECTION")
        num_sec = int(kwargs.get("num_sections") or 1)
        found = len(re.findall(rf"\b{re.escape(spl)}\s+\d+\b", text, re.IGNORECASE))
        return found >= num_sec

    if inst_id == "detectable_content:number_placeholders":
        placeholders = len(re.findall(r"\[[^\[\]\n]+\]", text))
        return placeholders >= int(kwargs.get("num_placeholders") or 1)

    if inst_id == "detectable_content:postscript":
        marker = str(kwargs.get("postscript_marker") or "P.S.")
        return marker.lower() in text.lower()

    if inst_id == "keywords:existence":
        kws = kwargs.get("keywords") or []
        low = text.lower()
        return all(str(k).lower() in low for k in kws)

    if inst_id == "keywords:forbidden_words":
        bad = kwargs.get("forbidden_words") or []
        low = text.lower()
        return all(not re.search(rf"\b{re.escape(str(w).lower())}\b", low) for w in bad)

    if inst_id == "keywords:frequency":
        kw = str(kwargs.get("keyword") or "").lower()
        freq = int(kwargs.get("frequency") or 0)
        rel = str(kwargs.get("relation") or "at least")
        cnt = len(re.findall(rf"\b{re.escape(kw)}\b", text.lower())) if kw else 0
        return _compare_relation(cnt, freq, rel)

    if inst_id == "length_constraints:number_words":
        words = len(re.findall(r"\b\w+\b", text))
        return _compare_relation(words, int(kwargs.get("num_words") or 0), str(kwargs.get("relation") or "at least"))

    if inst_id == "length_constraints:number_paragraphs":
        paras = [p for p in re.split(r"\s*\*\*\*\s*|\n\s*\n", stripped) if p.strip()]
        return len(paras) == int(kwargs.get("num_paragraphs") or 1)

    if inst_id == "length_constraints:number_sentences":
        sents = [s for s in re.split(r"[.!?]+(?:\s+|$)", stripped) if s.strip()]
        return _compare_relation(
            len(sents),
            int(kwargs.get("num_sentences") or 0),
            str(kwargs.get("relation") or "at least"),
        )

    if inst_id == "change_case:english_capital":
        letters = [ch for ch in text if ch.isalpha()]
        return bool(letters) and all(ch.isupper() for ch in letters)

    if inst_id == "change_case:english_lowercase":
        letters = [ch for ch in text if ch.isalpha()]
        return bool(letters) and all(ch.islower() for ch in letters)

    if inst_id == "change_case:capital_word_frequency":
        cap_words = len(re.findall(r"\b[A-Z]{2,}\b", text))
        return _compare_relation(
            cap_words,
            int(kwargs.get("capital_frequency") or 0),
            str(kwargs.get("capital_relation") or "at least"),
        )

    if inst_id == "startend:quotation":
        return len(stripped) >= 2 and stripped.startswith('"') and stripped.endswith('"')

    if inst_id == "startend:end_checker":
        phrase = str(kwargs.get("end_phrase") or "").strip()
        return stripped.lower().endswith(phrase.lower())

    if inst_id == "combination:repeat_prompt":
        prompt_to_repeat = str(kwargs.get("prompt_to_repeat") or "").strip()
        return bool(prompt_to_repeat) and stripped.lower().startswith(prompt_to_repeat.lower())

    return False


def grade_ifeval_item(response: str, instruction_ids: list[str], kwargs_list: list[dict[str, Any]]) -> dict[str, Any]:
    outcomes = [
        check_ifeval_instruction(iid, response, kwargs_list[idx] if idx < len(kwargs_list) else {})
        for idx, iid in enumerate(instruction_ids)
    ]
    strict_pass = bool(outcomes) and all(outcomes)
    inst_acc = sum(1 for ok in outcomes if ok) / len(outcomes) if outcomes else 0.0
    return {"passed": strict_pass, "instruction_accuracy": round(inst_acc, 4)}


def extract_gsm8k_number(text: str) -> float | None:
    if not text:
        return None
    m_hash = GSM_HASH_RE.search(text)
    if m_hash:
        return float(m_hash.group(1).replace(",", ""))
    m_box = BOXED_NUM_RE.search(text)
    if m_box:
        return float(m_box.group(1).replace(",", ""))
    matches = FINAL_NUM_RE.findall(text)
    if not matches:
        return None
    return float(matches[-1].replace(",", ""))


def grade_gsm8k_item(response: str, reference_answer: str) -> bool:
    pred = extract_gsm8k_number(response)
    gold = extract_gsm8k_number(reference_answer)
    if pred is None or gold is None:
        return False
    return math.isclose(pred, gold, rel_tol=1e-5, abs_tol=1e-4)


def extract_mmlu_choice(response: str) -> str:
    if not response:
        return ""
    matches = list(MMLU_ANS_RE.finditer(response))
    if matches:
        last = matches[-1]
        for grp in last.groups():
            if grp:
                return grp.upper()
    tail = re.findall(r"\b([A-J])\b", response[-120:])
    return tail[-1].upper() if tail else ""


def grade_mmlu_pro_item(response: str, gold_letter: str) -> bool:
    pred = extract_mmlu_choice(response)
    return bool(pred) and pred == gold_letter.strip().upper()


def _normalize_bfcl_schema_node(node: Any) -> Any:
    if isinstance(node, dict):
        converted: dict[str, Any] = {}
        for k, v in node.items():
            if k == "type" and v == "dict":
                converted[k] = "object"
            elif k == "type" and v == "float":
                converted[k] = "number"
            elif k == "type" and v == "tuple":
                converted[k] = "array"
            else:
                converted[k] = _normalize_bfcl_schema_node(v)
        return converted
    if isinstance(node, list):
        return [_normalize_bfcl_schema_node(x) for x in node]
    return node


def bfcl_doc_to_openai_tool(func_doc: dict[str, Any]) -> dict[str, Any]:
    params = _normalize_bfcl_schema_node(func_doc.get("parameters") or {"type": "object", "properties": {}})
    return {
        "type": "function",
        "function": {
            "name": func_doc["name"],
            "description": func_doc.get("description", ""),
            "parameters": params,
        },
    }


def parse_bfcl_ground_truth_call(call_expr: str, param_order: list[str] | None = None) -> tuple[str, dict[str, Any]]:
    tree = ast.parse(call_expr.strip(), mode="eval")
    if not isinstance(tree.body, ast.Call):
        raise ValueError(f"Expected call expression: {call_expr}")
    fn_node = tree.body.func
    fn_name = fn_node.id if isinstance(fn_node, ast.Name) else getattr(fn_node, "attr", "")
    args_dict: dict[str, Any] = {}
    p_names = param_order or []
    for idx, pos_arg in enumerate(tree.body.args):
        key = p_names[idx] if idx < len(p_names) else f"_pos_{idx}"
        args_dict[key] = ast.literal_eval(pos_arg)
    for kw in tree.body.keywords:
        if kw.arg is not None:
            args_dict[kw.arg] = ast.literal_eval(kw.value)
    return fn_name, args_dict


def _canonicalize_val(val: Any) -> Any:
    if isinstance(val, str):
        return val.strip().strip("./")
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return round(float(val), 5)
    if isinstance(val, list):
        return [_canonicalize_val(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _canonicalize_val(v) for k, v in sorted(val.items())}
    return val


def grade_bfcl_turn_calls(
    predicted_calls: list[dict[str, Any]],
    gt_call_strings: list[str],
    param_orders_by_fn: dict[str, list[str]],
) -> bool:
    if len(predicted_calls) != len(gt_call_strings):
        return False
    for pred, gt_str in zip(predicted_calls, gt_call_strings, strict=True):
        pred_name = str(pred.get("name") or "")
        gt_name, gt_args = parse_bfcl_ground_truth_call(gt_str, param_orders_by_fn.get(pred_name))
        if pred_name != gt_name:
            return False
        raw_pred_args = pred.get("arguments") or {}
        if isinstance(raw_pred_args, str):
            try:
                pred_args = json.loads(raw_pred_args)
            except ValueError:
                return False
        elif isinstance(raw_pred_args, dict):
            pred_args = raw_pred_args
        else:
            return False
        for k, expected_v in gt_args.items():
            if k not in pred_args:
                return False
            if _canonicalize_val(pred_args[k]) != _canonicalize_val(expected_v):
                return False
    return True


def _fetch_hf_rows(dataset: str, config: str, split: str, length: int = 100, offset: int = 0) -> list[dict[str, Any]]:
    resp = requests.get(
        "https://datasets-server.huggingface.co/rows",
        params={"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length},
        timeout=30,
    )
    resp.raise_for_status()
    return [r["row"] for r in resp.json().get("rows", []) if "row" in r]


def build_or_load_general_slice(
    cache_path: Path,
    *,
    hf_cache_dir: Path,
    n_per_task: int = 50,
    seed: int = 42,
) -> list[dict[str, Any]]:
    if cache_path.is_file():
        return [json.loads(ln) for ln in cache_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    rng = random.Random(seed)
    items: list[dict[str, Any]] = []

    ifeval_pool: list[dict[str, Any]] = []
    for off in (0, 100, 200):
        for row in _fetch_hf_rows("google/IFEval", "default", "train", length=100, offset=off):
            iids = row.get("instruction_id_list") or []
            if iids and all(i in SUPPORTED_IFEVAL_INSTRUCTIONS for i in iids):
                clean_kw = [{k: v for k, v in (d or {}).items() if v is not None} for d in (row.get("kwargs") or [])]
                ifeval_pool.append(
                    {
                        "item_id": f"ifeval_{row['key']}",
                        "suite": "ifeval",
                        "prompt": row["prompt"],
                        "instruction_ids": iids,
                        "kwargs": clean_kw,
                    }
                )
        if len(ifeval_pool) >= n_per_task * 2:
            break
    rng.shuffle(ifeval_pool)
    items.extend(ifeval_pool[:n_per_task])

    gsm_rows = _fetch_hf_rows("openai/gsm8k", "main", "test", length=max(100, n_per_task * 2), offset=0)
    rng.shuffle(gsm_rows)
    for idx, row in enumerate(gsm_rows[:n_per_task]):
        items.append(
            {
                "item_id": f"gsm8k_{idx:03d}",
                "suite": "gsm8k",
                "question": row["question"],
                "answer": row["answer"],
            }
        )

    mmlu_rows = _fetch_hf_rows("TIGER-Lab/MMLU-Pro", "default", "test", length=max(100, n_per_task * 2), offset=0)
    rng.shuffle(mmlu_rows)
    for row in mmlu_rows[:n_per_task]:
        items.append(
            {
                "item_id": f"mmlu_pro_{row['question_id']}",
                "suite": "mmlu_pro",
                "question": row["question"],
                "options": row["options"],
                "answer": row["answer"],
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

    bfcl_pool: list[dict[str, Any]] = []
    for bid, q_obj in sorted(q_by_id.items()):
        if bid not in a_by_id:
            continue
        classes = q_obj.get("involved_classes") or []
        if not classes or any(c not in docs_by_class for c in classes):
            continue
        seen_fns: dict[str, dict[str, Any]] = {}
        for c in classes:
            for fdoc in docs_by_class[c]:
                seen_fns[fdoc["name"]] = fdoc
        bfcl_pool.append(
            {
                "item_id": f"bfcl_{bid}",
                "suite": "bfcl_multi_turn",
                "initial_config": q_obj.get("initial_config") or {},
                "turns": q_obj["question"],
                "ground_truth": a_by_id[bid]["ground_truth"],
                "func_docs": list(seen_fns.values()),
            }
        )
    rng.shuffle(bfcl_pool)
    items.extend(bfcl_pool[:n_per_task])

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    return items


def _chat_completion(
    endpoint: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: int = 120,
) -> dict[str, Any]:
    resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def evaluate_single_general_item(
    item: dict[str, Any],
    *,
    endpoint: str,
    headers: dict[str, str],
    model: str,
    seed: int,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    suite = item["suite"]
    base_kwargs: dict[str, Any] = {}
    if reasoning_effort:
        base_kwargs["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}

    if suite == "ifeval":
        body = _chat_completion(
            endpoint,
            headers,
            {
                "model": model,
                "messages": [{"role": "user", "content": item["prompt"]}],
                "temperature": 0.0,
                "max_tokens": 2048,
                "seed": seed,
                **base_kwargs,
            },
        )
        content = str(body["choices"][0]["message"].get("content") or "")
        res = grade_ifeval_item(content, item["instruction_ids"], item["kwargs"])
        return {"item_id": item["item_id"], "suite": suite, "score": 1.0 if res["passed"] else 0.0, **res}

    if suite == "gsm8k":
        prompt = f"Solve the following math problem step by step and end with '\x23\x23\x23\x23 <number>'.\n\n{item['question']}"
        body = _chat_completion(
            endpoint,
            headers,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 2048,
                "seed": seed,
                **base_kwargs,
            },
        )
        content = str(body["choices"][0]["message"].get("content") or "")
        ok = grade_gsm8k_item(content, item["answer"])
        return {"item_id": item["item_id"], "suite": suite, "score": 1.0 if ok else 0.0, "passed": ok}

    if suite == "mmlu_pro":
        letters = "ABCDEFGHIJ"
        opts = "\n".join(f"({letters[i]}) {opt}" for i, opt in enumerate(item["options"][:10]))
        prompt = f"{item['question']}\n\nOptions:\n{opts}\n\nThink briefly and finish with 'Answer: <LETTER>'."
        body = _chat_completion(
            endpoint,
            headers,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 2048,
                "seed": seed,
                **base_kwargs,
            },
        )
        content = str(body["choices"][0]["message"].get("content") or "")
        ok = grade_mmlu_pro_item(content, item["answer"])
        return {"item_id": item["item_id"], "suite": suite, "score": 1.0 if ok else 0.0, "passed": ok}

    if suite == "bfcl_multi_turn":
        tools = [bfcl_doc_to_openai_tool(d) for d in item["func_docs"]]
        param_orders = {
            d["name"]: list((d.get("parameters") or {}).get("properties", {}).keys()) for d in item["func_docs"]
        }
        conv: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are a precise tool-calling assistant. Invoke the provided functions with exact argument "
                    f"names and values to fulfill each user request. Initial state: {json.dumps(item['initial_config'])}"
                ),
            }
        ]
        turn_passes: list[bool] = []
        for t_idx, user_msgs in enumerate(item["turns"]):
            if t_idx >= len(item["ground_truth"]):
                break
            for u_m in user_msgs:
                conv.append({"role": u_m.get("role", "user"), "content": u_m.get("content", "")})

            emitted_calls: list[dict[str, Any]] = []
            for _ in range(4):
                body = _chat_completion(
                    endpoint,
                    headers,
                    {
                        "model": model,
                        "messages": conv,
                        "tools": tools,
                        "tool_choice": "auto",
                        "temperature": 0.0,
                        "max_tokens": 1024,
                        "seed": seed,
                        **base_kwargs,
                    },
                )
                msg = body["choices"][0]["message"]
                tcs = msg.get("tool_calls") or []
                conv.append(
                    {"role": "assistant", "content": msg.get("content") or "", **({"tool_calls": tcs} if tcs else {})}
                )
                if not tcs:
                    break
                for c_i, tc in enumerate(tcs):
                    fn = tc.get("function") or {}
                    emitted_calls.append({"name": fn.get("name", ""), "arguments": fn.get("arguments", "{}")})
                    conv.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id") or f"t_{t_idx}_{c_i}",
                            "name": fn.get("name", ""),
                            "content": json.dumps({"status": "success"}),
                        }
                    )

            t_ok = grade_bfcl_turn_calls(emitted_calls, item["ground_truth"][t_idx], param_orders)
            turn_passes.append(t_ok)

        turn_acc = sum(1 for x in turn_passes if x) / len(turn_passes) if turn_passes else 0.0
        return {
            "item_id": item["item_id"],
            "suite": suite,
            "score": round(turn_acc, 4),
            "passed": bool(turn_passes) and all(turn_passes),
        }

    raise ValueError(f"Unknown suite: {suite}")


def summarize_general_results(
    records: list[dict[str, Any]],
    *,
    baseline_summary: dict[str, Any] | None = None,
    max_regression_drop: float = 0.01,
) -> dict[str, Any]:
    by_suite: dict[str, list[float]] = {}
    for rec in records:
        by_suite.setdefault(rec["suite"], []).append(float(rec["score"]))

    suite_scores = {s: round(statistics.mean(vals), 4) for s, vals in sorted(by_suite.items()) if vals}
    overall = round(statistics.mean(suite_scores.values()), 4) if suite_scores else 0.0
    out: dict[str, Any] = {
        "n_items": len(records),
        "suite_scores": suite_scores,
        "overall_score": overall,
    }
    if baseline_summary is not None:
        base_overall = float(baseline_summary.get("overall_score", 0.0))
        delta = round(overall - base_overall, 4)
        out["baseline_overall_score"] = base_overall
        out["delta_vs_baseline"] = delta
        out["step4_gate_passed"] = bool(delta > -max_regression_drop)
    return out


def main() -> None:
    load_dotenv_file()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--slice-jsonl", type=Path, default=None)
    parser.add_argument("--baseline-json", type=Path, default=None)
    parser.add_argument("--api-base", type=str, default=os.environ.get("VLLM_SERVER_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--api-key", type=str, default=os.environ.get("VLLM_API_KEY"))
    parser.add_argument("--n-per-suite", type=int, default=50)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--reasoning-effort", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    scratch = default_scratch_dir()
    slice_path = args.slice_jsonl or (scratch / "eval_slices" / "step4_general_200.jsonl")
    items = build_or_load_general_slice(
        slice_path,
        hf_cache_dir=scratch / "hf_cache",
        n_per_task=args.n_per_suite,
        seed=args.seed,
    )

    base = args.api_base.rstrip("/")
    endpoint = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    records: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(
                evaluate_single_general_item,
                it,
                endpoint=endpoint,
                headers=headers,
                model=args.model,
                seed=args.seed,
                reasoning_effort=args.reasoning_effort,
            )
            for it in items
        ]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Step-4 General Eval (200)"):
            records.append(fut.result())

    baseline_obj = None
    if args.baseline_json and args.baseline_json.is_file():
        baseline_obj = json.loads(args.baseline_json.read_text(encoding="utf-8"))

    summary = summarize_general_results(records, baseline_summary=baseline_obj)
    summary["model"] = args.model
    summary["wall_time_s"] = round(time.perf_counter() - started, 2)

    (args.output_dir / "general_records.jsonl").write_text(
        "\n".join(json.dumps(r) for r in sorted(records, key=lambda x: x["item_id"])) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "general_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sys.stdout.write(str(json.dumps(summary, indent=2)) + "\n")


if __name__ == "__main__":
    main()
