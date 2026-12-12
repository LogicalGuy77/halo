"""One dataloader pair from the offline-GRPO trainer, checked before any optimizer step."""

import json
import sys
from functools import partial
from pathlib import Path

from halo.data.chat_render import render_chat_template
from halo.data.conversation import chat_template_kwargs
from halo.data.pipeline.prompt_completion import render_prompt_completions
from halo.data.turn_markers import lacks_terminator


def _render_row(row: dict, tokenizer) -> dict:
    template_kwargs = chat_template_kwargs(
        row, interleaved_thinking=False, tools_field="tools", reasoning_effort_field=None
    )
    row["prompt"], row["completions"] = render_prompt_completions(
        partial(render_chat_template, tokenizer, **template_kwargs),
        row["prompt"],
        [("completions", completion) for completion in row["completions"]],
    )
    return row


def _dataset_path(dataset) -> Path:
    if isinstance(dataset, (list, tuple)):
        dataset = dataset[0]
    return Path(str(dataset))


def _tool_role_marker(tokenizer, tools) -> str:
    call = {
        "id": "call_probe",
        "type": "function",
        "function": {"name": "terminal", "arguments": "{\"command\":\"pwd\"}"},
    }
    assistant = {"role": "assistant", "content": "", "tool_calls": [call]}
    base = [{"role": "user", "content": "q"}, assistant]
    tool = {"role": "tool", "tool_call_id": "call_probe", "name": "terminal", "content": "TOOL_ROLE_PROBE_BODY"}
    rendered_base = render_chat_template(tokenizer, base, tools=tools)
    rendered_tool = render_chat_template(tokenizer, base + [tool], tools=tools)
    if rendered_tool.startswith(rendered_base):
        extra = rendered_tool[len(rendered_base) :]
    else:
        extra = rendered_tool
    head, _, _tail = extra.partition("TOOL_ROLE_PROBE_BODY")
    return head.strip()


def _decode_row(tokenizer, prompt_ids, prompt_mask, completion_ids, completion_mask) -> tuple[str, str]:
    prompt_tokens = [token for token, keep in zip(prompt_ids, prompt_mask, strict=True) if int(keep) == 1]
    completion_tokens = [token for token, keep in zip(completion_ids, completion_mask, strict=True) if int(keep) == 1]
    return (
        tokenizer.decode(prompt_tokens, skip_special_tokens=False),
        tokenizer.decode(completion_tokens, skip_special_tokens=False),
    )


def assert_dataloader_pair(trainer, tokenizer, script_args) -> None:
    rows = [
        json.loads(line)
        for line in _dataset_path(script_args.dataset).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    source = next(
        row
        for row in rows
        if any(message.get("reasoning_content") and message.get("tool_calls") for message in row["completions"][0])
    )
    rendered = _render_row(dict(source), tokenizer)
    rendered_completion = rendered["completions"][0]
    reasoning = next(
        message["reasoning_content"] for message in source["completions"][0] if message.get("reasoning_content")
    )
    tool_name = source["completions"][0][0]["tool_calls"][0]["function"]["name"]
    snippet = reasoning.strip()[:80]
    tools = source.get("tools")
    marker = _tool_role_marker(tokenizer, tools)

    batch = next(iter(trainer.get_train_dataloader()))
    prompt_ids = batch["prompt_input_ids"][0].tolist()
    prompt_mask = batch["prompt_attention_mask"][0].tolist()
    completion_ids = batch["completion_input_ids"][0].tolist()
    completion_mask = batch["completion_attention_mask"][0].tolist()
    prompt_text, completion_text = _decode_row(tokenizer, prompt_ids, prompt_mask, completion_ids, completion_mask)
    sys.stdout.write("SMOKE_PAIR_PROMPT:\n" + prompt_text + "\n")
    sys.stdout.write("SMOKE_PAIR_COMPLETION:\n" + completion_text + "\n")
    sys.stdout.flush()

    cap = int(trainer.args.max_completion_length)
    eos_ids = frozenset() if tokenizer.eos_token_id is None else frozenset([tokenizer.eos_token_id])
    n_trunc = 0
    n_tool = 0
    n_no_eos = 0
    n_reason = 0
    dataset = trainer.train_dataset
    for index in range(len(dataset)):
        ids = list(dataset[index]["completion_input_ids"])
        if len(ids) >= cap:
            n_trunc += 1
        if lacks_terminator(ids, tokenizer, eos_ids):
            n_no_eos += 1
        text = tokenizer.decode(ids, skip_special_tokens=False)
        if marker and marker in text:
            n_tool += 1
        if snippet and snippet in text:
            n_reason += 1

    rendered_ok = snippet in rendered_completion and tool_name in rendered_completion and marker not in rendered_completion
    checks = {
        "tool_role_in_completion": n_tool,
        "missing_eos": n_no_eos,
        "truncated_completions": n_trunc,
        "completions_containing_reasoning_snippet": n_reason,
        "rendered_source_keeps_reasoning_and_tool_call": rendered_ok,
        "tool_role_marker": marker,
        "max_completion_length": cap,
        "n_rows": len(dataset),
    }
    sys.stdout.write("SMOKE_CHECKS " + json.dumps(checks) + "\n")
    sys.stdout.flush()
    if n_tool or n_no_eos or n_trunc or n_reason == 0 or not rendered_ok:
        sys.stdout.write("SMOKE_FAIL rendered_completion:\n" + rendered_completion + "\n")
        sys.stdout.flush()
        raise SystemExit(3)
