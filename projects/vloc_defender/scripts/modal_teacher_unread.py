import modal

from projects.vloc_defender.scripts import modal_phase4 as phase4

app = modal.App("inkling-vloc-teacher-unread")


@app.function(
    image=phase4.vllm_image,
    cpu=8,
    memory=32768,
    volumes={"/mnt/halo": phase4.volume},
    secrets=[phase4.hf_secret, modal.Secret.from_local_environ(["NEBIUS_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY"])],
    timeout=3 * 3600,
)
def roll(
    n_tasks: int = 400,
    teacher_model: str = "z-ai/glm-5.3",
    api_base: str = "https://openrouter.ai/api/v1",
    workers: int = 8,
    out_name: str = "",
    exclude_jsonl: str = "",
) -> dict:
    return phase4.roll_teacher_misses.local(
        n_tasks, teacher_model, api_base, workers, True, out_name, exclude_jsonl
    )


@app.function(
    image=phase4.vllm_image,
    cpu=2,
    memory=4096,
    volumes={"/mnt/halo": phase4.volume},
    timeout=600,
)
def keep_successful_done() -> int:
    import json
    from pathlib import Path

    out_dir = Path("/mnt/halo/sft_search/teacher_unread")
    kept_ids = []
    jsonl = out_dir / "search_sft.jsonl"
    if jsonl.is_file():
        kept_ids = [
            json.loads(line).get("alpha_id")
            for line in jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    (out_dir / "done.json").write_text(json.dumps(sorted(i for i in kept_ids if i)), encoding="utf-8")
    phase4.volume.commit()
    return len(kept_ids)


@app.local_entrypoint()
def main(
    n_tasks: int = 400,
    teacher_model: str = "z-ai/glm-5.3",
    api_base: str = "https://openrouter.ai/api/v1",
    workers: int = 8,
    reset_done: bool = False,
    out_name: str = "",
    exclude_jsonl: str = "",
) -> None:
    if reset_done:
        print("KEPT_DONE", keep_successful_done.remote())
    result = roll.remote(n_tasks, teacher_model, api_base, workers, out_name, exclude_jsonl)
    print(result)
