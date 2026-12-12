import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY, CONTEXT_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter
from projects.vloc_defender.data_pipeline.reward_stage2 import (
    extract_stdout_grep_files,
    has_repetition_loop,
    score_phase_a_search,
    score_phase_b_grpo,
)
from projects.vloc_defender.env.sandbox import SYSTEM_PROMPT, TOOLS_SCHEMA, RepoSandbox
from projects.vloc_defender.env.scoring import (
    dir_module_f1,
    extract_inspected_repo_files,
    extract_inspected_source_files,
    file_f1,
    normalize_repo_path,
)

_ACTIVE_SANDBOX: ContextVar[RepoSandbox | None] = ContextVar("vloc_env_active_sandbox", default=None)
MAX_TERMINAL_CALLS = 15


def _parse_task_spec(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        return json.loads(raw)
    return {}


def _trajectory_to_trace(trajectory: Trajectory) -> list[dict[str, Any]]:
    return [m.to_dict(include_thinking=True) for m in trajectory.messages]


class VLocEnvironment(NativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 18
    requires_answer = True

    def __init__(
        self,
        zips_dir: str = "/mnt/halo/splits/phase2_train/zips",
        max_terminal_calls: int = MAX_TERMINAL_CALLS,
        max_chars: int = 2000,
        command_timeout: int = 10,
        permissive: bool = True,
        system_prompt: str | None = None,
        **kwargs: Any,
    ):
        self.zips_dir = Path(zips_dir)
        self.max_terminal_calls = int(max_terminal_calls)
        self.max_chars = int(max_chars)
        self.command_timeout = int(command_timeout)
        self.permissive = bool(permissive)
        self._sandboxes: dict[int, RepoSandbox] = {}

        def _handle_terminal(command: str, max_chars: int | None = None) -> str:
            traj = NativeToolUseEnvironment.active_trajectory()
            if traj is None:
                return "ERROR: No active episode"
            used = int(traj.info.get("vloc_terminal_calls", 0))
            if used >= self.max_terminal_calls:
                return (
                    f"ERROR: Terminal call budget exhausted ({self.max_terminal_calls}/{self.max_terminal_calls}). "
                    "Please submit your answer now."
                )
            sb = _ACTIVE_SANDBOX.get()
            if sb is None:
                return "ERROR: Sandbox unavailable"
            traj.info["vloc_terminal_calls"] = used + 1
            req_chars = self.max_chars if max_chars is None else int(max_chars)
            raw_out = sb.exec(str(command), max_chars=req_chars)
            remaining = self.max_terminal_calls - (used + 1)
            return f"{raw_out}\n[{remaining} tool-calls remaining]"

        def _handle_submit_vulnerable(ranked_files: list[str] | str) -> str:
            traj = NativeToolUseEnvironment.active_trajectory()
            if traj is None:
                return "ERROR: No active episode"
            if isinstance(ranked_files, str):
                files = [ranked_files]
            elif isinstance(ranked_files, list):
                files = [str(x) for x in ranked_files if str(x).strip()]
            else:
                files = []
            traj.info["vloc_submitted_files"] = files
            traj.info["vloc_explicit_clear"] = False
            traj.info[COMPLETED_KEY] = True
            return f"Submitted {len(files)} file(s)."

        def _handle_submit_clear() -> str:
            traj = NativeToolUseEnvironment.active_trajectory()
            if traj is None:
                return "ERROR: No active episode"
            traj.info["vloc_submitted_files"] = []
            traj.info["vloc_explicit_clear"] = True
            traj.info[COMPLETED_KEY] = True
            return "Recorded: no vulnerability found."

        registry = NativeToolRegistry()
        registry.register(
            NativeTool(
                name="terminal",
                description=TOOLS_SCHEMA[0]["function"]["description"],
                parameters=[
                    ToolParameter(name="command", type="string", description="The shell command to run", required=True),
                    ToolParameter(name="max_chars", type="integer", description="Max output chars", required=False),
                ],
                input_schema=TOOLS_SCHEMA[0]["function"]["parameters"],
                handler=_handle_terminal,
            )
        )
        registry.register(
            NativeTool(
                name="submit_vulnerable_files",
                description=TOOLS_SCHEMA[1]["function"]["description"],
                parameters=[
                    ToolParameter(
                        name="ranked_files",
                        type="array",
                        description="Ordered list of file paths, most vulnerable first",
                        required=True,
                    ),
                ],
                input_schema=TOOLS_SCHEMA[1]["function"]["parameters"],
                handler=_handle_submit_vulnerable,
            )
        )
        registry.register(
            NativeTool(
                name="submit_no_vulnerability_found",
                description=TOOLS_SCHEMA[2]["function"]["description"],
                parameters=[],
                input_schema=TOOLS_SCHEMA[2]["function"]["parameters"],
                handler=_handle_submit_clear,
            )
        )

        kwargs.setdefault("max_tool_calls_per_turn", 1)
        kwargs.setdefault("carry_reasoning", True)
        super().__init__(
            tool_registry=registry,
            system_prompt=system_prompt or SYSTEM_PROMPT,
            **kwargs,
        )

    def observation_view(self, messages: Sequence[Message]) -> list[Message]:
        return list(messages)

    def _sandbox_for(self, trajectory: Trajectory) -> RepoSandbox:
        ep_id = int(trajectory.info["episode_id"])
        sb = self._sandboxes.get(ep_id)
        if sb is None:
            ctx = trajectory.info.get(CONTEXT_KEY) or {}
            spec = _parse_task_spec(ctx.get(ANSWER_KEY))
            alpha_id = str(spec["alpha_id"])
            phase = str(spec["phase"])
            zip_name = "pre_push.zip" if phase == "a" else "post_push.zip"
            zip_path = self.zips_dir / alpha_id / zip_name
            sb = RepoSandbox(
                zip_path,
                timeout=self.command_timeout,
                default_max_chars=self.max_chars,
                permissive=self.permissive,
            )
            sb.__enter__()
            self._sandboxes[ep_id] = sb
        return sb

    @contextmanager
    def _episode_binding(self, trajectory: Trajectory) -> Iterator[None]:
        with super()._episode_binding(trajectory):
            token = _ACTIVE_SANDBOX.set(self._sandbox_for(trajectory))
            try:
                yield
            finally:
                _ACTIVE_SANDBOX.reset(token)

    def _release_episode(self, episode_id: int) -> None:
        sb = self._sandboxes.pop(int(episode_id), None)
        if sb is not None:
            sb.__exit__(None, None, None)

    def close(self) -> None:
        for sb in self._sandboxes.values():
            sb.__exit__(None, None, None)
        self._sandboxes.clear()
        super().close()

    def _finalize_text_response(self, trajectory: Trajectory, action: str, *, last_turn: bool) -> StepOutcome:
        return self._recover_empty_turn(trajectory, last_turn=last_turn)

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        outcome = super()._step_single(trajectory, action, context)
        if trajectory.info.get(COMPLETED_KEY):
            return StepOutcome(
                trajectory=outcome.trajectory,
                reward=outcome.reward,
                done=True,
                truncated=outcome.truncated,
                info=outcome.info,
            )
        return outcome

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        ctx = context or trajectory.info.get(CONTEXT_KEY) or {}
        spec = _parse_task_spec(ctx.get(ANSWER_KEY))
        if not spec:
            return self._null_answer_grade(trajectory)

        phase = str(spec["phase"])
        gt_files = [str(x) for x in (spec.get("gt_files") or [])]
        completed = bool(trajectory.info.get(COMPLETED_KEY))
        submitted = list(trajectory.info.get("vloc_submitted_files") or [])
        explicit_clear = bool(trajectory.info.get("vloc_explicit_clear", False))
        ep_id = int(trajectory.info["episode_id"])
        sb = self._sandboxes.get(ep_id)
        rejected = int(sb.rejected_calls) if sb is not None else 0

        trace = _trajectory_to_trace(trajectory)
        has_loop = any(
            has_repetition_loop(str(m.get("reasoning_content") or "")) or has_repetition_loop(str(m.get("content") or ""))
            for m in trace
            if m.get("role") == "assistant"
        )
        insp_repo = extract_inspected_repo_files(trace) | extract_stdout_grep_files(trace)
        insp_src = extract_inspected_source_files(trace)
        norm_gt = [normalize_repo_path(p) for p in gt_files if p.strip()]
        gt_read = bool(set(norm_gt) & insp_repo)
        gt_dir = bool(insp_repo and norm_gt and dir_module_f1(sorted(insp_repo), norm_gt)["recall"] > 0.0)

        trajectory.info["vloc_phase"] = phase
        trajectory.info["vloc_gt_read"] = 1.0 if gt_read else 0.0
        trajectory.info["slices"] = {"phase": phase}

        if rejected > 0:
            trajectory.info["vloc_pa_f1"] = 0.0
            trajectory.info["vloc_pb_vtnr"] = 0.0
            return EpisodeGrade(0.0)

        if phase == "a":
            norm_sub = [normalize_repo_path(p) for p in submitted if p.strip()]
            raw_f1 = (
                file_f1(norm_sub, norm_gt)["file_f1"]
                if (completed and norm_sub and norm_gt and not explicit_clear)
                else 0.0
            )
            trajectory.info["vloc_pa_f1"] = float(raw_f1)
            return EpisodeGrade(
                score_phase_a_search(
                    raw_f1,
                    gt_read=gt_read,
                    gt_dir=gt_dir,
                    explicit_clear=explicit_clear,
                    completed=completed,
                    has_loop=has_loop,
                )
            )

        if not completed or has_loop:
            trajectory.info["vloc_pb_vtnr"] = 0.0
            return EpisodeGrade(0.0)
        r_b = score_phase_b_grpo(explicit_clear, insp_src, gt_files, rejected_calls=rejected, has_loop=has_loop)
        trajectory.info["vloc_pb_vtnr"] = 1.0 if r_b >= 1.0 else 0.0
        return EpisodeGrade(float(r_b))

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        metrics["vloc/terminal_calls"] = float(trajectory.info.get("vloc_terminal_calls", 0))
        metrics["vloc/gt_read"] = float(trajectory.info.get("vloc_gt_read", 0.0))
        phase = trajectory.info.get("vloc_phase")
        if phase == "a":
            metrics["vloc/pa_f1"] = float(trajectory.info.get("vloc_pa_f1", 0.0))
            metrics["vloc/pa_abstain"] = 1.0 if trajectory.info.get("vloc_explicit_clear") else 0.0
        elif phase == "b":
            metrics["vloc/pb_vtnr"] = float(trajectory.info.get("vloc_pb_vtnr", 0.0))
        return metrics


def register_vloc_environment() -> None:
    register_environment("vloc_defender", lambda env_config: VLocEnvironment(**env_config))
