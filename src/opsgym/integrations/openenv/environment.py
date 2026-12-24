"""The opsgym ``MCPEnvironment``: one base-family task per episode."""

from __future__ import annotations

from typing import Any, Optional
from uuid import uuid4

from fastmcp import FastMCP
from openenv.core.env_server.mcp_environment import MCPEnvironment
from openenv.core.env_server.mcp_types import CallToolAction
from openenv.core.env_server.types import Action, Observation, State

from ...api import generate
from ...core import DEFAULT_TIME_LIMIT, DIFFICULTIES
from ...families import FAMILIES
from ...splits import SPLITS, is_test_seed, sealed, split_of
from ..trl import TRAINING_SPLITS, OpsToolEnv

TOOLS = ("get_task", "check", "submit")


class OpsGymState(State):
    """Episode state: the task's identity, checks used, and the verdict once submitted."""

    family: str = ""
    difficulty: str = ""
    seed: int = -1
    split: str = ""
    task_id: str = ""
    checks: int = 0
    done: bool = False
    result: Optional[dict] = None


class OpsGymEnvironment(MCPEnvironment):
    """One opsgym task per episode, operated through MCP tools.

    Args:
        family: default family for :meth:`reset` (one of ``opsgym.FAMILIES``).
        difficulty: default difficulty (``easy``, ``medium`` or ``hard``).
        split: split that seedless resets draw from, ``train`` (default) or ``dev``.
            The test split is sealed for final evaluation and refused.
        max_checks: ``check`` calls allowed per episode.
        max_tool_calls: tool calls allowed per episode; when they run out without a
            ``submit`` the episode ends with reward 0.
        time_limit: solver time limit for the reference, in seconds.
    """

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(
        self,
        family: str = "knapsack",
        difficulty: str = "easy",
        split: str = "train",
        max_checks: int = 8,
        max_tool_calls: int = 32,
        time_limit: float = DEFAULT_TIME_LIMIT,
    ):
        _check_choice("family", family, FAMILIES)
        _check_choice("difficulty", difficulty, DIFFICULTIES)
        _check_split(split)
        self.family, self.difficulty, self.split = family, difficulty, split
        self.max_tool_calls = max_tool_calls
        self._tools = OpsToolEnv(max_checks=max_checks, time_limit=time_limit)
        self._prompt = ""
        self._next_offset = {s: 0 for s in TRAINING_SPLITS}

        mcp = FastMCP("opsgym")
        tools = lambda: self._tools  # noqa: E731  (tools always see the current episode)

        @mcp.tool
        def get_task() -> str:
            """Return the task: the problem statement, the answer format and the tool protocol."""
            return self._prompt or "No open task; call reset first."

        @mcp.tool
        def check(answer: str) -> str:
            """Check a candidate answer without ending the episode: whether it is feasible,
            its rule violations and, if feasible, its objective value. Pass the answer as a
            JSON object string in the format the task asks for."""
            return tools().check(answer)

        @mcp.tool
        def submit(answer: str) -> str:
            """Submit the final answer as a JSON object string. It is scored against the
            exact optimum (reward 0 if infeasible or unreadable, else 1 - gap) and the
            episode ends."""
            return tools().submit(answer)

        super().__init__(mcp)
        self._state = OpsGymState(episode_id=str(uuid4()), step_count=0)
        self._final: Optional[Observation] = None

    # ------------------------------------------------------------------ OpenEnv API

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        family: Optional[str] = None,
        difficulty: Optional[str] = None,
        split: Optional[str] = None,
        **kwargs: Any,
    ) -> Observation:
        """Start an episode on ``(family, difficulty, seed)``.

        Without a seed, the next unused seed of ``split`` (default: the environment's)
        is taken in order. A seed in the sealed test split (0..9,999) is refused.
        """
        family = family or self.family
        difficulty = difficulty or self.difficulty
        _check_choice("family", family, FAMILIES)
        _check_choice("difficulty", difficulty, DIFFICULTIES)
        if seed is None:
            split = split or self.split
            _check_split(split)
            seed = SPLITS[split][0] + self._next_offset[split]
            self._next_offset[split] += 1
        else:
            seed = int(seed)
            if is_test_seed(seed):
                raise ValueError(
                    f"seed {seed} is in the sealed test split (seeds 0..9999), which is for final evaluation "
                    "only; use dev seeds (10000..19999) or train seeds (20000+)"
                )
            if split is not None and split_of(seed) != split:
                raise ValueError(f"seed {seed} is in the {split_of(seed)} split, not {split}")
        with sealed():
            task = generate(family, seed, difficulty, time_limit=self._tools._time_limit)
        self._prompt = self._tools._start(task)
        self._state = OpsGymState(
            episode_id=episode_id or str(uuid4()),
            step_count=0,
            family=task.family,
            difficulty=task.difficulty,
            seed=task.seed,
            split=split_of(task.seed),
            task_id=task.id,
        )
        self._final = None
        return Observation(
            done=False,
            reward=0.0,
            metadata={
                "prompt": self._prompt,
                "task_id": task.id,
                "family": task.family,
                "difficulty": task.difficulty,
                "seed": task.seed,
                "tools": list(TOOLS),
            },
        )

    def _step_impl(self, action: Action, timeout_s: Optional[float] = None, **kwargs: Any) -> Observation:
        return Observation(
            done=False,
            reward=0.0,
            metadata={"error": f"unsupported action {type(action).__name__}; use the MCP tools {list(TOOLS)}"},
        )

    def _after_tool(self, action: Action, obs: Observation) -> Observation:
        if isinstance(action, CallToolAction):
            self._state.step_count += 1
        self._state.checks = self._tools._checks
        out_of_calls = self._state.step_count >= self.max_tool_calls
        if self._tools._submitted or (out_of_calls and self._tools._task is not None):
            score = self._tools._score
            result = {
                "reward": self._tools.get_reward(),
                "submitted": self._tools._submitted,
                "score": score.to_dict() if score is not None else None,
                "task_id": self._state.task_id,
            }
            self._state.done = True
            self._state.result = result
            obs.done = True
            obs.reward = result["reward"]
            obs.metadata = {**obs.metadata, "result": result}
            self._final = obs.model_copy(deep=True)
        else:
            obs.reward = 0.0
        return obs

    def step(self, action: Action, timeout_s: Optional[float] = None, **kwargs: Any) -> Observation:
        if self._final is not None:
            return self._final.model_copy(deep=True)
        return self._after_tool(action, super().step(action, timeout_s=timeout_s, **kwargs))

    async def step_async(self, action: Action, timeout_s: Optional[float] = None, **kwargs: Any) -> Observation:
        if self._final is not None:
            return self._final.model_copy(deep=True)
        obs = await super().step_async(action, timeout_s=timeout_s, **kwargs)
        return self._after_tool(action, obs)

    @property
    def state(self) -> OpsGymState:
        return self._state


def _check_choice(name: str, value: str, choices) -> None:
    if value not in choices:
        raise ValueError(f"unknown {name} {value!r}; choose one of {sorted(choices)}")


def _check_split(split: str) -> None:
    if split not in TRAINING_SPLITS:
        raise ValueError(
            f"split must be one of {TRAINING_SPLITS}; the test split is sealed for final evaluation "
            "(use `opsgym export --split test`)"
        )
