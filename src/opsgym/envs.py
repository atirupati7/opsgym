"""Gymnasium text environments.

* ``OpsGym/<Family>-<Difficulty>-v0``: single step. ``reset`` returns the task
  prompt; one ``step`` with the answer text ends the episode with the verifier's
  reward.
* ``OpsGym/<Family>-<Difficulty>-Interactive-v0``: multi step. Each action is a
  ``check`` (verifier feedback, no reward, episode continues) or a ``submit``
  (scored, episode ends). The episode is truncated after ``max_steps`` actions.

The contract is in docs/environment.md.
"""

from __future__ import annotations

import copy
import string
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces

from .api import REWARD_MODES, verify
from .core import DEFAULT_TIME_LIMIT, DIFFICULTIES, Score, Task, get_family
from .families import FAMILIES
from .parsing import extract_answer
from .splits import SPLITS

#: Characters allowed in observations and actions (``string.printable``).
CHARSET = string.printable
#: Maximum length of an observation or action, in characters.
MAX_TEXT = 32_768

ID_NAMES: Dict[str, str] = {
    "jobshop": "JobShop",
    "cvrp": "CVRP",
    "knapsack": "Knapsack",
    "rostering": "Rostering",
    "order_batching": "OrderBatching",
    "jobshop_repair": "JobShopRepair",
    "roster_repair": "RosterRepair",
}


def env_id(family: str, difficulty: str, interactive: bool = False) -> str:
    suffix = "-Interactive" if interactive else ""
    return f"OpsGym/{ID_NAMES[family]}-{difficulty.capitalize()}{suffix}-v0"


def _ascii(text: str) -> str:
    return "".join(c if c in CHARSET else "?" for c in text)[:MAX_TEXT]


def format_score(score: Score, reveal_reference: bool = True) -> str:
    """Plain-text verifier feedback for an observation."""
    lines = []
    if not score.parsed:
        lines.append("Could not read an answer: " + "; ".join(score.violations))
        return _ascii("\n".join(lines))
    lines.append("Feasible: " + ("yes" if score.feasible else "no"))
    if score.violations:
        lines.append("Violations:")
        lines += ["- " + v for v in score.violations]
    if score.feasible:
        lines.append(f"Objective: {score.objective}")
        if reveal_reference and score.reference_objective is not None:
            lines.append(f"Reference objective: {score.reference_objective}")
            lines.append(f"Gap: {score.gap:.6f}")
    lines.append(f"Reward: {score.reward:.6f}")
    return _ascii("\n".join(lines))


class OpsGymEnv(gym.Env):
    """Single-step text environment for one family and difficulty.

    ``reset(seed=s)`` draws the task seed from the env's RNG within ``split``;
    pass ``options={"task_seed": k}`` to pick a specific task instead.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        family: str,
        difficulty: str = "medium",
        split: str = "train",
        reward_mode: str = "linear",
        time_limit: float = DEFAULT_TIME_LIMIT,
        render_mode: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> None:
        get_family(family)
        if difficulty not in DIFFICULTIES:
            raise ValueError(f"difficulty must be one of {DIFFICULTIES}")
        if split not in SPLITS:
            raise ValueError(f"split must be one of {sorted(SPLITS)}")
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode must be None or one of {self.metadata['render_modes']}")
        self.family = family
        self.difficulty = difficulty
        self.split = split
        self.reward_mode = reward_mode
        self.time_limit = time_limit
        self.render_mode = render_mode
        self.params = copy.deepcopy(params or {})
        get_family(family).resolve_params(difficulty, self.params)
        self.observation_space = spaces.Text(max_length=MAX_TEXT, min_length=0, charset=CHARSET)
        self.action_space = spaces.Text(max_length=MAX_TEXT, min_length=0, charset=CHARSET)
        self.task: Optional[Task] = None
        self._done = True
        self._last_obs = ""

    # -- helpers ----------------------------------------------------------
    def _draw_task(self, options: Optional[Dict[str, Any]]) -> Task:
        from .api import generate

        if options and "task_seed" in options:
            task_seed = int(options["task_seed"])
        else:
            lo, hi = SPLITS[self.split]
            task_seed = int(self.np_random.integers(lo, hi))
        params = copy.deepcopy(self.params)
        if options and options.get("params") is not None:
            params.update(copy.deepcopy(options["params"]))
        return generate(self.family, task_seed, self.difficulty, params=params)

    def _task_info(self) -> Dict[str, Any]:
        assert self.task is not None
        return {
            "task_id": self.task.id,
            "family": self.task.family,
            "difficulty": self.task.difficulty,
            "task_seed": self.task.seed,
            "instance": self.task.instance,
            "params": copy.deepcopy(self.task.params),
        }

    def _initial_obs(self) -> str:
        assert self.task is not None
        return _ascii(self.task.prompt)

    # -- Gymnasium API ----------------------------------------------------
    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[str, Dict[str, Any]]:
        super().reset(seed=seed)
        self.task = self._draw_task(options)
        self._done = False
        self._last_obs = self._initial_obs()
        return self._last_obs, self._task_info()

    def step(self, action: str) -> Tuple[str, float, bool, bool, Dict[str, Any]]:
        if self.task is None or self._done:
            raise RuntimeError("call reset() before step()")
        score = verify(self.task, action, reward_mode=self.reward_mode, time_limit=self.time_limit)
        self._done = True
        self._last_obs = format_score(score)
        info = {"task_id": self.task.id, "score": score.to_dict()}
        return self._last_obs, float(score.reward), True, False, info

    def render(self) -> Optional[str]:
        if self.render_mode == "ansi":
            return self._last_obs
        return None


INTERACTIVE_PROTOCOL = (
    "This is an interactive session. Every message you send must contain exactly one JSON object of the form "
    '{{"tool": "check", "answer": <answer object>}} or {{"tool": "submit", "answer": <answer object>}}. '
    '"check" returns whether the answer is feasible, the rule violations and the objective value, and the '
    'session continues. "submit" ends the session and is scored. You have at most {max_steps} messages; if you '
    "have not submitted by then, the session ends with reward 0."
)


class OpsGymInteractiveEnv(OpsGymEnv):
    """Multi-step text environment: ``check`` for verifier feedback, then ``submit``."""

    def __init__(self, family: str, difficulty: str = "medium", max_steps: int = 8, **kwargs: Any) -> None:
        super().__init__(family, difficulty, **kwargs)
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.max_steps = max_steps
        self._steps = 0

    def _initial_obs(self) -> str:
        assert self.task is not None
        return _ascii(self.task.prompt + "\n\n" + INTERACTIVE_PROTOCOL.format(max_steps=self.max_steps))

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        self._steps = 0
        return super().reset(seed=seed, options=options)

    def step(self, action: str) -> Tuple[str, float, bool, bool, Dict[str, Any]]:
        if self.task is None or self._done:
            raise RuntimeError("call reset() before step()")
        self._steps += 1
        cmd, err = extract_answer(action, ("tool", "answer"))
        tool = cmd.get("tool") if isinstance(cmd, dict) else None
        info: Dict[str, Any] = {"task_id": self.task.id, "step": self._steps, "tool": tool}
        reward, terminated = 0.0, False
        if tool == "submit":
            answer = cmd.get("answer")
            answer = answer if isinstance(answer, dict) else ""  # non-objects do not parse
            score = verify(self.task, answer, reward_mode=self.reward_mode, time_limit=self.time_limit)
            obs = format_score(score)
            reward, terminated = float(score.reward), True
            info["score"] = score.to_dict()
        elif tool == "check":
            fam = get_family(self.task.family)
            check = fam.check(self.task.instance, cmd.get("answer"))
            lines = ["Feasible: " + ("yes" if check.feasible else "no")]
            if check.violations:
                lines += ["Violations:"] + ["- " + v for v in check.violations]
            if check.feasible:
                lines.append(f"Objective: {check.objective}")
            obs = _ascii("\n".join(lines))
            info["check"] = {"feasible": check.feasible, "objective": check.objective if check.feasible else None,
                             "violations": check.violations}
        else:
            obs = _ascii(
                "Could not read a command: "
                + (err or 'expected {"tool": "check" or "submit", "answer": {...}}')
            )
        truncated = not terminated and self._steps >= self.max_steps
        if truncated:
            obs = _ascii(obs + "\nStep limit reached without a submission; reward 0.")
        self._done = terminated or truncated
        self._last_obs = obs
        return obs, reward, terminated, truncated, info


def register_envs() -> None:
    for fam in FAMILIES:
        for diff in DIFFICULTIES:
            for interactive, entry in ((False, "OpsGymEnv"), (True, "OpsGymInteractiveEnv")):
                eid = env_id(fam, diff, interactive)
                if eid not in gym.registry:
                    gym.register(id=eid, entry_point=f"opsgym.envs:{entry}", kwargs={"family": fam, "difficulty": diff})


def all_env_ids() -> list:
    return [env_id(f, d, i) for f in FAMILIES for d in DIFFICULTIES for i in (False, True)]


register_envs()
