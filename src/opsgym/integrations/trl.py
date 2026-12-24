"""TRL interfaces for the base families (experimental).

Two shapes, both scored by :func:`opsgym.verify` and nothing else:

* **Rows and a reward function** for ``GRPOTrainer(reward_funcs=..., train_dataset=...)``.
  :func:`grpo_rows` yields one dict per task with a ``prompt`` column
  (conversational by default) and a ``task`` column: the task as an
  :mod:`opsgym.export` row, JSON-encoded, with its exact reference. TRL passes
  every dataset column to a reward function as a keyword argument, so
  :func:`reward_func` rebuilds each task from its ``task`` column and returns the
  verifier's reward for each completion: 0 if infeasible or unreadable, else
  ``max(0, 1 - gap)`` (docs/tasks.md#reward). The reference was computed when
  the rows were made, so scoring a completion never calls the solver.
* **A TRL** ``environment_factory`` (:func:`environment_factory`) for the
  multi-turn, tool-calling path. Each :class:`OpsToolEnv` has ``reset(**row)``,
  two tools (``check`` for verifier feedback without the reference, ``submit``
  to score and end the episode) and ``get_reward()``. It uses the row's ``task``
  column, the same rows as above.

The rows default to the train split (seeds from 20,000). The test split (seeds
0..9,999) is sealed for final evaluation (docs/environment.md#sealed-evaluation):
``split="test"`` is refused here. Build an evaluation set with
``opsgym export --split test`` instead.

TRL is not a dependency of opsgym. The tests exercise the contract directly;
``examples/python/trl_grpo.py`` is a training script that needs ``trl``::

    from trl import GRPOConfig, GRPOTrainer
    from opsgym.integrations.trl import grpo_dataset, reward_func

    ds = grpo_dataset(n=200, families=["jobshop", "knapsack"], difficulties=["easy"])
    trainer = GRPOTrainer(model="Qwen/Qwen2.5-0.5B-Instruct", reward_funcs=reward_func,
                          train_dataset=ds, args=GRPOConfig(output_dir="out"))
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

from ..api import verify
from ..core import DEFAULT_TIME_LIMIT, Score, Task, get_family
from ..envs import format_score
from ..export import iter_rows, row_to_task
from ..parsing import extract_answer
from ..streams.llm import _completion_text

#: Splits a training interface may read. ``test`` is sealed for final evaluation.
TRAINING_SPLITS = ("train", "dev")

ANSWER_INSTRUCTION = (
    "Reply with your final answer as a JSON object in a ```json code block, "
    "in the format the task asks for."
)

TOOL_PROTOCOL = (
    "Use the check tool to test a candidate answer (feasibility, violations and objective; "
    "at most {max_checks} checks) and the submit tool once to submit your final answer. "
    "Pass the answer as a JSON object string."
)


def grpo_rows(
    n: int,
    split: str = "train",
    families: Optional[Sequence[str]] = None,
    difficulties: Optional[Sequence[str]] = None,
    offset: int = 0,
    conversational: bool = True,
    system_prompt: Optional[str] = None,
    time_limit: float = DEFAULT_TIME_LIMIT,
) -> Iterator[Dict[str, Any]]:
    """Training rows: the first ``n`` seeds of ``split`` (from ``offset``) for every
    (family, difficulty), in that order.

    Columns: ``prompt`` (a list of chat messages, or the prompt text if
    ``conversational=False``), ``task`` (the JSON-encoded export row, with the
    reference), ``task_id``, ``family``, ``difficulty`` and ``seed``.
    """
    if split not in TRAINING_SPLITS:
        raise ValueError(
            f"split must be one of {TRAINING_SPLITS}; the test split is sealed for final evaluation "
            "(use `opsgym export --split test`)"
        )
    for row in iter_rows(split, n, families, difficulties, offset=offset, time_limit=time_limit):
        text = row["prompt"] + "\n\n" + ANSWER_INSTRUCTION
        if conversational:
            messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
            prompt: Any = messages + [{"role": "user", "content": text}]
        else:
            prompt = text
        yield {
            "prompt": prompt,
            "task": json.dumps(row, separators=(",", ":")),
            "task_id": row["id"],
            "family": row["family"],
            "difficulty": row["difficulty"],
            "seed": row["seed"],
        }


def grpo_dataset(n: int, **kwargs: Any):
    """:func:`grpo_rows` as a ``datasets.Dataset`` (needs the ``hf`` extra)."""
    try:
        import datasets
    except ImportError as e:  # pragma: no cover
        raise ImportError("grpo_dataset needs the `datasets` package: pip install 'opsgym[hf]'") from e
    return datasets.Dataset.from_list(list(grpo_rows(n, **kwargs)))


@lru_cache(maxsize=4096)
def _task(task_json: str) -> Task:
    return row_to_task(json.loads(task_json))


def _as_json(task: Any) -> str:
    return task if isinstance(task, str) else json.dumps(task, separators=(",", ":"))


def make_reward_func(reward_mode: str = "linear") -> Callable[..., List[float]]:
    """A TRL reward function for ``reward_mode`` (``"linear"``, the default reward, or
    any other mode :func:`opsgym.verify` accepts, e.g. ``"feasibility"``). TRL logs
    each reward under the function's ``__name__``."""

    def fn(completions: List[Any], task: List[Any], **kwargs: Any) -> List[float]:
        return [
            float(verify(_task(_as_json(t)), _completion_text(c), reward_mode=reward_mode).reward)
            for c, t in zip(completions, task)
        ]

    fn.__name__ = "opsgym_reward" if reward_mode == "linear" else f"opsgym_{reward_mode}_reward"
    fn.__doc__ = f"opsgym.verify reward (mode {reward_mode!r}) of each completion against its row's task."
    return fn


#: The verifier's linear reward of each completion against its row's ``task`` column.
reward_func = make_reward_func("linear")


class OpsToolEnv:
    """One rollout's environment for TRL's ``environment_factory`` contract.

    ``reset(**row)`` reads the row's ``task`` column and returns the task prompt
    and the tool protocol. ``check`` gives verifier feedback without the
    reference; ``submit`` scores and ends the episode; ``get_reward`` returns the
    submitted reward (0 if nothing was submitted).
    """

    def __init__(self, max_checks: int = 8, time_limit: float = DEFAULT_TIME_LIMIT) -> None:
        self._max_checks = max_checks
        self._time_limit = time_limit
        self._task: Optional[Task] = None
        self._reward = 0.0
        self._submitted = False
        self._checks = 0
        self._score: Optional[Score] = None

    def reset(self, **kwargs: Any) -> str:
        if "task" not in kwargs:
            raise ValueError("OpsToolEnv.reset needs the row's `task` column (see grpo_rows)")
        return self._start(_task(_as_json(kwargs["task"])))

    def _start(self, task: Task) -> str:
        # Private so TRL does not expose it as a tool; the OpenEnv server reuses it.
        self._task = task
        self._reward, self._submitted, self._checks = 0.0, False, 0
        self._score: Optional[Score] = None
        return self._task.prompt + "\n\n" + TOOL_PROTOCOL.format(max_checks=self._max_checks)

    def check(self, answer: str) -> str:
        """Check a candidate answer without ending the episode.

        Args:
            answer: The candidate answer as a JSON object string, in the format the task asks for.

        Returns:
            Whether the answer is feasible, its rule violations and, if feasible, its objective value.
        """
        if self._task is None or self._submitted:
            return "No open task."
        if self._checks >= self._max_checks:
            return "Check limit reached; submit your answer."
        self._checks += 1
        fam = get_family(self._task.family)
        obj, err = extract_answer(answer, fam.answer_keys())
        if obj is None:
            return "Could not read an answer: " + (err or "unparseable")
        c = fam.check(self._task.instance, obj)
        lines = ["Feasible: " + ("yes" if c.feasible else "no")]
        lines += ["- " + v for v in c.violations]
        if c.feasible:
            lines.append(f"Objective: {c.objective}")
        return "\n".join(lines)

    def submit(self, answer: str) -> str:
        """Submit the final answer; it is scored against the exact optimum and the episode ends.

        Args:
            answer: The final answer as a JSON object string, in the format the task asks for.

        Returns:
            The verifier's feedback, including the reward.
        """
        if self._task is None or self._submitted:
            return "No open task."
        score = verify(self._task, answer, time_limit=self._time_limit)
        self._reward, self._submitted, self._score = float(score.reward), True, score
        return format_score(score)

    def get_reward(self) -> float:
        return self._reward


def environment_factory(max_checks: int = 8, time_limit: float = DEFAULT_TIME_LIMIT) -> Callable[[], OpsToolEnv]:
    """A zero-argument factory for ``GRPOTrainer(environment_factory=...)``; pair it
    with a dataset from :func:`grpo_dataset`."""

    def factory() -> OpsToolEnv:
        return OpsToolEnv(max_checks=max_checks, time_limit=time_limit)

    return factory
