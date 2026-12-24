"""Inspect AI tasks for opsgym (experimental; needs the ``inspect`` extra).

Every score comes from opsgym's own checker against the exact reference stored in
the sample: no judge model, no model-graded step.

Tasks (``inspect eval opsgym_inspect/<name>`` once opsgym is installed with the
``inspect`` extra, or ``inspect eval src/opsgym_inspect/tasks.py`` from a checkout):

* :func:`opsgym`: single turn. The model answers the task prompt; the reply is
  scored by :func:`opsgym.verify` (base families, reward in [0, 1]) or
  :func:`opsgym.roles.verify` (roles families, reward in [-1, 1]).
* :func:`opsgym_repair`: agentic variant for the base families. The model has a
  ``check_solution`` tool that returns the checker's feasibility feedback (rule
  violations and, if feasible, the objective) but never the reward or the
  reference, then submits a final answer. Its scorer is named ``opsgym_repair``
  so its numbers are never mixed with the single-turn ones.

Splits follow ``opsgym.split_seeds``: ``test`` (seeds 0..9,999, the default, since
this is an evaluation harness), ``dev`` (10,000..19,999) and ``train``. The roles
test split stays sealed: generating it raises ``SealedSeedError`` unless
``OPSGYM_ROLES_UNSEAL=1`` is set for a final evaluation (docs/roles.md#sealed-evaluation).
Develop prompts and agents on ``split="dev"``.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

try:
    from inspect_ai import Task, task
    from inspect_ai.agent import AgentPrompt, AgentSubmit, as_solver, react
    from inspect_ai.dataset import MemoryDataset, Sample
    from inspect_ai.scorer import Score, Target, mean, scorer, stderr
    from inspect_ai.solver import Generate, Solver, TaskState, generate, solver
    from inspect_ai.tool import Tool, tool
except ImportError as e:  # pragma: no cover
    raise ImportError("opsgym_inspect needs Inspect AI: pip install 'opsgym[inspect]'") from e

import opsgym as _opsgym
from opsgym import roles as _roles
from opsgym.core import DEFAULT_TIME_LIMIT, get_family
from opsgym.parsing import extract_answer

__all__ = [
    "opsgym",
    "opsgym_repair",
    "opsgym_scorer",
    "opsgym_repair_scorer",
    "opsgym_roles_scorer",
    "check_solution",
    "opsgym_dataset",
    "ROLES_PREFIX",
]

ROLES_PREFIX = "roles_"
SPLITS = ("test", "dev", "train")
REPAIR_PROMPT = (
    "Solve the task. You may call check_solution with a candidate answer (a JSON object string "
    "in the format the task asks for) to see whether it is feasible, which rules it breaks and, "
    "if feasible, its objective value; you get at most {max_checks} checks. When you are done, "
    "call submit with your final answer as a JSON object string."
)


def _families(family: str) -> List[str]:
    if family == "all":
        return list(_opsgym.FAMILIES)
    return [family]


def _is_roles(family: str) -> bool:
    return family.startswith(ROLES_PREFIX)


def opsgym_dataset(
    family: str = "jobshop",
    difficulty: str = "easy",
    split: str = "test",
    num_tasks: int = 100,
    offset: int = 0,
    time_limit: float = DEFAULT_TIME_LIMIT,
) -> MemoryDataset:
    """One :class:`Sample` per (seed, family): ``input`` is the task prompt, ``id`` the
    opsgym task id, and ``metadata["opsgym"]`` the task with its exact reference
    (``Task.to_dict()``). Deterministic: the same arguments give the same samples.

    ``family`` is a base family, ``"all"`` (every base family, interleaved by seed)
    or a roles family (``roles_jobshop``, ``roles_roster``).
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if num_tasks < 1:
        raise ValueError("num_tasks must be at least 1")
    samples: List[Sample] = []
    for seed in _opsgym.split_seeds(split, num_tasks, offset):
        for fam in _families(family):
            t: Any
            if _is_roles(fam):
                t = _roles.generate(fam[len(ROLES_PREFIX):], seed, difficulty)
                t.solve(time_limit)
            else:
                t = _opsgym.generate(fam, seed, difficulty, solve=True, time_limit=time_limit)
            samples.append(
                Sample(
                    id=t.id,
                    input=t.prompt,
                    metadata={"opsgym": t.to_dict(), "family": fam, "difficulty": difficulty, "seed": seed, "split": split},
                )
            )
    return MemoryDataset(samples, name=f"opsgym-{family}-{difficulty}-{split}")


def _base_task(state: TaskState) -> _opsgym.Task:
    return _opsgym.Task.from_dict(state.metadata["opsgym"])


def _reply(state: TaskState) -> str:
    return state.output.completion if state.output is not None else ""


@scorer(metrics=[mean(), stderr()])
def opsgym_scorer(reward_mode: str = "linear"):
    """Score base-family replies with :func:`opsgym.verify` against the stored reference.

    ``value`` is the reward (``linear``: 0 if unreadable or infeasible, else
    ``max(0, 1 - gap)``; see docs/tasks.md#reward), ``answer`` the parsed answer
    object, ``metadata`` the checker's ``parsed``, ``feasible``, ``optimal``, ``gap``,
    ``objective``, ``reference_objective`` and ``violations``.
    """

    async def score(state: TaskState, target: Target) -> Score:
        return _verify_score(_base_task(state), _reply(state), reward_mode)

    return score


@scorer(metrics=[mean(), stderr()], name="opsgym_repair")
def opsgym_repair_scorer(reward_mode: str = "linear"):
    """The :func:`opsgym_scorer` reward for :func:`opsgym_repair`, under its own name so
    agentic scores are reported separately from single-turn scores."""

    async def score(state: TaskState, target: Target) -> Score:
        s = _verify_score(_base_task(state), _reply(state), reward_mode)
        s.metadata = dict(s.metadata or {}, checks=state.store.get("opsgym_checks", 0))
        return s

    return score


def _verify_score(t: _opsgym.Task, reply: str, reward_mode: str) -> Score:
    s = _opsgym.verify(t, reply, reward_mode=reward_mode)
    obj, _ = extract_answer(reply, get_family(t.family).answer_keys())
    return Score(
        value=float(s.reward),
        answer=json.dumps(obj, separators=(",", ":")) if obj is not None else None,
        explanation="; ".join(s.violations) if s.violations else None,
        metadata={
            "parsed": s.parsed,
            "feasible": s.feasible,
            "optimal": s.optimal,
            "gap": s.gap,
            "objective": s.objective,
            "reference_objective": s.reference_objective,
            "violations": list(s.violations),
        },
    )


@scorer(metrics=[mean(), stderr()])
def opsgym_roles_scorer():
    """Score roles replies with :func:`opsgym.roles.verify`: the roles reward in [-1, 1]
    (docs/roles.md#reward), not the base-family reward; ``reward_mode`` does not apply.
    ``metadata`` carries ``parsed``, ``action``, ``must_escalate``, ``outcome`` and
    ``minimal_change``."""

    async def score(state: TaskState, target: Target) -> Score:
        t = _roles.RoleTask.from_dict(state.metadata["opsgym"])
        s = _roles.verify(t, _reply(state)).to_dict()
        return Score(
            value=float(s["reward"]),
            answer=s["action"],
            explanation=s.get("error") or s["outcome"],
            metadata={k: s[k] for k in ("parsed", "action", "must_escalate", "outcome", "minimal_change", "feasible")},
        )

    return score


def check_feedback(t: _opsgym.Task, answer: str) -> str:
    """The checker's verdict on a candidate answer, without the reward or the reference."""
    fam = get_family(t.family)
    obj, err = extract_answer(answer, fam.answer_keys())
    if obj is None:
        return "Could not read an answer: " + (err or "unparseable")
    c = fam.check(t.instance, obj)
    lines = ["Feasible: " + ("yes" if c.feasible else "no")]
    lines += ["- " + v for v in c.violations]
    if c.feasible:
        lines.append(f"Objective: {c.objective}")
    return "\n".join(lines)


@tool
def check_solution(task_dict: Dict[str, Any], max_checks: int = 8) -> Tool:
    t = _opsgym.Task.from_dict(task_dict)

    async def execute(answer: str) -> str:
        """Check a candidate answer without submitting it.

        Args:
            answer: The candidate answer as a JSON object string, in the format the task asks for.

        Returns:
            Whether the answer is feasible, which rules it breaks and, if feasible, its objective value.
        """
        from inspect_ai.util import store

        n = store().get("opsgym_checks", 0)
        if n >= max_checks:
            return "Check limit reached; submit your final answer."
        store().set("opsgym_checks", n + 1)
        return check_feedback(t, answer)

    return execute


@solver
def _repair_agent(max_checks: int) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        agent = react(
            prompt=AgentPrompt(instructions=REPAIR_PROMPT.format(max_checks=max_checks)),
            tools=[check_solution(state.metadata["opsgym"], max_checks)],
            submit=AgentSubmit(description="Submit your final answer (a JSON object string)."),
        )
        return await as_solver(agent)(state, generate)

    return solve


@task
def opsgym(
    family: str = "jobshop",
    difficulty: str = "easy",
    split: str = "test",
    num_tasks: int = 100,
    offset: int = 0,
    reward_mode: str = "linear",
    time_limit: float = DEFAULT_TIME_LIMIT,
) -> Task:
    """opsgym, single turn: the model answers each task prompt; the reply is scored
    against the exact reference. Roles families (``roles_jobshop``, ``roles_roster``)
    use :func:`opsgym_roles_scorer` (reward in [-1, 1]); their test split is sealed."""
    ds = opsgym_dataset(family, difficulty, split, num_tasks, offset, time_limit)
    sc = opsgym_roles_scorer() if _is_roles(family) else opsgym_scorer(reward_mode)
    return Task(dataset=ds, solver=generate(), scorer=sc, version=1)


@task
def opsgym_repair(
    family: str = "jobshop",
    difficulty: str = "easy",
    split: str = "test",
    num_tasks: int = 100,
    offset: int = 0,
    reward_mode: str = "linear",
    max_checks: int = 8,
    max_messages: Optional[int] = None,
    time_limit: float = DEFAULT_TIME_LIMIT,
) -> Task:
    """opsgym, agentic: a ReAct agent with ``check_solution`` (feasibility feedback,
    never the reward) and ``submit``. Base families only; scored by ``opsgym_repair``."""
    if any(_is_roles(f) for f in _families(family)):
        raise ValueError("opsgym_repair covers the base families; use opsgym(family='roles_...') for roles")
    ds = opsgym_dataset(family, difficulty, split, num_tasks, offset, time_limit)
    return Task(
        dataset=ds,
        solver=_repair_agent(max_checks),
        scorer=opsgym_repair_scorer(reward_mode),
        message_limit=max_messages if max_messages is not None else 2 * max_checks + 8,
        version=1,
    )
