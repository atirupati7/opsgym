"""The plain Python API: ``generate`` and ``verify``."""

from __future__ import annotations

from typing import Any, Dict, Optional

from .core import DEFAULT_TIME_LIMIT, Score, Task, get_family, make_rng
from .parsing import extract_answer
from .splits import guard as _seal_guard

REWARD_MODES = ("linear", "binary", "feasibility")


def generate(
    family: str,
    seed: int,
    difficulty: str = "medium",
    params: Optional[Dict[str, Any]] = None,
    solve: bool = False,
    time_limit: float = DEFAULT_TIME_LIMIT,
) -> Task:
    """Generate the task for ``(family, difficulty, seed)``.

    The instance and prompt depend only on these arguments (and ``params``, which
    overrides the difficulty preset's knobs). Generation is pure Python and does
    not call a solver. With ``solve=True`` the reference solution is computed
    immediately; otherwise it is computed on first use by :func:`verify`.

    Inside :func:`opsgym.splits.sealed`, a seed in the sealed test split (0..9,999)
    raises :class:`opsgym.splits.SealedSeedError`.
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    fam = get_family(family)
    _seal_guard(fam.name, difficulty, seed)
    resolved = fam.resolve_params(difficulty, params)
    rng = make_rng("opsgym", fam.name, f"v{fam.version}", difficulty, seed)
    instance = fam.generate_instance(rng, resolved)
    task = Task(
        family=fam.name,
        version=fam.version,
        difficulty=difficulty,
        seed=seed,
        params=resolved,
        instance=instance,
        prompt=fam.render_prompt(instance),
        sense=fam.sense,
        objective_name=fam.objective_name,
        custom=bool(params),
    )
    if solve:
        task.solve(time_limit)
    return task


def gap_of(sense: str, objective: int, reference: int) -> float:
    """Relative optimality gap, clamped at 0. See docs/tasks.md#reward."""
    denom = max(abs(reference), 1)
    raw = (objective - reference) / denom if sense == "min" else (reference - objective) / denom
    return max(raw, 0.0)


def _validate_reward_mode(mode: str) -> None:
    if mode not in REWARD_MODES:
        raise ValueError(f"unknown reward mode {mode!r}; choose one of {REWARD_MODES}")


def reward_of(mode: str, feasible: bool, gap: Optional[float]) -> float:
    _validate_reward_mode(mode)
    if not feasible:
        return 0.0
    if mode == "feasibility":
        return 1.0
    if gap is None:
        raise ValueError("this reward mode needs a reference objective")
    if mode == "binary":
        return 1.0 if gap == 0.0 else 0.0
    return max(0.0, 1.0 - gap)


def verify(
    task: Task,
    answer: Any,
    reward_mode: str = "linear",
    time_limit: float = DEFAULT_TIME_LIMIT,
) -> Score:
    """Score ``answer`` (model output text, or an already-parsed dict) for ``task``.

    Feasibility and the objective are computed exactly by the family's checker.
    The gap is measured against ``task.reference``, which is computed (bounded by
    ``time_limit``) if the task does not carry one yet. Under
    ``reward_mode="feasibility"`` no reference is needed or computed.
    """
    _validate_reward_mode(reward_mode)
    fam = get_family(task.family)
    obj, err = extract_answer(answer, fam.answer_keys())
    if obj is None:
        return Score(
            parsed=False,
            feasible=False,
            objective=None,
            reference_objective=task.reference.objective if task.reference else None,
            reference_proven_optimal=task.reference.proven_optimal if task.reference else None,
            gap=None,
            reward=0.0,
            optimal=False,
            violations=[err or "unparseable answer"],
        )
    check = fam.check(task.instance, obj)
    feasible = check.feasible
    ref = task.reference
    if ref is None and reward_mode != "feasibility":
        ref = task.solve(time_limit)
    gap = None
    metrics = dict(check.metrics)
    if feasible and ref is not None and check.objective is not None:
        gap = gap_of(task.sense, check.objective, ref.objective)
        better = (
            check.objective < ref.objective if task.sense == "min" else check.objective > ref.objective
        )
        if better:
            metrics["beats_reference"] = True
    reward = reward_of(reward_mode, feasible, gap)
    return Score(
        parsed=True,
        feasible=feasible,
        objective=check.objective if feasible else None,
        reference_objective=ref.objective if ref else None,
        reference_proven_optimal=ref.proven_optimal if ref else None,
        gap=gap,
        reward=reward,
        optimal=bool(feasible and gap == 0.0),
        violations=check.violations,
        metrics=metrics,
    )
