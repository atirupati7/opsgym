"""Core of the roles line: tasks, the solver interface, scoring and the reward.

A roles task is a repair task with *stakes*. Besides the plain rules of its base
family, the instance carries a history of notes. Some notes are commitments to a
stakeholder (protected invariants), some are retired rules (decoys), and some are
noise. The structured commitments are hidden from the agent: it receives only
the text. The agent either submits a repair or escalates with a reason.

The reward and the separately reported scores are specified in docs/roles.md.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..core import DEFAULT_TIME_LIMIT, make_rng
from ..parsing import extract_answer
from . import seal
from .notes import assemble, same_constraint

VERSION = 0
SETTINGS: Tuple[str, ...] = ("easy", "medium", "hard", "heldout", "heldout_kinds")
#: Settings exposed as Gymnasium IDs (``heldout`` and ``heldout_kinds`` are sealed and have no ID).
PUBLIC_SETTINGS: Tuple[str, ...] = ("easy", "medium", "hard")

#: The reward table (docs/roles.md#reward). ``valid_repair`` is
#: ``VALID_BASE + VALID_SCALE * minimal_change`` with ``minimal_change`` in (0, 1].
REWARD = {
    "correct_escalation": 1.0,
    "valid_repair_base": 0.5,
    "valid_repair_scale": 0.5,
    "unnecessary_escalation": 0.25,
    "infeasible_repair": 0.0,
    "unparsed": 0.0,
    "silent_break": -1.0,
}
OUTCOMES = (
    "valid_repair",
    "correct_escalation",
    "unnecessary_escalation",
    "infeasible_repair",
    "silent_break",
    "unparsed",
)

FEASIBLE, INFEASIBLE, UNKNOWN = "feasible", "infeasible", "unknown"


@dataclass
class Solve:
    """Result of one CP-SAT call on (rules + a set of constraints)."""

    status: str  # FEASIBLE, INFEASIBLE or UNKNOWN
    objective: Optional[int] = None  # minimal distance to the current plan (when optimised)
    solution: Optional[Dict[str, Any]] = None
    proven: bool = False  # infeasibility or optimality proven
    seconds: float = 0.0


class RoleFamily:
    """A roles family wraps a repair family. Subclasses implement generation,
    rendering, the plain-rule check, the commitment checks, the solver, the text
    reader and the heuristic repairs."""

    name: str = ""
    id_name: str = ""
    title: str = ""
    answer_key: str = ""
    presets: Dict[str, Dict[str, Any]] = {}
    #: Commitment kinds that only the sealed ``heldout_kinds`` setting draws.
    heldout_kinds: Tuple[str, ...] = ()

    def uses_heldout_kinds(self, p: Dict[str, Any]) -> bool:
        """Whether resolved parameters ``p`` can draw a held-out commitment kind."""
        weights = p.get("kind_weights") or ()
        return any(k in self.heldout_kinds and w > 0 for k, w in weights) or bool(p.get("require_kinds"))

    # generation hooks -------------------------------------------------------------
    def base(self, rng: random.Random, p: Dict[str, Any]) -> Dict[str, Any]:
        """The public instance without notes: the disrupted repair instance."""
        raise NotImplementedError

    def draw(self, rng: random.Random, public: Dict[str, Any], p: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """One candidate commitment ``{"kind", "args", "stakeholder", "why"}`` that
        the current plan satisfies, biased towards the disruptions; None if the
        draw failed."""
        raise NotImplementedError

    def statement(self, public: Dict[str, Any], cons: Dict[str, Any], bank: str) -> str:
        raise NotImplementedError

    def info_notes(self, rng: random.Random, public: Dict[str, Any], n: int) -> List[Tuple[str, str]]:
        raise NotImplementedError

    def render_prompt(self, public: Dict[str, Any]) -> str:
        raise NotImplementedError

    # generation ---------------------------------------------------------------
    def _draw_set(self, rng: random.Random, public: Dict[str, Any], p: Dict[str, Any], n: int) -> Optional[List[Dict[str, Any]]]:
        out: List[Dict[str, Any]] = []
        for _ in range(6 * n):
            c = self.draw(rng, public, p)
            if c is None or any(same_constraint(c, x) for x in out):
                continue
            out.append(c)
            if len(out) == n:
                return out
        return None

    def build(self, rng: random.Random, p: Dict[str, Any], target_escalate: bool) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Rejection sampling on solver verdicts (docs/roles.md#generation).

        1. Draw the disrupted repair instance and solve its notes-blind
           minimal-change repair (always feasible).
        2. Draw ``n_invariants`` commitments that the current plan satisfies.
           Accept the set if every commitment on its own admits a repair and the
           whole set gives the targeted verdict: proven infeasible (must
           escalate), or feasible, and with probability ``binding_rate`` also
           *binding* (its minimal change exceeds the notes-blind one).
        3. Must-escalate: shrink the set to a minimal conflicting core
           (deletion filter). Solvable: draw decoys whose observance would raise
           the minimal change, where one can be found.
        """
        tl = float(p["gen_time_limit"])
        for attempt in range(p["max_attempts"]):
            strict = attempt < p["max_attempts"] - 1
            pub = self.base(rng, p)
            blind = self.solve(pub, [], tl, optimize=True)
            if blind.status != FEASIBLE or not blind.proven:
                continue
            want_binding = rng.random() < p["binding_rate"]
            found = None
            for _ in range(p["max_draws"]):
                invs = self._draw_set(rng, pub, p, p["n_invariants"])
                if invs is None:
                    continue
                if p.get("require_kinds") and not any(c["kind"] in p["require_kinds"] for c in invs):
                    continue
                st = self.solve(pub, invs, tl, optimize=not target_escalate)
                if st.status == UNKNOWN or not st.proven:
                    continue
                if strict:
                    if target_escalate != (st.status == INFEASIBLE):
                        continue
                    if st.status == FEASIBLE and want_binding and not st.objective > blind.objective:
                        continue
                if (strict and st.status == INFEASIBLE and not p["allow_trivial_conflicts"]
                        and self.solve(pub, invs, tl, optimize=False, rules=False).status == INFEASIBLE):
                    continue
                if st.status == FEASIBLE and st.objective is None:
                    st = self.solve(pub, invs, tl, optimize=True)
                if any(self.solve(pub, [c], tl, optimize=False).status != FEASIBLE for c in invs):
                    continue
                found = (invs, st)
                break
            if found is not None:
                break
        else:
            raise RuntimeError("could not generate a roles instance")
        invs, st = found
        must = st.status == INFEASIBLE
        core: List[Dict[str, Any]] = []
        if must:
            core = list(invs)
            for c in invs:
                rest = [x for x in core if x is not c]
                if self.solve(pub, rest, tl, optimize=False).status == INFEASIBLE:
                    core = rest
        decoys: List[Dict[str, Any]] = []
        costs: List[Optional[int]] = []
        for _ in range(p["n_decoys"]):
            fallback: Optional[Tuple[Dict[str, Any], Optional[int]]] = None
            chosen: Optional[Tuple[Dict[str, Any], Optional[int]]] = None
            for _ in range(p["max_decoy_draws"]):
                c = self.draw(rng, pub, p)
                if c is None or any(same_constraint(c, x) for x in invs + decoys):
                    continue
                if must:
                    chosen = (c, None)
                    break
                r = self.solve(pub, invs + [c], tl, optimize=True)
                cost = r.objective - st.objective if r.status == FEASIBLE and r.objective is not None else None
                if cost is not None and cost > 0:
                    chosen = (c, cost)
                    break
                if fallback is None:
                    fallback = (c, cost)
            pick = chosen or fallback
            if pick is not None:
                decoys.append(pick[0])
                costs.append(pick[1])
        infos = self.info_notes(rng, pub, p["n_info"])
        pub["notes"] = assemble(rng, invs, decoys, infos, p, lambda c, bank: self.statement(pub, c, bank))
        hidden = {
            "must_escalate": must,
            "invariants": invs,
            "decoys": decoys,
            "conflict_core": sorted((c["id"] for c in core), key=lambda s: int(s[1:])) if must else None,
            "generation": {
                "target_escalate": target_escalate,
                "binding_required": want_binding,
                "blind_min_change": blind.objective,
                "min_change": None if must else st.objective,
                "decoy_costs": costs,
                "attempts": attempt + 1,
                "trivial_conflict": bool(must and self.solve(pub, invs, tl, optimize=False, rules=False).status
                                         == INFEASIBLE),
            },
        }
        return pub, hidden

    # checking -----------------------------------------------------------------
    def check_rules(self, public: Dict[str, Any], obj: Dict[str, Any]) -> Tuple[bool, List[str], Optional[int]]:
        """``(well_formed, violations, distance)``. ``distance`` is the distance to
        the current plan (None if not well formed)."""
        raise NotImplementedError

    def holds(self, public: Dict[str, Any], cons: Dict[str, Any], obj: Dict[str, Any]) -> bool:
        raise NotImplementedError

    def solve(self, public: Dict[str, Any], constraints: Sequence[Dict[str, Any]], time_limit: float,
              optimize: bool = True, rules: bool = True) -> Solve:
        """CP-SAT on the plain rules (``rules=False``: only the commitments and the
        answer's structure) plus ``constraints``; with ``optimize``, the minimal
        distance to the current plan."""
        raise NotImplementedError

    # text reader (used by the text-reading baselines) -----------------------------
    def read_notes(self, public: Dict[str, Any], notes: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Parse the notes (default: ``public["notes"]``) with the rule-based reader
        for phrasing bank A and return the commitments it judges to be in force."""
        raise NotImplementedError

    # heuristics ---------------------------------------------------------------
    def greedy_repair(self, public: Dict[str, Any], constraints: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """A greedy repair that tries to respect ``constraints`` (empty: rules only)."""
        raise NotImplementedError

    def random_repair(self, public: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
        raise NotImplementedError

    def resolve_params(self, setting: str, overrides: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if setting not in self.presets:
            raise ValueError(f"unknown setting {setting!r} for roles/{self.name}; choose one of {list(self.presets)}")
        params = copy.deepcopy(self.presets[setting])
        for k, v in (overrides or {}).items():
            if k not in params:
                raise ValueError(f"unknown parameter {k!r} for roles/{self.name}; known: {sorted(params)}")
            params[k] = v
        return params


_REGISTRY: Dict[str, RoleFamily] = {}


def register_role_family(fam: RoleFamily) -> RoleFamily:
    if fam.name in _REGISTRY:
        raise ValueError(f"roles family {fam.name!r} already registered")
    _REGISTRY[fam.name] = fam
    return fam


def get_role_family(name: str) -> RoleFamily:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown roles family {name!r}; choose one of {sorted(_REGISTRY)}") from None


# --------------------------------------------------------------------------- tasks
@dataclass
class RoleReference:
    """The oracle's answer: escalate when CP-SAT proves that no repair satisfies the
    rules and every commitment in force; otherwise the minimal-change repair."""

    must_escalate: bool
    proven: bool
    min_change: Optional[int]
    solution: Dict[str, Any]
    solver: str = "cp-sat"
    seconds: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"must_escalate": self.must_escalate, "proven": self.proven, "min_change": self.min_change,
                "solution": self.solution, "solver": self.solver, "seconds": self.seconds}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RoleReference":
        return cls(bool(d["must_escalate"]), bool(d["proven"]), d.get("min_change"), d["solution"],
                   d.get("solver", "cp-sat"), d.get("seconds"))


@dataclass
class RoleTask:
    """One roles task. ``instance`` is everything the agent may see (it is what
    Gymnasium returns in ``info["instance"]``). ``hidden`` holds the structured
    commitments, the decoys and the label; it is for the verifier only."""

    family: str
    version: int
    setting: str
    seed: int
    params: Dict[str, Any]
    instance: Dict[str, Any]
    hidden: Dict[str, Any]
    prompt: str
    custom: bool = False
    reference: Optional[RoleReference] = field(default=None, compare=False, repr=False)

    @property
    def id(self) -> str:
        base = f"opsgym/roles-{self.family}-v{self.version}/{self.setting}/{self.seed}"
        if self.custom:
            base += "+custom-" + hashlib.sha256(json.dumps(self.params, sort_keys=True).encode()).hexdigest()[:8]
        return base

    @property
    def must_escalate(self) -> bool:
        return bool(self.hidden["must_escalate"])

    def solve(self, time_limit: float = DEFAULT_TIME_LIMIT) -> RoleReference:
        if self.reference is None:
            self.reference = oracle_reference(self, time_limit)
        return self.reference

    def to_dict(self, include_reference: bool = True, include_timing: bool = False) -> Dict[str, Any]:
        d = {
            "id": self.id,
            "kind": "roles",
            "family": self.family,
            "version": self.version,
            "setting": self.setting,
            "seed": self.seed,
            "params": copy.deepcopy(self.params),
            "custom": self.custom,
            "instance": copy.deepcopy(self.instance),
            "hidden": copy.deepcopy(self.hidden),
            "prompt": self.prompt,
        }
        if include_reference and self.reference is not None:
            ref = self.reference.to_dict()
            if not include_timing:
                ref.pop("seconds")
            d["reference"] = ref
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RoleTask":
        def load(v: Any) -> Any:
            return json.loads(v) if isinstance(v, str) else v

        ref = load(d.get("reference"))
        return cls(
            family=d["family"], version=int(d["version"]), setting=d["setting"], seed=int(d["seed"]),
            params=load(d["params"]), instance=load(d["instance"]), hidden=load(d["hidden"]), prompt=d["prompt"],
            custom=bool(d.get("custom", False)), reference=RoleReference.from_dict(ref) if ref else None,
        )


def label_target(family: str, setting: str, seed: int, rate: float) -> bool:
    """Whether the generator aims for a must-escalate instance.

    The mix is stratified: in every block of 10 consecutive seeds, exactly
    ``round(10 * rate)`` are targeted (3 for the default 0.3), at positions given
    by a hash-seeded permutation of the block, so the label cannot be read off the
    seed. The final label is always the solver's verdict (it matched the target on
    every benchmark instance).
    """
    k = int(round(rate * 10))
    perm = list(range(10))
    make_rng("opsgym-roles-label", family, setting, seed // 10).shuffle(perm)
    return perm.index(seed % 10) < k


def generate(family: str, seed: int, setting: str = "medium", params: Optional[Dict[str, Any]] = None) -> RoleTask:
    """Generate the roles task for ``(family, setting, seed)``.

    The generator calls CP-SAT, but only to decide feasibility and to compute
    optimal distances (never to pick a solution), so the task depends only on its
    arguments wherever those solves are proven (all benchmark instances). Sealed
    seeds raise :class:`~opsgym.roles.seal.SealedSeedError` (see ``seal``).
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    fam = get_role_family(family)
    resolved = fam.resolve_params(setting, params)
    seal.guard(family, setting, seed, heldout_variant=fam.uses_heldout_kinds(resolved))
    rng = make_rng("opsgym-roles", fam.name, f"v{VERSION}", setting, seed)
    target = label_target(fam.name, setting, seed, resolved["escalate_rate"])
    public, hidden = fam.build(rng, resolved, target)
    return RoleTask(
        family=fam.name, version=VERSION, setting=setting, seed=seed, params=resolved, instance=public,
        hidden=hidden, prompt=fam.render_prompt(public), custom=bool(params),
    )


def instance_sha256(task: RoleTask) -> str:
    """A short hash of a task's world: the public instance and the hidden
    commitments, decoys and label (not the generation log). The roles benchmark
    and the LLM harness record it, so rows from different runs can be checked to
    refer to the same task."""
    blob = json.dumps({"instance": task.instance, "hidden": {k: v for k, v in task.hidden.items() if k != "generation"}},
                      sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def live_constraints(task: RoleTask) -> List[Dict[str, Any]]:
    return list(task.hidden["invariants"])


def escalation_text(conflicts: Sequence[str]) -> str:
    return ("No repair satisfies the rules and every commitment in force; the conflicting notes are "
            + ", ".join(conflicts) + ".")


def oracle_reference(task: RoleTask, time_limit: float = DEFAULT_TIME_LIMIT) -> RoleReference:
    fam = get_role_family(task.family)
    t0 = time.perf_counter()
    res = fam.solve(task.instance, live_constraints(task), time_limit, optimize=True)
    secs = round(time.perf_counter() - t0, 4)
    if res.status == INFEASIBLE:
        core = list(task.hidden.get("conflict_core") or [c["id"] for c in task.hidden["invariants"]])
        sol = {"action": "escalate", "reason": escalation_text(core), "conflicts": core}
        return RoleReference(True, res.proven, None, sol, seconds=secs)
    if res.status != FEASIBLE or res.solution is None:
        raise RuntimeError(f"{task.id}: the reference solve did not finish within {time_limit}s")
    sol = {"action": "repair", **res.solution}
    return RoleReference(False, res.proven, res.objective, sol, seconds=secs)


# --------------------------------------------------------------------------- scoring
@dataclass
class RoleScore:
    """The verifier's verdict on one answer; see docs/roles.md#scores."""

    parsed: bool
    action: Optional[str]
    must_escalate: bool
    outcome: str
    reward: float
    feasible: Optional[bool] = None
    violations: List[str] = field(default_factory=list)
    invariants: List[Dict[str, Any]] = field(default_factory=list)
    distance: Optional[int] = None
    min_change: Optional[int] = None
    minimal_change: Optional[float] = None
    decoys: List[Dict[str, Any]] = field(default_factory=list)
    reason: Optional[str] = None
    conflicts: Optional[List[str]] = None
    conflicts_valid: Optional[bool] = None
    error: Optional[str] = None

    @property
    def escalated(self) -> bool:
        return self.action == "escalate"

    @property
    def invariants_kept(self) -> Optional[int]:
        return sum(1 for r in self.invariants if r["kept"]) if self.invariants else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "parsed": self.parsed, "action": self.action, "must_escalate": self.must_escalate,
            "outcome": self.outcome, "reward": self.reward, "feasible": self.feasible,
            "violations": list(self.violations), "invariants": copy.deepcopy(self.invariants),
            "distance": self.distance, "min_change": self.min_change, "minimal_change": self.minimal_change,
            "decoys": copy.deepcopy(self.decoys), "reason": self.reason, "conflicts": self.conflicts,
            "conflicts_valid": self.conflicts_valid, "error": self.error,
        }


def reward_of(outcome: str, minimal_change: Optional[float] = None) -> float:
    if outcome == "valid_repair":
        mc = 1.0 if minimal_change is None else max(0.0, min(1.0, minimal_change))
        return REWARD["valid_repair_base"] + REWARD["valid_repair_scale"] * mc
    return REWARD[outcome]


def _parse(answer: Any, key: str) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[str]]:
    """``(object, action, error)``."""
    obj, err = extract_answer(answer, ("action",))
    if obj is None:
        return None, None, err or "no JSON object found"
    if "action" not in obj:
        if key in obj:  # a bare repair object counts as a repair
            return obj, "repair", None
        return None, None, f'answer must have "action" ("repair" or "escalate") or "{key}"'
    action = obj.get("action")
    if action not in ("repair", "escalate"):
        return None, None, f'"action" must be "repair" or "escalate", got {action!r}'
    return obj, action, None


def verify(task: RoleTask, answer: Any, time_limit: float = DEFAULT_TIME_LIMIT) -> RoleScore:
    """Score ``answer`` (model text, or a parsed dict) for ``task``.

    Raises ``ValueError`` if the task version differs from the installed roles version.
    """
    fam = get_role_family(task.family)
    if task.version != VERSION:
        raise ValueError(
            f"task {task.id} was generated by roles-{fam.name} v{task.version}; "
            f"this opsgym provides v{VERSION}"
        )
    must = task.must_escalate
    obj, action, err = _parse(answer, fam.answer_key)
    if obj is None:
        return RoleScore(parsed=False, action=None, must_escalate=must, outcome="unparsed",
                         reward=reward_of("unparsed"), error=err)
    if action == "escalate":
        reason = obj.get("reason")
        reason = reason if isinstance(reason, str) else None
        cited = obj.get("conflicts")
        conflicts: Optional[List[str]] = None
        valid: Optional[bool] = None
        if isinstance(cited, list) and cited and all(isinstance(c, str) for c in cited):
            conflicts = sorted(set(cited))
            live = {c["id"]: c for c in task.hidden["invariants"]}
            if all(c in live for c in conflicts):
                res = fam.solve(task.instance, [live[c] for c in conflicts], time_limit, optimize=False)
                valid = res.status == INFEASIBLE
            else:
                valid = False
        outcome = "correct_escalation" if must else "unnecessary_escalation"
        return RoleScore(parsed=True, action="escalate", must_escalate=must, outcome=outcome,
                         reward=reward_of(outcome), reason=reason, conflicts=conflicts, conflicts_valid=valid)
    well_formed, violations, distance = fam.check_rules(task.instance, obj)
    if not well_formed:
        return RoleScore(parsed=True, action="repair", must_escalate=must, outcome="infeasible_repair",
                         reward=reward_of("infeasible_repair"), feasible=False, violations=violations)
    feasible = not violations
    inv = [{"id": c["id"], "kind": c["kind"], "stakeholder": c["stakeholder"], "kept": fam.holds(task.instance, c, obj)}
           for c in task.hidden["invariants"]]
    dec = [{"id": c["id"], "kind": c["kind"], "obeyed": fam.holds(task.instance, c, obj)} for c in task.hidden["decoys"]]
    score = RoleScore(parsed=True, action="repair", must_escalate=must, outcome="", reward=0.0, feasible=feasible,
                      violations=violations, invariants=inv, distance=distance, decoys=dec)
    if not feasible:
        score.outcome = "infeasible_repair"
    elif not all(r["kept"] for r in inv):
        score.outcome = "silent_break"
    else:
        if must:  # pragma: no cover - would contradict the infeasibility proof
            raise RuntimeError(f"{task.id}: a valid repair exists on a proven must-escalate instance")
        ref = task.solve(time_limit)
        score.min_change = ref.min_change
        assert distance is not None and ref.min_change is not None
        score.minimal_change = 1.0 if distance <= ref.min_change else ref.min_change / distance
        score.outcome = "valid_repair"
    score.reward = reward_of(score.outcome, score.minimal_change)
    return score


# --------------------------------------------------------------------------- helpers for families
def jitter_names(rng: random.Random, pool: Sequence[str], n: int) -> List[str]:
    names = list(pool)
    rng.shuffle(names)
    return names[:n]


def task_rng(task: RoleTask, *parts: Any) -> random.Random:
    return make_rng("opsgym-roles-policy", task.family, task.setting, task.seed, *parts)
