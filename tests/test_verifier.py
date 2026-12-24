"""Verifier correctness: known-optimal answers score optimal, corrupted answers are
detected, solver optima agree with brute force on small instances, and heuristics
never beat a proven optimum."""

import copy
import itertools
import json
import random

import pytest

import opsgym
from opsgym import DIFFICULTIES, FAMILIES, generate, get_family, verify
from opsgym.families.cvrp import route_length
from opsgym.families.jobshop import right_shift_repair
from opsgym.families.rostering import OFF


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("difficulty", DIFFICULTIES)
def test_reference_is_optimal_and_baselines_are_consistent(family, difficulty):
    F = get_family(family)
    for seed in range(3):
        task = generate(family, seed, difficulty)
        ref = task.solve(60)
        assert ref.proven_optimal
        s = verify(task, "Reasoning...\n```json\n" + json.dumps(ref.solution) + "\n```")
        assert s.parsed and s.feasible and s.optimal and s.reward == 1.0 and s.gap == 0.0
        assert s.objective == ref.objective
        for ans in (F.heuristic(task.instance), F.random_solution(task.instance, random.Random(seed))):
            sc = verify(task, ans)
            assert 0.0 <= sc.reward <= 1.0
            if sc.feasible:
                assert sc.gap >= 0.0 and "beats_reference" not in sc.metrics
                worse = sc.objective >= ref.objective if task.sense == "min" else sc.objective <= ref.objective
                assert worse
            else:
                assert sc.reward == 0.0 and sc.violations


# --------------------------------------------------------------------------- corruptions
def corruptions(family, inst, sol):
    """(name, corrupted answer) pairs that must be infeasible."""
    out = []
    if family in ("jobshop", "jobshop_repair"):
        st = sol["start_times"]
        a = copy.deepcopy(st)
        a[0][1] = a[0][0]  # starts before its predecessor ends (durations >= 1)
        out.append(("precedence", {"start_times": a}))
        out.append(("missing job", {"start_times": st[:-1]}))
        a = copy.deepcopy(st)
        a[0][0] = -1
        out.append(("negative", {"start_times": a}))
        # Two operations on the same machine at the same time.
        m0 = inst["jobs"][0][0][0]
        j1, k1 = next((j, k) for j in range(1, inst["n_jobs"]) for k, (m, _) in enumerate(inst["jobs"][j]) if m == m0)
        a = copy.deepcopy(st)
        shift = a[0][0] - a[j1][k1]
        a[j1] = [s + shift for s in a[j1]]
        out.append(("machine overlap", {"start_times": a}))
        out.append(("not integers", {"start_times": [[float(x) for x in r] for r in st]}))
        if inst["maintenance"]:
            m, w0, w1 = inst["maintenance"][0]
            j, k = next((j, k) for j in range(inst["n_jobs"]) for k, (mm, _) in enumerate(inst["jobs"][j]) if mm == m)
            a = copy.deepcopy(st)
            delta = w0 - a[j][k]
            a[j] = [s + delta for s in a[j]]
            out.append(("maintenance overlap", {"start_times": a}))
    elif family == "cvrp":
        r = sol["routes"]
        out.append(("drop customer", {"routes": [x[1:] if i == 0 else x for i, x in enumerate(r)]}))
        out.append(("duplicate", {"routes": r + [[r[0][0]]]}))
        out.append(("depot listed", {"routes": [[0] + x for x in r]}))
        if sum(inst["demands"]) > inst["capacity"]:
            out.append(("over capacity", {"routes": [sum(r, [])]}))
    elif family == "knapsack":
        out.append(("everything", {"items": list(range(inst["n_items"]))}))
        if sol["items"]:
            out.append(("duplicate", {"items": sol["items"] + sol["items"][:1]}))
        out.append(("out of range", {"items": [inst["n_items"]]}))
    elif family in ("rostering", "roster_repair"):
        r = sol["roster"]
        out.append(("nobody works", {"roster": [OFF * inst["n_days"]] * inst["n_employees"]}))
        out.append(("short row", {"roster": [x[:-1] for x in r]}))
        out.append(("bad code", {"roster": ["X" * inst["n_days"]] + r[1:]}))
        e = next((e for e in range(inst["n_employees"]) if inst["unavailable"][e]), None)
        if e is not None:
            d = inst["unavailable"][e][0]
            row = list(r[e])
            row[d] = inst["shifts"][0]
            out.append(("works when unavailable", {"roster": r[:e] + ["".join(row)] + r[e + 1 :]}))
    elif family == "order_batching":
        b = sol["batches"]
        out.append(("drop order", {"batches": [x[1:] if i == 0 else x for i, x in enumerate(b)]}))
        out.append(("duplicate", {"batches": b + [[b[0][0]]]}))
        if sum(len(o) for o in inst["orders"]) > inst["capacity"]:
            out.append(("over capacity", {"batches": [list(range(inst["n_orders"]))]}))
    if family in ("jobshop_repair", "roster_repair"):
        out.append(("noop", get_family(family).baselines()["noop"](inst)))
    return out


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("difficulty", DIFFICULTIES)
def test_corrupted_answers_are_detected(family, difficulty):
    for seed in range(3):
        task = generate(family, seed, difficulty)
        ref = task.solve(60)
        cases = corruptions(family, task.instance, ref.solution)
        assert len(cases) >= 3
        for name, ans in cases:
            s = verify(task, ans)
            assert not s.feasible, (family, difficulty, seed, name)
            assert s.reward == 0.0 and s.violations, name


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(
    "answer",
    ["", "no json here", "{}", '{"x": 1}', "[1, 2, 3]", '{"start_times": "a", "routes": 3, "items": [true], '
     '"roster": [1], "batches": [[null]]}', "{" * 50, '{"items": [1e400]}'],
)
def test_malformed_answers_score_zero(family, answer):
    task = generate(family, 0, "easy")
    s = verify(task, answer)
    assert s.reward == 0.0 and not s.feasible


# --------------------------------------------------------------------------- brute force
def set_partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for part in set_partitions(rest):
        yield [[first]] + part
        for i in range(len(part)):
            yield part[:i] + [[first] + part[i]] + part[i + 1 :]


@pytest.mark.parametrize("seed", range(4))
def test_knapsack_matches_brute_force(seed):
    for diff in ("easy",):
        t = generate("knapsack", seed, diff)
        n = t.instance["n_items"]
        best = max(
            sum(t.instance["values"][i] for i in s)
            for r in range(n + 1)
            for s in itertools.combinations(range(n), r)
            if all(sum(w[i] for i in s) <= c for w, c in zip(t.instance["weights"], t.instance["capacities"]))
        )
        assert t.solve().objective == best


def test_knapsack_2d_matches_brute_force():
    t = generate("knapsack", 7, "hard", params={"n_items": 12})
    inst = t.instance
    best = max(
        sum(inst["values"][i] for i in range(12) if mask >> i & 1)
        for mask in range(1 << 12)
        if all(sum(w[i] for i in range(12) if mask >> i & 1) <= c for w, c in zip(inst["weights"], inst["capacities"]))
    )
    assert t.solve().objective == best


@pytest.mark.parametrize("seed", range(3))
def test_cvrp_matches_brute_force(seed):
    t = generate("cvrp", seed, "easy")
    inst = t.instance
    D, cap, dem = inst["distances"], inst["capacity"], inst["demands"]
    best_route = {}

    def route_cost(block):
        key = tuple(sorted(block))
        if key not in best_route:
            best_route[key] = min(route_length(D, list(p)) for p in itertools.permutations(block))
        return best_route[key]

    best = min(
        sum(route_cost(b) for b in part)
        for part in set_partitions(list(range(1, inst["n_customers"] + 1)))
        if all(sum(dem[c] for c in b) <= cap for b in part)
    )
    assert t.solve().objective == best


@pytest.mark.parametrize("seed", range(3))
def test_order_batching_matches_brute_force(seed):
    from opsgym.families.batching import lines, tour_length

    t = generate("order_batching", seed, "easy")
    inst = t.instance
    best = min(
        sum(tour_length(inst, b) for b in part)
        for part in set_partitions(list(range(inst["n_orders"])))
        if all(lines(inst, b) <= inst["capacity"] for b in part)
    )
    assert t.solve().objective == best


def jobshop_brute_force(inst):
    """Minimum makespan over all machine sequences, each scheduled as early as possible."""
    nm, nj = inst["n_machines"], inst["n_jobs"]
    pos = {m: [(j, k) for j in range(nj) for k, (mm, _) in enumerate(inst["jobs"][j]) if mm == m] for m in range(nm)}
    best = None
    for perms in itertools.product(*(itertools.permutations(pos[m]) for m in range(nm))):
        plan = [[0] * nm for _ in range(nj)]
        for perm in perms:
            for rank, (j, k) in enumerate(perm):
                plan[j][k] = rank
        try:
            sched = right_shift_repair(inst, plan)
        except RuntimeError:  # cyclic sequences
            continue
        ms = max(sched["start_times"][j][k] + inst["jobs"][j][k][1] for j in range(nj) for k in range(nm))
        best = ms if best is None else min(best, ms)
    return best


@pytest.mark.parametrize("family", ["jobshop", "jobshop_repair"])
@pytest.mark.parametrize("seed", range(3))
def test_jobshop_matches_brute_force(family, seed):
    t = generate(family, seed, "easy")
    assert t.solve().objective == jobshop_brute_force(t.instance)


def roster_brute_force(family, inst):
    F = get_family(family)
    codes = [OFF] + inst["shifts"]
    rows = ["".join(p) for p in itertools.product(codes, repeat=inst["n_days"])]
    best = None
    for combo in itertools.product(rows, repeat=inst["n_employees"]):
        c = F.check(inst, {"roster": list(combo)})
        if c.feasible and (best is None or c.objective < best):
            best = c.objective
    return best


TINY_ROSTER = {"n_employees": 3, "n_days": 3}


@pytest.mark.parametrize("family", ["rostering", "roster_repair"])
@pytest.mark.parametrize("seed", range(2))
def test_rostering_matches_brute_force(family, seed):
    t = generate(family, seed, "easy", params=TINY_ROSTER)
    assert t.solve().objective == roster_brute_force(family, t.instance)


# --------------------------------------------------------------------------- reward
def test_gap_and_reward_definitions():
    assert opsgym.gap_of("min", 110, 100) == pytest.approx(0.1)
    assert opsgym.gap_of("max", 90, 100) == pytest.approx(0.1)
    assert opsgym.gap_of("min", 90, 100) == 0.0  # clamped
    assert opsgym.gap_of("min", 3, 0) == 3.0  # denominator max(|ref|, 1)
    assert opsgym.reward_of("linear", True, 0.25) == 0.75
    assert opsgym.reward_of("linear", True, 1.5) == 0.0
    assert opsgym.reward_of("linear", False, 0.0) == 0.0
    assert opsgym.reward_of("binary", True, 0.0) == 1.0
    assert opsgym.reward_of("binary", True, 1e-9) == 0.0
    assert opsgym.reward_of("feasibility", True, None) == 1.0
    with pytest.raises(ValueError):
        opsgym.reward_of("other", True, 0.0)


@pytest.mark.parametrize("answer", ["no idea", '{"items": [0]}'])
def test_verify_rejects_unknown_reward_mode_before_scoring(answer):
    task = generate("knapsack", 20000, "easy")
    with pytest.raises(ValueError, match="unknown reward mode 'lineer'") as exc:
        verify(task, answer, reward_mode="lineer")
    with pytest.raises(ValueError) as expected:
        opsgym.reward_of("lineer", False, None)
    assert str(exc.value) == str(expected.value)
    assert task.reference is None


@pytest.mark.parametrize("mode", opsgym.REWARD_MODES)
def test_verify_supported_reward_modes(mode):
    task = generate("knapsack", 20000, "easy")
    score = verify(task, "no idea", reward_mode=mode)
    assert not score.parsed and score.reward == 0.0
    assert verify(task, task.solve().solution, reward_mode=mode).reward == 1.0


def test_feasibility_mode_needs_no_reference():
    t = generate("jobshop", 1, "hard")
    ans = get_family("jobshop").heuristic(t.instance)
    s = verify(t, ans, reward_mode="feasibility")
    assert s.reward == 1.0 and t.reference is None and s.gap is None
