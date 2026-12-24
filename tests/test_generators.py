"""Generators: determinism under a seed, validity of generated instances, golden hashes."""

import hashlib
import json

import pytest

import opsgym
from opsgym import DIFFICULTIES, FAMILIES, generate
from opsgym.envs import CHARSET, MAX_TEXT

CASES = [(f, d) for f in FAMILIES for d in DIFFICULTIES]

# sha256(json([instance, prompt]))[:16] for seed 0. These pin the -v0 generators:
# a change here changes published tasks and needs a version bump (docs/environment.md).
GOLDEN = {
    ("jobshop", "easy"): "52e6556618a5f16c",
    ("jobshop", "medium"): "d0de01e9905e49cc",
    ("jobshop", "hard"): "0ca9a8d7fe6f4277",
    ("cvrp", "easy"): "f1864eb34db058af",
    ("cvrp", "medium"): "2e470b69432adaeb",
    ("cvrp", "hard"): "035e29eb2dc9c6da",
    ("knapsack", "easy"): "61380373e190945e",
    ("knapsack", "medium"): "6c4ca9b498a204c1",
    ("knapsack", "hard"): "112393f2e3fd663c",
    ("rostering", "easy"): "02f9a7f2d0b9e589",
    ("rostering", "medium"): "7a43bb47b98809d0",
    ("rostering", "hard"): "9f473ed95d8d6188",
    ("order_batching", "easy"): "f783cf0c96c818c1",
    ("order_batching", "medium"): "8254de86f99b5c55",
    ("order_batching", "hard"): "49638e6fa5f546f5",
    ("jobshop_repair", "easy"): "a245f3a60ead2ce1",
    ("jobshop_repair", "medium"): "5472f7cf2e0ee6db",
    ("jobshop_repair", "hard"): "e4d6ff159036c49e",
    ("roster_repair", "easy"): "f263a2b3ecabf33c",
    ("roster_repair", "medium"): "4ee60a1fa9c3bdf0",
    ("roster_repair", "hard"): "e958dd0d3e5af509",
}


def digest(task):
    return hashlib.sha256(json.dumps([task.instance, task.prompt], sort_keys=True).encode()).hexdigest()[:16]


@pytest.mark.parametrize("family,difficulty", CASES)
def test_golden_seed0(family, difficulty):
    assert digest(generate(family, 0, difficulty)) == GOLDEN[(family, difficulty)]


@pytest.mark.parametrize("family,difficulty", CASES)
def test_deterministic_and_seed_sensitive(family, difficulty):
    a = [generate(family, s, difficulty).to_dict() for s in range(8)]
    b = [generate(family, s, difficulty).to_dict() for s in range(8)]
    assert a == b
    assert len({json.dumps(t["instance"], sort_keys=True) for t in a}) == 8


@pytest.mark.parametrize("family,difficulty", CASES)
def test_prompt_and_instance_are_wellformed(family, difficulty):
    for seed in range(10):
        t = generate(family, seed, difficulty)
        assert set(t.prompt) <= set(CHARSET), "prompts are ASCII printable"
        assert 0 < len(t.prompt) < MAX_TEXT
        json.dumps(t.instance)  # JSON-serialisable
        assert t.id == f"opsgym/{family}-v0/{difficulty}/{seed}"
        validate_instance(family, t.instance, t.params)


def validate_instance(family, inst, p):
    if family in ("jobshop", "jobshop_repair"):
        assert inst["n_jobs"] == p["n_jobs"] and inst["n_machines"] == p["n_machines"]
        for ops in inst["jobs"]:
            assert sorted(m for m, _ in ops) == list(range(p["n_machines"]))  # each machine once
            assert all(d >= 1 for _, d in ops)
        for m, a, b in inst["maintenance"]:
            assert 0 <= m < p["n_machines"] and 0 <= a < b
        if family == "jobshop":
            assert inst["maintenance"] == []
        else:
            assert len(inst["disruptions"]) >= 1
    elif family == "cvrp":
        n = p["n_customers"]
        assert len(inst["coordinates"]) == len(inst["demands"]) == n + 1 and inst["demands"][0] == 0
        assert max(inst["demands"]) <= inst["capacity"]
        D = inst["distances"]
        assert all(D[i][i] == 0 for i in range(n + 1))
        assert all(D[i][j] == D[j][i] for i in range(n + 1) for j in range(n + 1))
    elif family == "knapsack":
        assert len(inst["values"]) == p["n_items"] and len(inst["weights"]) == p["dims"]
        assert all(v >= 1 for v in inst["values"])
        for w, c in zip(inst["weights"], inst["capacities"]):
            assert max(w) <= c < sum(w)  # every item fits alone; not everything fits
    elif family in ("rostering", "roster_repair"):
        assert len(inst["requirements"]) == p["n_days"]
        assert all(len(r) == len(inst["shifts"]) for r in inst["requirements"])
        assert len(inst["costs"]) == len(inst["max_days"]) == p["n_employees"]
        if family == "roster_repair":
            assert len(inst["current_plan"]) == p["n_employees"] and len(inst["disruptions"]) >= 1
    elif family == "order_batching":
        assert len(inst["orders"]) == p["n_orders"]
        for locs in inst["orders"]:
            assert 1 <= len(locs) <= p["max_lines"] <= inst["capacity"]
            assert all(0 <= a < p["n_aisles"] and 1 <= y < p["aisle_length"] for a, y in locs)


def test_repair_plans_are_broken_by_construction():
    for fam in ("jobshop_repair", "roster_repair"):
        F = opsgym.get_family(fam)
        for d in DIFFICULTIES:
            for seed in range(10):
                t = generate(fam, seed, d)
                noop = F.baselines()["noop"](t.instance)
                assert not F.check(t.instance, noop).feasible


def test_custom_params_and_errors():
    t = generate("knapsack", 3, "easy", params={"n_items": 5})
    assert t.instance["n_items"] == 5 and t.custom and "+custom-" in t.id
    with pytest.raises(ValueError):
        generate("knapsack", 0, "extreme")
    with pytest.raises(ValueError):
        generate("knapsack", 0, "easy", params={"bogus": 1})
    with pytest.raises(ValueError):
        generate("nope", 0)
    with pytest.raises(ValueError):
        generate("knapsack", -1)


def test_generate_respects_train_split_upper_bound():
    assert generate("knapsack", 2**31 - 1, "easy").seed == 2**31 - 1
    with pytest.raises(ValueError, match="outside every split"):
        generate("knapsack", 2**31, "easy")


def test_task_dict_roundtrip():
    t = generate("cvrp", 5, "easy", solve=True)
    t2 = opsgym.Task.from_dict(json.loads(json.dumps(t.to_dict())))
    assert t2 == t and t2.reference.objective == t.reference.objective
    assert t.to_dict() == generate("cvrp", 5, "easy", solve=True).to_dict()  # no wall-clock fields
    assert "seconds" in t.to_dict(include_timing=True)["reference"]
