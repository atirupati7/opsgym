"""Inspect AI tasks (src/opsgym_inspect), run end to end with Inspect's offline mockllm model."""

import json

import pytest

pytest.importorskip("inspect_ai")

from inspect_ai import eval as inspect_eval  # noqa: E402
from inspect_ai.model import ModelOutput, get_model  # noqa: E402

import opsgym  # noqa: E402
from opsgym import roles  # noqa: E402
from opsgym_inspect import opsgym as opsgym_task  # noqa: E402
from opsgym_inspect import opsgym_dataset, opsgym_repair  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

M = "mockllm/model"


def _fenced(obj):
    return "```json\n" + json.dumps(obj) + "\n```"


def _run(task, outputs, tmp_path):
    model = get_model(M, custom_outputs=outputs)
    (log,) = inspect_eval(task, model=model, log_dir=str(tmp_path), display="none", max_samples=1)
    assert log.status == "success", log.error
    return log


def _scores(log, name):
    return [s.scores[name] for s in log.samples]


def test_reference_answers_score_one_and_garbage_scores_zero(tmp_path):
    ds = opsgym_dataset("knapsack", "easy", "dev", 3)
    refs = [_fenced(opsgym.Task.from_dict(s.metadata["opsgym"]).reference.solution) for s in ds]
    log = _run(opsgym_task(family="knapsack", split="dev", num_tasks=3), [ModelOutput.from_content(M, r) for r in refs], tmp_path)
    assert log.results.scores[0].metrics["mean"].value == pytest.approx(1.0)
    assert all(s.metadata["optimal"] for s in _scores(log, "opsgym_scorer"))

    log = _run(opsgym_task(family="knapsack", split="dev", num_tasks=1), [ModelOutput.from_content(M, "no idea")], tmp_path)
    (s,) = _scores(log, "opsgym_scorer")
    assert s.value == 0.0 and s.metadata["parsed"] is False and s.answer is None


def test_samples_are_deterministic():
    a = opsgym_dataset("all", "easy", "dev", 2)
    b = opsgym_dataset("all", "easy", "dev", 2)
    assert [s.id for s in a] == [s.id for s in b]
    assert [s.input for s in a] == [s.input for s in b]
    assert len(a) == 2 * len(opsgym.FAMILIES)
    assert a[0].id == opsgym.generate(opsgym.FAMILIES[0], 10000, "easy").id


def test_repair_variant_checks_then_submits_and_never_leaks_the_reward(tmp_path):
    ds = opsgym_dataset("knapsack", "easy", "dev", 1)
    t = opsgym.Task.from_dict(ds[0].metadata["opsgym"])
    every_item = json.dumps({"items": list(range(t.instance["n_items"]))})
    ref = json.dumps(t.reference.solution)
    outputs = [
        ModelOutput.for_tool_call(M, "check_solution", {"answer": every_item}),
        ModelOutput.for_tool_call(M, "check_solution", {"answer": ref}),
        ModelOutput.for_tool_call(M, "submit", {"answer": ref}),
    ]
    log = _run(opsgym_repair(family="knapsack", split="dev", num_tasks=1), outputs, tmp_path)
    (sample,) = log.samples
    s = sample.scores["opsgym_repair"]
    assert s.value == pytest.approx(1.0) and s.metadata["optimal"] and s.metadata["checks"] == 2
    tool_msgs = [m.text for m in sample.messages if m.role == "tool" and m.function == "check_solution"]
    assert tool_msgs[0].startswith("Feasible: no") and "Objective" in tool_msgs[1]
    for text in tool_msgs:
        assert "reward" not in text.lower() and "reference" not in text.lower() and "gap" not in text.lower()


def test_repair_check_limit(tmp_path):
    ref = json.dumps(opsgym.Task.from_dict(opsgym_dataset("knapsack", "easy", "dev", 1)[0].metadata["opsgym"]).reference.solution)
    outputs = [ModelOutput.for_tool_call(M, "check_solution", {"answer": ref}) for _ in range(2)]
    outputs.append(ModelOutput.for_tool_call(M, "submit", {"answer": ref}))
    log = _run(opsgym_repair(family="knapsack", split="dev", num_tasks=1, max_checks=1), outputs, tmp_path)
    msgs = [m.text for m in log.samples[0].messages if m.role == "tool" and m.function == "check_solution"]
    assert msgs[1].startswith("Check limit reached")


def test_roles_use_the_roles_scorer_and_stay_sealed(tmp_path, monkeypatch):
    monkeypatch.delenv("OPSGYM_ROLES_UNSEAL", raising=False)
    with pytest.raises(roles.SealedSeedError):
        opsgym_dataset("roles_jobshop", "easy", "test", 1)
    with pytest.raises(ValueError):
        opsgym_repair(family="roles_jobshop", split="dev", num_tasks=1)
    ds = opsgym_dataset("roles_jobshop", "easy", "dev", 1)
    rt = roles.RoleTask.from_dict(ds[0].metadata["opsgym"])
    log = _run(opsgym_task(family="roles_jobshop", split="dev", num_tasks=1),
               [ModelOutput.from_content(M, _fenced(rt.reference.solution))], tmp_path)
    (s,) = _scores(log, "opsgym_roles_scorer")
    assert s.value == pytest.approx(roles.verify(rt, _fenced(rt.reference.solution)).reward)
    assert s.value == pytest.approx(1.0)


def test_bad_split_is_refused():
    with pytest.raises(ValueError):
        opsgym_dataset("knapsack", "easy", "holdout", 1)
