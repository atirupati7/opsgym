"""Loading stays permissive; scoring requires the installed task version."""

import pytest

import opsgym
from opsgym import roles
from opsgym.export import row_to_task, task_to_row
from opsgym.roles.core import RoleTask, VERSION


@pytest.mark.parametrize("loader", ["dict", "row"])
@pytest.mark.parametrize("version_delta", [-1, 0, 1])
def test_loaded_task_version(loader, version_delta, monkeypatch):
    original = opsgym.generate("knapsack", 10_000, "easy")
    answer = {"items": []}
    if loader == "dict":
        data = original.to_dict()
        load = opsgym.Task.from_dict
    else:
        data = task_to_row(original)
        load = row_to_task
    data["version"] += version_delta
    task = load(data)
    assert task.version == data["version"]
    if version_delta == 0:
        assert opsgym.verify(task, answer, reward_mode="feasibility").feasible
        assert opsgym.verify(task, original.solve().solution).optimal
        return

    def unexpected_check(*args):
        pytest.fail("unsupported tasks must be rejected before checking answers")

    monkeypatch.setattr(opsgym.get_family(task.family), "check", unexpected_check)
    # A malformed answer must not bypass the version check either.
    for candidate in (answer, "not JSON"):
        with pytest.raises(ValueError) as exc:
            opsgym.verify(task, candidate, reward_mode="feasibility")
        message = str(exc.value)
        assert task.id in message
        assert f"knapsack v{task.version}" in message
        assert f"provides v{original.version}" in message


@pytest.mark.parametrize("version_delta", [-1, 0, 1])
def test_loaded_roles_task_version(version_delta, monkeypatch):
    original = roles.generate("jobshop", 10_000, "easy")
    data = original.to_dict()
    data["version"] += version_delta
    task = RoleTask.from_dict(data)
    assert task.version == data["version"]
    if version_delta == 0:
        assert roles.verify(task, {"action": "escalate"}).parsed
        return

    def unexpected_parse(*args):
        pytest.fail("unsupported roles tasks must be rejected before parsing answers")

    monkeypatch.setattr("opsgym.roles.core._parse", unexpected_parse)
    with pytest.raises(ValueError) as exc:
        roles.verify(task, {"action": "escalate"})
    message = str(exc.value)
    assert task.id in message
    assert f"roles-jobshop v{task.version}" in message
    assert f"provides v{VERSION}" in message
