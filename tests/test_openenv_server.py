"""OpenEnv server for the base families, driven by a scripted agent (no LLM).

The server runs in-process under uvicorn on a free localhost port; the agent talks
to it through OpenEnv's WebSocket client and submits the family's greedy heuristic
answer. The reward it receives must equal ``opsgym.verify``'s for the same task.
Skipped when the ``openenv`` extra is not installed; the CI ``openenv`` job installs it.
"""

from __future__ import annotations

import json
import socket
import threading
import time

import pytest

pytest.importorskip("openenv")
pytest.importorskip("fastmcp")
uvicorn = pytest.importorskip("uvicorn")

from openenv.core.env_server.mcp_types import CallToolAction, ListToolsAction  # noqa: E402

import opsgym  # noqa: E402
from opsgym import splits  # noqa: E402
from opsgym.integrations.openenv import OpsGymClient, OpsGymEnvironment  # noqa: E402
from opsgym.integrations.openenv.app import build_app  # noqa: E402

TOOLS = {"get_task", "check", "submit"}


def heuristic_answer(family: str, seed: int, difficulty: str = "easy") -> tuple:
    task = opsgym.generate(family, seed, difficulty)
    answer = opsgym.get_family(family).heuristic(task.instance)
    return task, json.dumps(answer)


def text(step_result) -> str:
    result = step_result.observation.result
    if hasattr(result, "data"):
        return str(result.data)
    if isinstance(result, dict):
        return str(result.get("data", result))
    return str(result)


@pytest.fixture(scope="module")
def server_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config = uvicorn.Config(build_app(max_tool_calls=6), host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 30
    while not server.started:
        assert time.time() < deadline, "server did not start"
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.mark.parametrize("family", opsgym.FAMILIES)
def test_scripted_episode_per_family_over_websocket(server_url, family):
    seed = 10_000 + opsgym.FAMILIES.index(family)
    task, answer = heuristic_answer(family, seed)
    expected = opsgym.verify(task, answer)
    with OpsGymClient(base_url=server_url).sync() as env:
        reset = env.reset(family=family, difficulty="easy", seed=seed)
        assert reset.observation.metadata["task_id"] == task.id
        assert {t.name for t in env.list_tools()} == TOOLS
        assert task.prompt in env.call_tool("get_task")

        checked = env.step(CallToolAction(tool_name="check", arguments={"answer": answer}))
        assert checked.done is False and checked.reward == 0.0
        assert ("Feasible: yes" if expected.feasible else "Feasible: no") in text(checked)

        last = env.step(CallToolAction(tool_name="submit", arguments={"answer": answer}))
        assert last.done is True
        assert last.reward == pytest.approx(expected.reward)
        assert f"Reward: {expected.reward:.6f}" in text(last)

        st = env.state()
        assert st.done and st.task_id == task.id and st.split == "dev" and st.checks == 1
        assert st.result["score"] == expected.to_dict()

        # After the end, further steps return the terminal observation again.
        again = env.step(CallToolAction(tool_name="get_task", arguments={}))
        assert again.done is True and again.reward == pytest.approx(expected.reward)


def test_unreadable_answer_scores_zero_and_budget_ends_the_episode(server_url):
    with OpsGymClient(base_url=server_url).sync() as env:
        env.reset(family="knapsack", seed=20_000)
        out = env.step(CallToolAction(tool_name="submit", arguments={"answer": "no idea"}))
        assert out.done is True and out.reward == 0.0
    with OpsGymClient(base_url=server_url).sync() as env:
        env.reset(family="jobshop", seed=20_001)
        result = None
        for _ in range(6):  # max_tool_calls=6 in the fixture; never submits
            result = env.step(CallToolAction(tool_name="get_task", arguments={}))
        assert result.done is True and result.reward == 0.0
        assert env.state().result["submitted"] is False


def test_sealed_test_seed_is_refused_over_websocket(server_url):
    with OpsGymClient(base_url=server_url).sync() as env:
        with pytest.raises(Exception, match="sealed"):
            env.reset(family="knapsack", seed=5)


def test_in_process_step_api_and_splits():
    env = OpsGymEnvironment(family="rostering", difficulty="easy", max_tool_calls=10)
    with splits.watch() as seen:
        first = env.reset()
        second = env.reset()
        dev = env.reset(split="dev")
    assert seen == []
    assert (first.metadata["seed"], second.metadata["seed"], dev.metadata["seed"]) == (20_000, 20_001, 10_000)
    assert {t.name for t in env.step(ListToolsAction()).tools} == TOOLS

    task, answer = heuristic_answer("rostering", 10_000)
    out = env.step(CallToolAction(tool_name="submit", arguments={"answer": answer}))
    assert out.done is True and out.reward == pytest.approx(opsgym.verify(task, answer).reward)

    with pytest.raises(ValueError, match="sealed"):
        env.reset(seed=0)
    with pytest.raises(ValueError, match="sealed"):
        env.reset(split="test")
    with pytest.raises(ValueError, match="not dev"):
        env.reset(seed=20_000, split="dev")
    with pytest.raises(ValueError, match="unknown family"):
        env.reset(family="tsp")
    with pytest.raises(ValueError, match="sealed"):
        OpsGymEnvironment(split="test")
