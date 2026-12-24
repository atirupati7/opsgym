"""Gymnasium environments: env checker on every ID, determinism, and episodes."""

import json

import gymnasium as gym
import pytest
from gymnasium.utils.env_checker import check_env

import opsgym  # noqa: F401  (registers the IDs)
from opsgym.envs import all_env_ids, env_id

IDS = all_env_ids()


def test_id_count():
    assert len(IDS) == 7 * 3 * 2
    assert "OpsGym/JobShop-Easy-v0" in gym.registry and "OpsGym/RosterRepair-Hard-Interactive-v0" in gym.registry


@pytest.mark.parametrize("eid", IDS)
def test_check_env(eid):
    env = gym.make(eid)
    check_env(env.unwrapped, skip_render_check=True)
    env.close()


@pytest.mark.parametrize("eid", ["OpsGym/CVRP-Medium-v0", "OpsGym/RosterRepair-Hard-Interactive-v0"])
def test_reset_is_deterministic(eid):
    env = gym.make(eid)
    o1, i1 = env.reset(seed=123)
    o2, i2 = env.reset(seed=123)
    o3, _ = env.reset(seed=124)
    assert o1 == o2 and i1["task_seed"] == i2["task_seed"] and o1 != o3
    assert 20_000 <= i1["task_seed"] < 2**31  # default split: train


def test_split_and_task_seed_option():
    env = gym.make("OpsGym/Knapsack-Easy-v0", split="test")
    _, info = env.reset(seed=0)
    assert 0 <= info["task_seed"] < 10_000
    _, info = env.reset(options={"task_seed": 7})
    assert info["task_seed"] == 7 and info["task_id"] == "opsgym/knapsack-v0/easy/7"
    with pytest.raises(ValueError, match="outside every split"):
        env.reset(options={"task_seed": 2**31})


@pytest.mark.parametrize("family", opsgym.FAMILIES)
def test_single_step_episode_with_reference_answer(family):
    env = gym.make(env_id(family, "easy"))
    obs, info = env.reset(options={"task_seed": 3})
    task = opsgym.generate(family, 3, "easy", solve=True)
    assert obs == task.prompt
    answer = "```json\n" + json.dumps(task.reference.solution) + "\n```"
    obs, reward, terminated, truncated, info = env.step(answer)
    assert reward == 1.0 and terminated and not truncated
    assert info["score"]["optimal"] and "Feasible: yes" in obs
    with pytest.raises(RuntimeError):
        env.step(answer)


def test_interactive_check_then_submit():
    env = gym.make("OpsGym/JobShopRepair-Medium-Interactive-v0")
    obs, info = env.reset(options={"task_seed": 1})
    assert '"tool": "check"' in obs
    plan = info["instance"]["current_plan"]
    obs, r, term, trunc, info = env.step(json.dumps({"tool": "check", "answer": {"start_times": plan}}))
    assert r == 0.0 and not term and not trunc and "Feasible: no" in obs and info["tool"] == "check"
    fam = opsgym.get_family("jobshop_repair")
    fixed = fam.heuristic(env.unwrapped.task.instance)
    obs, r, term, trunc, info = env.step(json.dumps({"tool": "check", "answer": fixed}))
    assert "Feasible: yes" in obs and "Objective:" in obs and "Reference" not in obs
    obs, r, term, trunc, info = env.step(json.dumps({"tool": "submit", "answer": fixed}))
    assert term and not trunc and r == info["score"]["reward"] > 0


def test_interactive_truncates():
    env = gym.make("OpsGym/Knapsack-Easy-Interactive-v0", max_steps=2)
    env.reset(seed=0)
    _, r, term, trunc, _ = env.step("hello")
    assert not term and not trunc and r == 0.0
    obs, r, term, trunc, _ = env.step('{"tool": "check", "answer": {"items": []}}')
    assert trunc and not term and r == 0.0 and "Step limit" in obs


def test_step_before_reset_raises():
    env = gym.make("OpsGym/Knapsack-Easy-v0").unwrapped
    with pytest.raises(RuntimeError):
        env.step("{}")


def test_interactive_submit_without_answer():
    env = gym.make("OpsGym/Knapsack-Easy-Interactive-v0")
    try:
        env.reset(options={"task_seed": 10_000})
        obs, reward, terminated, truncated, info = env.step('{"tool": "submit"}')
        assert reward == 0.0 and terminated and not truncated
        assert info["score"]["parsed"] is False
        assert "Could not read an answer" in obs
        with pytest.raises(RuntimeError):
            env.step('{"tool": "submit"}')
    finally:
        env.close()


def test_interactive_check_without_answer_continues():
    env = gym.make("OpsGym/Knapsack-Easy-Interactive-v0")
    try:
        env.reset(options={"task_seed": 10_000})
        obs, reward, terminated, truncated, info = env.step('{"tool": "check"}')
        assert reward == 0.0 and not terminated and not truncated
        assert info["check"]["feasible"] is False
        assert info["check"]["violations"] and "Violations:" in obs
        _, _, terminated, truncated, _ = env.step('{"tool": "check"}')
        assert not terminated and not truncated
    finally:
        env.close()
