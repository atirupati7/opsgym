"""TRL interfaces for the base families: rows, the reward function and the
environment_factory contract (checked directly; TRL itself is not installed in CI)."""

import inspect
import json

import pytest

import opsgym
from opsgym import splits
from opsgym.export import row_to_task
from opsgym.integrations.trl import (
    OpsToolEnv,
    environment_factory,
    grpo_dataset,
    grpo_rows,
    make_reward_func,
    reward_func,
)

FAMS = ["knapsack", "jobshop", "cvrp"]


def _rows(**kw):
    return list(grpo_rows(2, families=FAMS, difficulties=["easy"], time_limit=10, **kw))


def _optimal(row):
    return "Here it is:\n```json\n" + json.dumps(json.loads(json.loads(row["task"])["answer"])) + "\n```"


def test_rows_columns_and_default_split():
    rows = _rows()
    assert len(rows) == 6
    for r in rows:
        assert set(r) == {"prompt", "task", "task_id", "family", "difficulty", "seed"}
        assert r["prompt"][-1]["role"] == "user" and "```json" in r["prompt"][-1]["content"]
        assert r["seed"] >= 20_000 and json.loads(r["task"])["split"] == "train"
    plain = list(grpo_rows(1, families=["knapsack"], difficulties=["easy"], conversational=False))
    assert isinstance(plain[0]["prompt"], str)
    sys_rows = list(grpo_rows(1, families=["knapsack"], difficulties=["easy"], system_prompt="Be exact."))
    assert sys_rows[0]["prompt"][0] == {"role": "system", "content": "Be exact."}


def test_rows_refuse_the_sealed_split_and_read_no_test_seed():
    with pytest.raises(ValueError, match="sealed"):
        next(grpo_rows(1, split="test"))
    with splits.watch() as seen, splits.sealed():
        _rows()
        list(grpo_rows(1, split="dev", families=["knapsack"], difficulties=["easy"]))
    assert seen == []


def test_reward_func_scores_against_the_exact_optimum():
    rows = _rows()
    tasks = [r["task"] for r in rows]
    # Plain-text and conversational completions, as TRL passes them.
    assert reward_func([_optimal(r) for r in rows], task=tasks) == [1.0] * len(rows)
    conv = [[{"role": "assistant", "content": _optimal(r)}] for r in rows]
    assert reward_func(conv, task=tasks, prompts=[r["prompt"] for r in rows], completion_ids=None) == [1.0] * len(rows)
    assert reward_func(["no answer"] * len(rows), task=tasks) == [0.0] * len(rows)
    # A feasible, non-optimal answer gets exactly what opsgym.verify gives it.
    r = rows[1]  # knapsack: take nothing (feasible, objective 0)
    task = row_to_task(json.loads(r["task"]))
    empty = '```json\n{"items": []}\n```'
    assert reward_func([empty], task=[r["task"]]) == [opsgym.verify(task, empty).reward]
    # Dict-valued task columns (some loaders decode JSON) work too.
    assert reward_func([_optimal(r)], task=[json.loads(r["task"])]) == [1.0]


def test_reward_func_does_not_call_the_solver(monkeypatch):
    rows = _rows()

    def boom(*a, **k):
        raise AssertionError("the reference is in the row; scoring must not solve")

    monkeypatch.setattr(opsgym.core.Task, "solve", boom)
    assert reward_func([_optimal(r) for r in rows], task=[r["task"] for r in rows]) == [1.0] * len(rows)


def test_named_reward_modes():
    assert reward_func.__name__ == "opsgym_reward"
    feas = make_reward_func("feasibility")
    assert feas.__name__ == "opsgym_feasibility_reward"
    r = _rows()[1]
    assert feas(['```json\n{"items": []}\n```'], task=[r["task"]]) == [1.0]


def test_hf_dataset_round_trip():
    pytest.importorskip("datasets")
    ds = grpo_dataset(1, families=["knapsack"], difficulties=["easy", "medium"])
    assert len(ds) == 2 and set(ds.column_names) >= {"prompt", "task"}
    assert reward_func([_optimal(ds[0])], task=[ds[0]["task"]]) == [1.0]


def test_environment_factory_contract():
    env = environment_factory(max_checks=2)()
    assert isinstance(env, OpsToolEnv)
    # TRL: a callable reset, and every other public function is a tool with type hints and an Args docstring.
    tools = [n for n, _ in inspect.getmembers(type(env), predicate=inspect.isfunction)
             if n not in ("reset", "get_reward") and not n.startswith("_")]
    assert sorted(tools) == ["check", "submit"]
    for name in tools:
        fn = getattr(type(env), name)
        sig = inspect.signature(fn)
        assert sig.parameters["answer"].annotation in (str, "str") and sig.return_annotation in (str, "str")
        assert "Args:" in fn.__doc__ and "answer:" in fn.__doc__ and "Returns:" in fn.__doc__

    row = _rows()[0]
    with pytest.raises(ValueError, match="task"):
        env.reset(prompt=row["prompt"])
    prompt = env.reset(**row)
    assert "check tool" in prompt and "at most 2 checks" in prompt and env.get_reward() == 0.0
    answer = json.loads(json.loads(row["task"])["answer"])
    assert env.check("nonsense").startswith("Could not read")
    fb = env.check(json.dumps(answer))
    assert "Feasible: yes" in fb and "Reference" not in fb
    assert env.check(json.dumps(answer)) == "Check limit reached; submit your answer."
    fb = env.submit(json.dumps(answer))
    assert "Reward: 1.000000" in fb and env.get_reward() == 1.0
    assert env.submit("{}") == "No open task."
    # A fresh reset clears the episode.
    env.reset(**row)
    assert env.get_reward() == 0.0
