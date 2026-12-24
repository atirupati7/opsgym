# Environment contract

This page specifies the opsgym Gymnasium environments and the other agent
interfaces, as implemented in [`src/opsgym/envs.py`](../src/opsgym/envs.py),
[`src/opsgym/integrations/reasoning_gym.py`](../src/opsgym/integrations/reasoning_gym.py)
and [`src/opsgym_verifiers/`](../src/opsgym_verifiers). The tasks and the reward
are specified in [`tasks.md`](tasks.md).

- [Environment IDs](#environment-ids)
- [Spaces](#spaces)
- [Single-step episodes](#single-step-episodes)
- [Interactive episodes](#interactive-episodes)
- [Reward](#reward)
- [Seeding and determinism](#seeding-and-determinism)
- [Sealed evaluation](#sealed-evaluation)
- [`info` keys](#info-keys)
- [Other interfaces](#other-interfaces)
- [Isolation and safety](#isolation-and-safety)
- [Known limitations](#known-limitations)

## Environment IDs

`import opsgym` registers 42 IDs, one per (family, difficulty, mode):

```
OpsGym/<Family>-<Difficulty>-v0               single step
OpsGym/<Family>-<Difficulty>-Interactive-v0   multi step (check, then submit)
```

| `<Family>` | family | what it tests |
|---|---|---|
| `JobShop` | `jobshop` | sequencing under precedence and machine capacity |
| `CVRP` | `cvrp` | routing and capacity-feasible partitioning |
| `Knapsack` | `knapsack` | subset selection under one or two capacities |
| `Rostering` | `rostering` | assignment under coverage and labour rules |
| `OrderBatching` | `order_batching` | grouping orders under a closed-form travel model |
| `JobShopRepair` | `jobshop_repair` | diagnosing a broken schedule and restoring feasibility |
| `RosterRepair` | `roster_repair` | minimal-change repair of a broken roster, including swap chains |

The **roles line** adds six single-step IDs, `OpsGym/Roles-<JobShop|Roster>-<Easy|Medium|Hard>-v0`:
repair with stakes, where the agent reads a note history of commitments and
either repairs or escalates. Its contract (observation, the escalate action, the
reward in [-1, 1], the sealed test split) is in [`roles.md`](roles.md).

`import opsgym` also registers four continual-learning stream IDs,
`OpsGym/Stream-<Name>-v0` (`FamilyShift`, `ScaleDrift`, `ConstraintDrift`,
`Recurring`). Each episode is a single-step task as below, and the task
distribution advances through the stream's phases on a fixed schedule. Their
contract (schedule, seeding, extra `info` keys) is in [`streams.md`](streams.md#gymnasium).

`<Difficulty>` is `Easy`, `Medium` or `Hard`, the family's presets in
[`tasks.md`](tasks.md). Measured baseline gaps per ID are in
[`baselines.md`](baselines.md). Use those, not the labels, to judge difficulty.

Constructor arguments (all overridable through `gym.make`):

| argument | default | meaning |
|---|---|---|
| `params` | `None` | generator knob overrides, copied and applied to every episode; unknown names raise `ValueError` at construction |
| `split` | `"train"` | seed range tasks are drawn from: `train`, `dev` or `test` (sealed; [below](#sealed-evaluation)) |
| `reward_mode` | `"linear"` | `linear`, `binary` or `feasibility` ([`tasks.md#reward`](tasks.md#reward)) |
| `time_limit` | `30.0` | wall-clock limit (s) for the reference solve on a feasible answer |
| `render_mode` | `None` | `"ansi"` returns the last observation from `render()` |
| `max_steps` | `8` | interactive only: actions before truncation |

Generator knobs can also be overridden for one episode through reset options.
Reset overrides merge over the constructor overrides; later resets return to the
constructor settings. This applies to both single-step and interactive IDs:

```python
env = gym.make("OpsGym/Knapsack-Easy-v0", params={"n_items": 5}, split="dev")
obs, info = env.reset(seed=0)  # five items
obs, info = env.reset(options={"params": {"n_items": 6, "dims": 2}})
obs, info = env.reset()  # five items, default dimensions again
```

`info["params"]` is a copy of the episode's resolved knobs, including defaults.
Overrides use `+custom-<hash>` task IDs, as in the Python API. Without overrides
(or with an empty mapping), generated tasks and their IDs are unchanged.

## Spaces

Both spaces are `gymnasium.spaces.Text(max_length=32768, min_length=0,
charset=string.printable)`.

- **Observation:** the task prompt on `reset`, and verifier feedback after a `step`.
  All observations are ASCII printable. Prompts are 700 to 2,600 characters
  (measured over seeds 0–19 of every family and difficulty).
- **Action:** the model's answer text. It may contain reasoning; the answer object
  is extracted as described in [`tasks.md#answer-extraction`](tasks.md#answer-extraction).

There is no action mask, because the action is free text. The structured instance
is in `info["instance"]` for agents or tools that want it.

## Single-step episodes

- `reset(seed=None, options=None)` draws a task and returns `(prompt, info)`.
- `step(answer)` scores the answer with `opsgym.verify` and returns
  `(feedback, reward, terminated=True, truncated=False, info)`.
- The feedback states feasibility, the first 20 violations, and, if feasible, the
  objective, the reference objective, the gap and the reward.
- Calling `step` again before `reset` raises `RuntimeError`.

## Interactive episodes

The initial observation is the prompt followed by the protocol: every action must
contain one JSON object `{"tool": "check" | "submit", "answer": {...}}`.

| action | reward | episode | observation |
|---|---|---|---|
| `check` | 0 | continues | `Feasible: yes/no`, the violations, and the objective if feasible. The reference and gap are **not** revealed. |
| `submit` | the verifier's reward | `terminated=True` | the same feedback as the single-step env |
| unreadable | 0 | continues | a parse error message |

After `max_steps` actions without a `submit`, the episode ends with
`truncated=True` and reward 0. A `check` is the same exact verifier the final
reward uses. The interactive env therefore measures how well an agent uses
verifier feedback, which the single-step env cannot.

## Reward

The reward is computed by the verifier, never by a model. It is exactly
[`tasks.md#reward`](tasks.md#reward): 0 for unparseable or infeasible answers, and
`max(0, 1 − gap)` for feasible ones (default `linear` mode). Rewards are in
`[0, 1]`. Only the final (`submit`) step of an interactive episode is non-zero.
Episodes are short, so no discounting is applied or needed.

## Seeding and determinism

- `reset(seed=s)` seeds the env's `np_random`. The task seed is then drawn uniformly
  from the configured split's range. The same `seed` gives the same task.
  `options={"task_seed": k}` selects task `k` directly, whatever the split.
- The task for `(family, difficulty, task_seed)` is identical across Python 3.11–3.13
  and platforms (pure-Python generators; golden hashes are checked in CI).
- The reward for a given answer is deterministic whenever the reference is proven
  optimal, which held on every benchmark seed. Wall-clock time limits on the
  reference solve are the only source of non-determinism: on a heavily loaded
  machine, an unproven reference could differ.
- What does not replay: solve times, and which optimal solution CP-SAT returns
  across OR-Tools versions. Neither affects rewards.

## Sealed evaluation

The 42 base IDs share one seed table ([`splits.py`](../src/opsgym/splits.py)),
fixed in the first commit, before any baseline was run:

| split | seeds | who reads it |
|---|---|---|
| `test` | 0–9,999 | **sealed**: final evaluation only. The committed baselines use seeds 0–29 ([`baselines.md`](baselines.md)). |
| `dev` | 10,000–19,999 | development: writing or tuning heuristics, prompt templates and parsers (`benchmarks/benchmark.py --split dev`, `gym.make(..., split="dev")`) |
| `train` | 20,000–2³¹−1 | training: the default of every Gymnasium ID, the reasoning-gym dataset (`seed=20_000`) and stream training generators |

`opsgym.generate` and the Gymnasium `task_seed` option reject seeds past the end of the train split rather than generating a task that cannot be exported.

Only final-evaluation code reads the test split: `benchmarks/benchmark.py` (the
default `--split test`), the language-model harness, `opsgym export --split test`,
the verifiers taskset (an evaluation set, `split="test"` by default) and the
streams' evaluation sets. Two run-time tools enforce the seal:

- `with opsgym.splits.sealed(): ...` makes `opsgym.generate` raise
  `SealedSeedError` on any test-split seed. The `--split dev` benchmark path runs
  every cell inside it. Wrap your own development or training loop in it.
- `opsgym.splits.watch()` records every test-split task generated inside it.

[`tests/test_splits_seal.py`](../tests/test_splits_seal.py) fails if:

- any of the 42 IDs, with its default split, draws a test seed (reset and step);
- the reasoning-gym dataset's default, the `dev` and `train` exports, stream training
  or the `--split dev` benchmark path generates a test-split task;
- a family module (the generators, checkers and the greedy and random baselines)
  refers to a split, a seed range or the generator entry point: the baselines are
  functions of the instance only;
- a Python file outside the evaluation readers listed in the test names the test
  split.

Outside `sealed()`, `opsgym.generate` accepts every seed, so evaluation harnesses
and the quickstart (which uses seed 7) are unchanged.

What the seal does not cover:

- **It was added after the v0 baselines and the language-model floor were run.**
  The split table predates every run, and the greedy and random baselines are
  standard constructions with no tuned parameters
  ([`tasks.md`](tasks.md)). But the history cannot prove that no test seed was
  looked at while they were written. The language-model floor's 3-task probe,
  before the run, used tasks from its own test set
  ([`baselines.md`](baselines.md#language-model-baselines)).
- **There is no held-out generator setting for the base IDs.** Test, dev and train
  come from the same generator and presets. The roles line has one (the `heldout`
  phrasing, [`roles.md`](roles.md#sealed-evaluation)), and the `ScaleDrift` stream's
  `hard+` phase uses sizes beyond every preset ([`streams.md`](streams.md)).
- Explicit seeds are honoured. `OpsGymConfig(seed=0)`, `options={"task_seed": k}`
  and `split="test"` deliberately read the test split; that is how evaluation sets
  are built.

The roles line has its own, stricter seal (sealed tasks need an explicit
`unseal`; [`roles.md`](roles.md#sealed-evaluation)), and the streams seal their
evaluation sets against training code ([`streams.md`](streams.md)).

## `info` keys

| key | when | value |
|---|---|---|
| `task_id` | always | e.g. `opsgym/cvrp-v0/medium/20517` |
| `family`, `difficulty`, `task_seed` | `reset` | the task coordinates |
| `params` | `reset` | resolved generator knobs, including defaults (a copy) |
| `instance` | `reset` | the structured instance (JSON-serialisable) |
| `score` | single-step `step`, interactive `submit` | `Score.to_dict()`: parsed, feasible, objective, reference_objective, reference_proven_optimal, gap, reward, optimal, violations, metrics |
| `step`, `tool` | interactive `step` | the step count and the parsed tool name (or `None`) |
| `check` | interactive `check` | feasible, objective, violations |

## Other interfaces

**Python API** ([`api.py`](../src/opsgym/api.py)): `generate(family, seed,
difficulty) -> Task`, `verify(task, answer) -> Score`. Verification raises
`ValueError` when a task carries a different version from the installed family;
`roles.verify` applies the same rule to the roles version. Loading with
`Task.from_dict`, `row_to_task` or `RoleTask.from_dict` remains permissive so
exported tasks can still be inspected.

**reasoning-gym** ([`integrations/reasoning_gym.py`](../src/opsgym/integrations/reasoning_gym.py)):
`OpsGymDataset(OpsGymConfig(...))` follows reasoning-gym's `ProceduralDataset`
protocol. It is sized and indexable, yields `{"question", "answer", "metadata"}`,
and provides `score_answer(answer, entry) -> float`. Item `idx` is the task with seed
`config.seed + idx`, and `answer` is the reference solution as JSON. `config.seed`
defaults to 20,000, the start of the train split; seeds below 10,000 are the sealed
test split ([above](#sealed-evaluation)). Before 2026-12-17 the default was 0, a test seed. With
reasoning-gym installed, the dataset subclasses its `ProceduralDataset`, and
`register()` adds `opsgym_<family>` to its registry, so that
`reasoning_gym.create_dataset("opsgym_cvrp", difficulty="hard", seed=20_000, size=100)`
works. Tested against reasoning-gym 0.1.25.

**verifiers** ([`src/opsgym_verifiers/`](../src/opsgym_verifiers)): a
`verifiers.v1` taskset with taskset id `opsgym-verifiers` (extra `verifiers`,
Python 3.11+). Config: `family` (or `all`), `difficulty`, `split`, `num_tasks`,
`offset`, `time_limit`, `task.reward_mode`. The `@vf.reward` method returns the
opsgym reward for `trace.last_reply`, and an `@vf.metric` records feasible, optimal,
parsed and gap. `validate()` (the gold check) scores the stored reference solution.
Tested against verifiers 0.5.1. Its tests construct real `Trace` objects and score
them through the library's `Task.score`, and they run
`vf-validate opsgym-verifiers --runtime.type subprocess`, which performs the gold
check and the no-op check on each task. In verifiers 0.5 an environment is loaded
from its taskset id; there is no separate `load_environment` function to export.

**Inspect AI** ([`src/opsgym_inspect/`](../src/opsgym_inspect)): Inspect tasks
(extra `inspect`, Python 3.11+, tested against `inspect_ai` 0.3.298). `opsgym` is
single turn: the model answers the task prompt and the reply is scored by
`opsgym.verify` against the reference stored in the sample (`Score.value` is the
reward; `metadata` has parsed, feasible, optimal, gap, objective and violations).
Roles families (`family=roles_jobshop`, `roles_roster`) use `opsgym_roles_scorer`,
the roles reward in [-1, 1]. `opsgym_repair` is the agentic variant for the base
families: a ReAct agent with a `check_solution` tool, which returns the checker's
feasibility feedback but never the reward or the reference (at most `max_checks`
calls), and a `submit` tool. Its scorer is named `opsgym_repair`, so its scores
are reported separately. Task options: `family` (or `all`), `difficulty`,
`split` (default `test`, since this is an evaluation harness; use `dev` while
developing), `num_tasks`, `offset`, `reward_mode`, `time_limit`. The roles test
split stays sealed unless `OPSGYM_ROLES_UNSEAL=1` is set for a final evaluation.

```bash
pip install -e ".[inspect]"
inspect eval opsgym_inspect/opsgym --model <provider/model> -T family=knapsack -T split=dev -T num_tasks=20
inspect eval opsgym_inspect/opsgym_repair --model <provider/model> -T family=cvrp -T split=dev
inspect eval src/opsgym_inspect/tasks.py@opsgym --model mockllm/model   # from a checkout, offline
```

(`opsgym_inspect/<task>` resolves through the package's `inspect_ai` entry point
in a regular install; from an editable install, use the file path.) CI runs the
tasks end to end with Inspect's offline `mockllm/model`: reference answers score 1,
an unreadable reply scores 0, the repair agent's tool output never contains the
reward, and the roles test split refuses to generate. No real model has been
evaluated through this interface yet.

**OpenEnv server** ([`src/opsgym/integrations/openenv/`](../src/opsgym/integrations/openenv), extra
`openenv`): an OpenEnv `MCPEnvironment` serving one task per episode over HTTP,
WebSocket and MCP, for trainers and hubs that load OpenEnv environments. Start it
with `python -m opsgym.integrations.openenv` (or
`uvicorn opsgym.integrations.openenv.app:app`). `reset` takes `family`,
`difficulty`, `seed` and `split`; without a seed it takes the next unused seed of
the train split (or `dev`), and a seed in the sealed test split is refused. The
MCP tools are `get_task` (the prompt and the tool protocol), `check` (feasibility,
violations and objective, without the reference; at most 8 per episode) and
`submit` (scored by `opsgym.verify`; ends the episode). The terminal observation
has `done=True` and `reward` equal to the verifier's reward, and `state()` carries
the full `Score`. Tool calls count toward the episode, and return `done` and
`reward`, when sent as `step(CallToolAction(...))`; OpenEnv's `call_tool` is the
plain MCP path and does not. An episode that reaches `max_tool_calls` (default 32) without a
submission ends with reward 0. Defaults come from `OPSGYM_FAMILY`,
`OPSGYM_DIFFICULTY`, `OPSGYM_SPLIT` and `OPSGYM_MAX_TOOL_CALLS`.
[`integrations/openenv/`](../integrations/openenv) has the `openenv.yaml` manifest and a
Dockerfile; [`examples/python/openenv_client.py`](../examples/python/openenv_client.py) is a
scripted client. Its tests run a scripted episode per family over WebSocket and check
the reward equals `opsgym.verify`'s; CI also runs `openenv validate --url` against
the running server. Tested against openenv 1.2.0. The server has no authentication;
bind it to localhost or a private network.

**Export** ([`export.py`](../src/opsgym/export.py)): `opsgym export --split test
--n 100 --out test.jsonl` (or `--format hf` for `datasets.save_to_disk`). Rows have
fixed columns for every family, and `row_to_task(row)` plus `opsgym.verify` score
answers without re-solving.

All agent interfaces other than the Python API and Gymnasium are **experimental**:
they are tested against the real libraries, but no model has been trained or
evaluated through them yet.

## Isolation and safety

The environments execute nothing from the agent. An answer is parsed as JSON by the
Python standard library and checked by pure-Python code. The solvers only see
generated instances. Parsing work and feedback size are bounded
([`SECURITY.md`](../SECURITY.md)). No network access is needed or used.

## Known limitations

- Single-agent, short-horizon tasks: one decision (single step) or up to
  `max_steps` attempts at one decision (interactive). These are not simulations
  with state that evolves over time.
- Instances are small, so that exact optima can be proven in seconds; they are
  far below industrial scale.
- Heuristic baselines are simple, standard constructions, not tuned
  metaheuristics. On several cells the greedy is already optimal or near-optimal
  (see [`baselines.md`](baselines.md)).
- The only model baseline is a floor: a 1.5B open model on the easy tasks
  ([`baselines.md`](baselines.md#language-model-baselines)). Model results are
  added only from committed runs.
