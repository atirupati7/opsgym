<div align="center">

# opsgym

**Train and test models on scheduling, routing and packing problems whose answers are scored exactly against a proven optimum, with no judge model.**

Headline: an exact solver proves the optimum on all 630 benchmark tasks, and simple
heuristics still leave up to 0.77 reward on the table (hard `roster_repair`, 30 sealed
test seeds: random 0.20, greedy 0.23, optimum 1.00). Receipt:
[`baselines_v0.md`](benchmarks/results/baselines_v0.md).

[![CI](https://github.com/skelf-labs/opsgym/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/skelf-labs/opsgym/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/skelf-labs/opsgym?style=flat-square)](https://github.com/skelf-labs/opsgym/releases/latest)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg?style=flat-square)](LICENSE)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-3776ab.svg?style=flat-square)](pyproject.toml)
[![Gymnasium](https://img.shields.io/badge/gymnasium-OpsGym%2F*--v0-9cf.svg?style=flat-square)](docs/environment.md)
[![Status](https://img.shields.io/badge/status-research-yellow.svg?style=flat-square)](#status)

[Results](#results) ·
[Quickstart](#quickstart) ·
[Families](#task-families) ·
[Roles](#roles-repair-with-stakes) ·
[Interfaces](#interfaces) ·
[Streams](#continual-learning-streams) ·
[Tasks spec](docs/tasks.md) ·
[Environment](docs/environment.md) ·
[Baselines](docs/baselines.md) ·
[Roles](docs/roles.md) ·
[Claims](CLAIMS.md) ·
[What doesn't work yet](#what-doesnt-work-yet) ·
[Repo map](#repository-map) ·
[Cite](#citation)

</div>

---

## The problem

Reinforcement learning on reasoning and agentic models needs tasks whose answers a
program can check. For many procedurally generated reasoning tasks, that check is a
match against a single correct answer. Operations problems such as scheduling,
routing, packing, rostering and batching allow a finer check. **Any answer can be checked
exactly for feasibility, its objective can be computed exactly, and an exact solver
can certify the optimum.** The reward can therefore say *how close to optimal* a
feasible answer is, without a judge model.

opsgym generates such tasks from a seed:

- **Seven task families**: five classic problems and two *perturb-and-repair* families.
  In the repair families, a feasible plan is broken by a seeded disruption and the
  agent must restore it.
- **Easy, medium and hard** presets, plus every generator knob exposed for curricula.
- **One exact verifier per family.** It checks feasibility, computes the objective,
  and reports the **optimality gap** against an exact reference: OR-Tools CP-SAT,
  or dynamic programming. The reference was proven optimal on every benchmark
  instance.
- **A reward defined exactly**: 0 if infeasible, else `max(0, 1 − gap)`
  ([spec](docs/tasks.md#reward)).
- **Deterministic**: a task is a pure function of (family, difficulty, seed), with
  fixed train/dev/test seed ranges.
- **Continual-learning streams**: four drifting sequences of task phases (new
  families, growing sizes, new constraint types, returning phases) with sealed
  evaluation sets and exact retention metrics ([streams](#continual-learning-streams)).

## Results

<!-- results:start -->
Mean reward over 30 test seeds per cell (`random / greedy`). The exact optimum
scores 1.00 everywhere: CP-SAT or exact DP **proved optimality on all 630
instances**. Infeasible answers score 0. Produced by
[`benchmarks/benchmark.py`](benchmarks/benchmark.py); raw rows in
[`baselines_v0.csv`](benchmarks/results/baselines_v0.csv); confidence intervals, gaps
and paired comparisons in [`docs/baselines.md`](docs/baselines.md).

| family | easy: random / greedy | medium: random / greedy | hard: random / greedy |
|---|---|---|---|
| `jobshop` | 0.62 / 0.93 | 0.46 / 0.89 | 0.33 / 0.86 |
| `cvrp` | 0.72 / 0.87 | 0.54 / 0.80 | 0.46 / 0.74 |
| `knapsack` | 0.71 / 0.98 | 0.82 / 0.97 | 0.80 / 0.96 |
| `rostering` | 0.63 / 0.88 | 0.34 / 0.78 | 0.27 / 0.61 |
| `order_batching` | 0.82 / 0.87 | 0.78 / 0.87 | 0.71 / 0.89 |
| `jobshop_repair` | 0.65 / 0.99 | 0.49 / 0.91 | 0.23 / 0.79 |
| `roster_repair` | 0.96 / 0.97 | 0.56 / 0.57 | 0.20 / 0.23 |

- **Room above simple heuristics.** The greedy heuristic leaves 0.11–0.26 reward
  (11–26% gaps) on medium and hard `jobshop`, `cvrp` and `order_batching`, 0.21 on
  hard `jobshop_repair`, 0.39 on hard `rostering`, and 0.77 on hard `roster_repair`.
- **Feasibility is the hard part in rostering and repair.** Greedy rostering gets
  stuck on 9 of 30 hard instances. Direct-substitution repair fails on 13 of 30
  medium and 23 of 30 hard `roster_repair` instances. Those difficulties
  deliberately include absences that no single substitute can cover.
- **Some cells are near-saturated by greedy**, and we flag them: `knapsack` (gap
  1.6–3.5%), `jobshop_repair` easy (0.7%) and `roster_repair` easy (optimal whenever
  feasible). Use them as curriculum stages, not as headline evaluations.
- **A small local language model scores below random.** Qwen2.5-1.5B-Instruct
  (4-bit, CPU, answering without reasoning) gives 2 feasible answers out of 210 easy
  tasks and is below the random baseline in every family. This is a floor for 1–2B
  models, not a statement about larger ones
  ([details](docs/baselines.md#language-model-baselines)).
<!-- results:end -->

## Quickstart

```bash
git clone https://github.com/skelf-labs/opsgym.git
cd opsgym
python -m venv .venv && . .venv/bin/activate     # Python 3.11–3.13
pip install -e .                                  # installs gymnasium and ortools
```

Generate a task, score answers against the exact optimum, then run the same kind of
task as a Gymnasium episode ([`examples/python/quickstart.py`](examples/python/quickstart.py);
CI runs this file and checks that it matches the block below):

<!-- quickstart:start -->
```python
import json

import gymnasium as gym

import opsgym  # also registers the OpsGym/* Gymnasium IDs

# 1. Plain API: generate a task, then score answers against the exact optimum.
task = opsgym.generate("jobshop", seed=7, difficulty="easy")
print(task.id)
print(task.prompt.splitlines()[0])

greedy = opsgym.get_family("jobshop").heuristic(task.instance)
score = opsgym.verify(task, "My schedule:\n```json\n" + json.dumps(greedy) + "\n```")
print(f"greedy: feasible={score.feasible} makespan={score.objective} "
      f"optimum={score.reference_objective} gap={score.gap:.3f} reward={score.reward:.3f}")

broken = {"start_times": [[0, 0, 0], [0, 0, 0], [0, 0, 0]]}
score = opsgym.verify(task, broken)
print(f"broken: feasible={score.feasible} reward={score.reward}")
print(f"        {score.violations[0]}")

# 2. Gymnasium: one step per episode; the action is the model's answer text.
env = gym.make("OpsGym/Knapsack-Easy-v0")
obs, info = env.reset(seed=0)
answer = json.dumps(opsgym.get_family("knapsack").heuristic(info["instance"]))
obs, reward, terminated, truncated, info = env.step(answer)
print(f"env: {info['task_id']} reward={reward:.3f} terminated={terminated}")
```
<!-- quickstart:end -->

Output:

<!-- quickstart-output:start -->
```
opsgym/jobshop-v0/easy/7
Job-shop scheduling. There are 3 jobs and 3 machines (numbered from 0). Each job is a sequence of operations; each operation needs one machine for a fixed duration. Operations are listed as (machine, duration):
greedy: feasible=True makespan=29 optimum=26 gap=0.115 reward=0.885
broken: feasible=False reward=0.0
        job 0: operation 1 starts at 0 before operation 0 ends at 4
env: opsgym/knapsack-v0/easy/1826704603 reward=1.000 terminated=True
```
<!-- quickstart-output:end -->

From the command line:

```bash
opsgym families                                          # list the families
opsgym generate cvrp --seed 3 --difficulty hard --prompt # print a prompt
opsgym generate cvrp --seed 3 --difficulty hard --solve > task.json
opsgym verify task.json answer.txt                       # score a model's answer
opsgym export --split test --n 100 --out test.jsonl      # a fixed evaluation set
```

## Task families

| family | problem | objective | answer | exact reference | IDs |
|---|---|---|---|---|---|
| `jobshop` | job-shop scheduling: jobs visit every machine in their own order | min makespan | start times | CP-SAT | `OpsGym/JobShop-*` |
| `cvrp` | capacitated vehicle routing from one depot | min total distance | routes | DP (Held–Karp + set partition) | `OpsGym/CVRP-*` |
| `knapsack` | 0/1 knapsack, one or two capacity dimensions | max value | item indices | DP | `OpsGym/Knapsack-*` |
| `rostering` | shift rostering with coverage, availability, rest and consecutive-day rules | min cost | one shift string per employee | CP-SAT | `OpsGym/Rostering-*` |
| `order_batching` | warehouse order batching with S-shape picker routing | min travel | batches of orders | DP (set partition) | `OpsGym/OrderBatching-*` |
| `jobshop_repair` | a schedule broken by machine slowdowns and maintenance windows | min makespan | start times | CP-SAT | `OpsGym/JobShopRepair-*` |
| `roster_repair` | a roster broken by absences and demand rises; hard cases need swap chains | min cost + 10 per changed entry | shift strings | CP-SAT | `OpsGym/RosterRepair-*` |

Each family has `Easy`, `Medium` and `Hard` IDs, in a single-step and an
`-Interactive` variant: for example `OpsGym/CVRP-Hard-v0` and
`OpsGym/CVRP-Hard-Interactive-v0`, 42 IDs in all, plus four stream IDs
([below](#continual-learning-streams)). Instance sizes, generator knobs,
rules, objectives and baselines are specified in [`docs/tasks.md`](docs/tasks.md).

## Roles: repair with stakes

Verifier-based RL is often said to miss role-level judgement: knowing why a plan is the
way it is, what must be preserved, and when to hand a decision to a human. The roles
line ([`docs/roles.md`](docs/roles.md)) makes that judgement exactly checkable. Each
task is a broken schedule or roster plus a history of notes: commitments to
stakeholders ("Ana must not be rostered on night shifts (N). Why: medical
restriction ..."), rules that a later note retired, and noise. The structured
commitments are never shown; the agent has only the text. It either repairs the plan
or escalates with a reason. **Escalation is correct exactly when CP-SAT proves that no
repair keeps the rules and every commitment in force** (3 tasks in every 10).

The reward is in [−1, 1]. A valid repair scores 0.5 to 1, depending on how close it
is to the minimal change. A correct escalation scores 1 and an unnecessary one 0.25. A
repair that breaks a rule scores 0, and a repair that keeps the rules but silently
breaks a commitment scores −1. Feasibility, commitments kept (by stakeholder), minimal
change, escalation precision and recall, and retired-rule handling are also reported
separately.

Mean reward on the **sealed test split** (seeds 0–29 per cell; the split is read
only by the final benchmark, and a test enforces this). Raw rows are in
[`roles_v0_test.csv`](benchmarks/results/roles/roles_v0_test.csv), and the full
tables, with 95% CIs, are in [`docs/roles.md#results`](docs/roles.md#results):

| family | setting | exact solver, notes ignored | best baseline | oracle | headroom |
|---|---|---|---|---|---|
| jobshop | easy / medium / hard | −0.93 / −0.87 / −1.00 | 0.79 / 0.79 / 0.69 (note-reading greedy) | 1.00 | 0.21 / 0.21 / 0.31 |
| roster | easy / medium / hard | −0.87 / −0.87 / −0.93 | 0.58 / 0.53 / 0.48 (note-reading greedy) | 1.00 | 0.43 / 0.48 / 0.53 |
| both | heldout (unseen phrasing) | −1.00 / −0.87 | 0.48 (always escalate) | 1.00 | 0.53 / 0.53 |
| both | heldout_kinds (unseen commitment kinds) | −0.87 / −0.87 | 0.61 (jobshop, note-reading greedy) / 0.48 (roster, always escalate) | 1.00 | 0.39 / 0.53 |

- **Optimising the checkable metric is not enough.** The exact minimal-change repair
  under the plain rules silently breaks a commitment on 172 of the 180 public test tasks.
- **The text carries all the information needed.** A regex reader followed by the exact
  solver scores 1.00 on all 180 public test tasks, the same as the oracle, which uses the
  hidden commitments.
- **Shuffled-notes control.** When each task is given another task's notes, every
  note-reading policy loses 0.26–1.89 reward on every public cell. The CIs exclude 0.
  The oracle and the policies that do not read notes change on 0 of 240 tasks.
- **Unseen phrasing.** On the sealed `heldout` setting the template reader recovers
  nothing, and the best baseline is always-escalate.
- **A 3B model escalates on everything.** Qwen2.5-3B-Instruct (4-bit, answer-only)
  escalated on all 60 sealed easy tasks: 0.475 on both families, the always-escalate
  score, against 0.79 and 0.58 for the note-reading greedy. With shuffled notes, 0 of 60
  rewards change ([details](docs/roles.md#language-model-baselines)).
- **Unseen commitment kinds (held-out generator variant).** The sealed `heldout_kinds`
  setting draws four commitment kinds that no public setting draws and no selection
  code knows (`apart`, `min_days`, `order`, `release`; a test enforces this). The
  template reader followed by the exact solver drops from 1.00 to 0.00 (jobshop) and
  −0.20 (roster). Receipt:
  [`roles_v0_test_heldout_kinds.md`](benchmarks/results/roles/roles_v0_test_heldout_kinds.md).

IDs: `OpsGym/Roles-<JobShop|Roster>-<Easy|Medium|Hard>-v0`. The roles line is also
available through reasoning-gym (`opsgym_roles_<family>`), the verifiers taskset
(`--taskset.family roles_roster`) and the LLM harness (`--families roles`).

## Interfaces

One core (`generate`, `verify`) with thin adapters:

| interface | how | status |
|---|---|---|
| Python API | `opsgym.generate(family, seed, difficulty) -> Task`, `opsgym.verify(task, answer) -> Score` | stable for v0 |
| Gymnasium | `OpsGym/<Family>-<Difficulty>-v0` (one step: prompt → answer → reward) and `...-Interactive-v0` (`check` for verifier feedback, then `submit`); text spaces; `check_env` passes on all 42 IDs in CI | stable for v0 |
| Streams | `opsgym.streams`: phase definitions, sealed evaluation sets, retention metrics, a curriculum sampler; Gymnasium `OpsGym/Stream-<Name>-v0` (`check_env` passes on all 4 IDs in CI); rows, a TRL reward function and a TRL `environment_factory` ([contract](docs/streams.md)) | metrics and Gymnasium stable for v0; trainer adapters experimental |
| TRL | `opsgym.integrations.trl`: training rows (`grpo_rows`, `grpo_dataset`; train split by default, test split refused), a `GRPOTrainer` reward function scored by `opsgym.verify` against the reference stored in each row, and an `environment_factory` with `check` and `submit` tools ([example](examples/python/trl_grpo.py), [docs](docs/training.md#trl-on-the-base-families)) | experimental; the contract is tested in CI (TRL not installed); a CPU plumbing smoke with a random-weight model is the only TRL run ([receipt](benchmarks/results/train/trl-base-smoke)) |
| OpenEnv | `python -m opsgym.integrations.openenv` (extra `openenv`): an OpenEnv server, one task per episode, MCP tools `get_task`, `check` and `submit`, reward from `opsgym.verify`; `reset(family, difficulty, seed)`, test split refused; `openenv.yaml` and Dockerfile in [`integrations/openenv/`](integrations/openenv) ([docs](docs/environment.md#other-interfaces), [example](examples/python/openenv_client.py)) | experimental; a scripted episode per family over WebSocket and `openenv validate` run in CI (openenv 1.2.0); no model has been run through it |
| reasoning-gym | `opsgym.integrations.reasoning_gym`: a `ProceduralDataset` with `score_answer`; `register()` adds `opsgym_<family>` to reasoning-gym's registry | experimental; tested against reasoning-gym 0.1.25 |
| verifiers | the `opsgym-verifiers` taskset (`verifiers.v1`, Python 3.11+): `vf-validate opsgym-verifiers --taskset.family cvrp --runtime.type subprocess` | experimental; tested against verifiers 0.5.1 |
| Inspect AI | `opsgym_inspect` (Python 3.11+): `inspect eval opsgym_inspect/opsgym -T family=knapsack` (single turn) and `opsgym_repair` (a ReAct agent with a `check_solution` tool that never reveals the reward), scored by `opsgym.verify` against the stored reference, no judge model ([docs](docs/environment.md#other-interfaces)) | experimental; tested end to end with Inspect's offline `mockllm/model` against inspect_ai 0.3.298; no real model evaluated through it yet |
| roles line | `opsgym.roles.generate` / `opsgym.roles.verify`, `OpsGym/Roles-*-v0`, reasoning-gym `opsgym_roles_*`, verifiers `roles_*`, LLM harness `--families roles` ([contract](docs/roles.md)) | experimental; baselines, plus one small-model floor on easy |
| LLM baseline | `python -m opsgym.baselines.llm`: prompts any OpenAI-compatible chat endpoint at temperature 0 with a fixed template, scores replies with `opsgym.verify`, and records every reply ([results](docs/baselines.md#language-model-baselines)) | experimental |
| datasets | `opsgym export` writes JSONL or a Hugging Face `datasets` dataset with fixed columns; splits by seed range (test 0–9,999, dev 10,000–19,999, train 20,000+). The test split is sealed: only final evaluation reads it, and a test fails if development code does ([sealed evaluation](docs/environment.md#sealed-evaluation)) | stable for v0 |

The environment contract (spaces, episodes, seeding, `info` keys) is in
[`docs/environment.md`](docs/environment.md). Install extras with
`pip install -e ".[hf,reasoning-gym,verifiers,inspect,openenv]"`.

## Continual-learning streams

Continual learning (learning new task types without forgetting old ones) is
usually measured with model-graded answers on public datasets that a model may
already have seen. opsgym streams give drifting task sequences with an exact
grader and generated, uncontaminated instances. A stream is a fixed, seeded
sequence of four phases; each phase has a training generator (train seeds) and a
sealed evaluation set (test seeds, never read by training or selection code, and
a test fails if they are).

| stream | Gymnasium ID | what drifts |
|---|---|---|
| `FamilyShift` | `OpsGym/Stream-FamilyShift-v0` | a new family each phase: knapsack → jobshop → cvrp → rostering |
| `ScaleDrift` | `OpsGym/Stream-ScaleDrift-v0` | jobshop, cvrp and rostering grow: easy → medium → hard → hard+ |
| `ConstraintDrift` | `OpsGym/Stream-ConstraintDrift-v0` | constraint types appear: shift-sequence rules, a second knapsack capacity, consecutive-day limits, day-off requests, machine maintenance windows |
| `Recurring` | `OpsGym/Stream-Recurring-v0` | A B A B: easy and hard phases alternate, to test retention and relearning |

From the evaluation matrix `R[i][j]` (score on phase `j` after training through
phase `i`), `opsgym.streams.retention_metrics` computes average accuracy, backward and
forward transfer (Lopez-Paz & Ranzato, 2017), forgetting, the area under the
retention curve and time-to-decay. A prioritised curriculum sampler, in the spirit
of prioritised level replay (Jiang et al., 2021), is included with uniform sampling
as its control.

<!-- streams-results:start -->
Baselines over 30 stream seeds (mean ± 95% CI; scores are mean verifier rewards on
the sealed evaluation sets; [details](docs/streams.md#baselines), raw rows in
[`benchmarks/results/streams/`](benchmarks/results/streams)). The learner is a **toy**:
an ε-greedy bandit that picks one of three fixed heuristics per family. It exists to
show that the metrics move.

| stream | greedy ACC | oracle ACC | toy bandit, sequential: ACC / BWT | toy bandit, uniform replay: ACC / BWT |
|---|---|---|---|---|
| `FamilyShift` | 0.780 | 1.000 | 0.836 ± 0.010 / 0.000 ± 0.000 | 0.836 ± 0.010 / 0.001 ± 0.002 |
| `ScaleDrift` | 0.792 | 1.000 | 0.787 ± 0.006 / −0.027 ± 0.010 | 0.789 ± 0.006 / −0.007 ± 0.009 |
| `ConstraintDrift` | 0.853 | 1.000 | 0.859 ± 0.002 / −0.002 ± 0.003 | 0.854 ± 0.005 / −0.002 ± 0.003 |
| `Recurring` | 0.792 | 1.000 | 0.805 ± 0.004 / −0.018 ± 0.011 | 0.809 ± 0.003 / −0.000 ± 0.010 |

- The bandit forgets when phases share its table entries (`ScaleDrift`,
  `Recurring`), and uniform replay reduces the forgetting. On `FamilyShift` no entry
  is shared and BWT is exactly 0, a built-in negative control.
- **The curriculum sampler is not better than uniform replay here.** Paired over the
  same seeds, three of four streams are ties, and the one interval that excludes 0 is
  +0.006 ± 0.005 ACC on `ConstraintDrift`. This is a demonstration on a toy learner,
  not evidence about real models.
<!-- streams-results:end -->

Contract, formulas and how a trainer should use a stream:
[`docs/streams.md`](docs/streams.md).

## Status

This is a research release (v0, not on PyPI). The main baselines are non-learned
(random, greedy, exact solver), plus a toy bandit on the streams. The only language-model results so far are floors:
one 1.5B open model on the easy base tasks, and one 3B open model on the easy roles tasks. No model has been trained on these tasks yet,
and model results are added only from committed runs. A GRPO training recipe for the roles line is ready to run on any
CUDA machine with one command, with its hypotheses and analysis plan registered in advance
([`docs/training.md`](docs/training.md)); so far it has run only as a CPU smoke test. The
instances are deliberately small, so that every reference optimum can be proven
in seconds.

CI runs the tests (including the golden task hashes), the quickstart and the base and
streams committed-baseline checks on Linux (Python 3.11 and 3.13), macOS (3.13) and Windows
(3.13). The committed roles rows are checked on Linux only (see below), and the verifiers
integration tests run on Linux with Python 3.13.

opsgym is built by [Skelf Labs](https://github.com/skelf-labs), an open-research AI
lab based in Scotland, as part of its work on environments whose rewards are
computed by the world rather than judged. Its warehouse simulator,
[WareMax](https://github.com/darg-labs/waremax), is the long-horizon counterpart
to the single-decision tasks here.

## What doesn't work yet

- **The only language-model result on the roles line is a negative one, on easy only.**
  Qwen2.5-3B-Instruct (4-bit, CPU, answer-only template `direct-v0`) escalated on all 60
  sealed easy tasks. That is exactly the always-escalate baseline (0.475), below the
  note-reading greedy, and it never attempted a repair, so the shuffled-notes control
  cannot show whether it reads the notes (0 of 60 rewards changed). On dev seeds its
  escalation reasons cite commitments that the *current* plan breaks, which every task's
  plan does by construction: the escalations are induced by the prompt, not by parse
  failures (all replies parse). Medium, hard and the held-out settings were not run with
  this model at the time of writing, and neither was a reasoning prompt or a larger model
  ([details](docs/roles.md#language-model-baselines)).
- **Committed roles rows reproduce exactly on Linux only.** When several repairs tie at
  the optimum, CP-SAT (one worker, seed 0) can return a different one on Windows than
  on Linux. Rewards of the exact policies are unaffected; rewards of policies that
  solve under the wrong commitments (blind solver, shuffled notes) can flip between
  `silent_break` and `valid_repair` on such ties (2 of 216 dev rows on Windows). CI
  checks the committed rows on Linux and runs the test suite on macOS and Windows.
- **The roster baselines are weak.** Both roster greedies use direct substitution only
  (no swap chains). On roster hard, the note-reading greedy finds a valid repair on none
  of the 21 solvable test tasks and degenerates to always-escalate. Part of the roster
  headroom therefore reflects a weak heuristic, not only missing judgement.
- **Roles judgement is narrow.** There are seven templated commitment kinds and two
  phrasing banks. A commitment is either in force or retired, never negotiable. The
  free-text escalation reason is not scored; only the cited note ids are checked against
  the solver. The reward weights (0.25 for an unnecessary escalation, −1 for a silent
  break) are design choices, not calibrated against people.
- **Roles generation calls a solver.** Generating a roles task (so a `reset`) took a median
  of 0.13–2.8 s per cell on the sealed run (2.8 s for jobshop hard, on a loaded
  machine), against milliseconds for the other families. Generation is deterministic only because every verdict it uses is
  proven. A solver timeout on an overloaded machine would change the task, although
  none occurred in the benchmarks.
- **Roles sizes differ from the base families.** Hard `roles/jobshop` is 6 × 6, not the
  base 8 × 6, because the minimal-deviation objective is slow to prove. The `heldout`
  setting exists at medium size only.
- **No model has been trained yet.** The GRPO recipe in [`train/`](train)
  ([`docs/training.md`](docs/training.md)) has run only as a CPU smoke test of its
  plumbing (a 0.5B model, a few steps); its GPU path and its cost estimate are untested.
- **No model has been trained on a stream.** The only learning result on the
  streams is a toy bandit, and the curriculum sampler showed no reliable advantage
  over uniform replay with it.
- **Stream trainer adapters are untested with the real trainers.** The TRL reward
  function and `environment_factory` follow TRL 1.20's documented contract and are
  tested against it directly, but TRL is not installed in CI and no run has used
  them. The reasoning-gym and verifiers adapters are not stream-aware.
- **Constraint drift is limited to existing constraint types.** Routing has no time
  windows yet. The last `ConstraintDrift` phase swaps job-shop for job-shop *repair*
  to bring in maintenance windows, which also changes the kind of task.
- **Stream evaluation sets are fixed** (30 tasks per component), so stream-seed
  intervals reflect training randomness only. Time-to-decay is censored at the end of
  a four-phase stream.
- **The only language-model result on the base families is a floor.** One 1.5B model,
  4-bit, on CPU, on the 210 easy tasks only. Medium and hard were not run, because they
  would not fit the compute budget, and neither was a reasoning prompt beyond a 10-task
  diagnostic. Its outcomes were re-scored once from the stored replies, after the
  `bad format` outcome was widened to type and shape errors: 60 rostering replies moved
  from `infeasible` to `bad format`, rewards unchanged, no model call
  ([details](docs/baselines.md#language-model-baselines)).
- **Several base cells are near-saturated by greedy**: `knapsack` at every difficulty
  (gap 1.6–3.5%), `jobshop_repair` easy (0.7%) and `roster_repair` easy (optimal
  whenever feasible). They discriminate only weak policies.
- **The base heuristics are simple.** They are standard constructions, not tuned
  metaheuristics. The `roster_repair` baselines use direct substitution only and fail
  on 13 of 30 medium and 23 of 30 hard instances, so part of that headroom reflects a
  weak heuristic.
- **Instances are small by design**, so that every optimum is proven in seconds. The
  exact DP references for `cvrp` and `order_batching` refuse more than 16 customers or
  orders. The tasks are single decisions (or a few checked attempts at one), not
  simulations with state that evolves over time.
- **The base test split was sealed in code after the v0 baselines ran.** The seed table
  predates every run, but the history cannot prove that no test seed was looked at
  while the heuristics were written, and the language-model floor's 3-task probe used
  its own test tasks. Test, dev and train come from the same generator; unlike the roles
  line, the base IDs have no held-out generator setting
  ([sealed evaluation](docs/environment.md#sealed-evaluation)).
- **The v0 baseline run did not record its machine** (only Python, OR-Tools and the
  process count), so its solve times are indicative only. New runs record the CPU.
- **CI covers macOS and Windows with one Python version.** The tests, the quickstart and
  the base and streams baseline checks run on Linux (Python 3.11 and 3.13) and on macOS
  and Windows (Python 3.13 only). The committed roles rows are checked on Linux only, and
  the verifiers integration tests run only on Linux with Python 3.13.

## Repository map

| path | what it is |
|---|---|
| [`src/opsgym/`](src/opsgym) | the package: `api.py` (`generate`, `verify`), `families/` (generators, checkers, exact references, greedy and random baselines), `envs.py` (Gymnasium), `splits.py` (seed table and the test-split seal), `roles/`, `streams/`, `integrations/` (reasoning-gym), `baselines/llm.py` (language-model harness), `export.py`, `cli.py` |
| [`src/opsgym_verifiers/`](src/opsgym_verifiers) | the `opsgym-verifiers` taskset for the verifiers library |
| [`src/opsgym_inspect/`](src/opsgym_inspect) | Inspect AI tasks (`opsgym`, `opsgym_repair`) and their scorers |
| [`train/`](train) | the GRPO recipe (a separate, locked uv project): `recipe.py`, `grpo.py`, `eval_checkpoint.py`, `run.sh`, `configs/` ([`docs/training.md`](docs/training.md)) |
| [`benchmarks/`](benchmarks) | `benchmark.py`, `roles_benchmark.py`, `streams_benchmark.py`; their committed outputs are in `benchmarks/results/` (`baselines_v0.*`, `llm/`, `roles/`, `streams/`) |
| [`docs/`](docs) | the contracts: [`tasks.md`](docs/tasks.md), [`environment.md`](docs/environment.md), [`baselines.md`](docs/baselines.md), [`roles.md`](docs/roles.md), [`streams.md`](docs/streams.md); the training recipe: [`training.md`](docs/training.md) |
| [`examples/`](examples) | `python/quickstart.py`, which CI runs and checks against this README; `python/trl_grpo.py`, GRPO with TRL on the base families; `python/inspect_eval.py`, an Inspect AI evaluation (offline by default) |
| [`tests/`](tests) | pytest suite: verifiers, generators, every Gymnasium ID, seals, integrations |
| [`requirements/`](requirements) | `ci-constraints.txt`, the locked dependency versions CI installs with |
| [`.github/`](.github) | `workflows/ci.yml` (lint, tests, quickstart, benchmark reproduction) and `workflows/release.yml` (manual or tag-triggered build) |
| [`CLAIMS.md`](CLAIMS.md) | the claim ledger: every number in this README and `docs/`, with its evidence file, command, commit and hardware |
| [`pyproject.toml`](pyproject.toml) | package metadata, extras, pytest and ruff settings |
| [`CITATION.cff`](CITATION.cff), [`LICENSE`](LICENSE) | how to cite; Apache-2.0 |
| [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), [`SECURITY.md`](SECURITY.md), [`RELEASING.md`](RELEASING.md) | how to contribute, conduct, private reporting of verifier exploits, the release procedure |
| `.gitignore` | ignored build and run outputs |

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Verifier audits are especially welcome. A
bug that lets an infeasible or suboptimal answer earn reward should be reported
privately ([`SECURITY.md`](SECURITY.md)).

## Citation

```bibtex
@software{opsgym,
  author  = {{Skelf Labs}},
  title   = {opsgym: procedural operations tasks with exact, solver-checked verifiers},
  url     = {https://github.com/skelf-labs/opsgym},
  version = {0.1.0},
  year    = {2026}
}
```

See also [`CITATION.cff`](CITATION.cff). Licensed under [Apache-2.0](LICENSE).
