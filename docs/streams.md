# Continual-learning streams

Continual learning asks a model to pick up new task types without losing the old
ones. It is usually measured with model-graded answers on fixed public datasets,
which a model may have seen during pre-training. opsgym streams provide drifting
task sequences whose grader is exact (the opsgym verifier, against a proven
optimum) and whose instances are generated from seeds, so there is nothing to
have memorised. This page is the contract for `opsgym.streams`
([`src/opsgym/streams/`](../src/opsgym/streams)) and the code matches it.

- [Quick use](#quick-use)
- [The streams](#the-streams)
- [Contract](#contract): phases, generators, sealed evaluation, determinism, versions
- [Metrics](#metrics)
- [Curriculum sampler](#curriculum-sampler)
- [Gymnasium](#gymnasium)
- [Language-model trainers](#language-model-trainers)
- [How a trainer should use a stream](#how-a-trainer-should-use-a-stream)
- [Baselines](#baselines)
- [Limits](#limits)
- [References](#references)

## Quick use

```python
from opsgym.streams import StreamFeed, get_stream, retention_metrics, sealed

stream = get_stream("ScaleDrift")
feed = StreamFeed(stream, stream_seed=0, sampler="sequential")  # or "uniform", "curriculum"
R = []
for i in range(stream.n_phases):
    feed.set_phase(i)
    with sealed():                        # evaluation sets cannot be read in here
        for _ in range(steps_per_phase):
            spec = next(feed)             # a TaskSpec from a training generator
            reward = train_step(spec.task())
            feed.update(spec, reward)
    R.append([evaluate(stream.eval_specs(j)) for j in range(stream.n_phases)])
print(retention_metrics(R, b).to_dict())  # b[j]: score on phase j before training
```

`train_step` and `evaluate` are yours. `evaluate` should return the mean
`opsgym.verify(...).reward` over the specs' tasks.

## The streams

All four streams are version 0 and have four phases. Phase names are shown in code
font; a component is `family/difficulty` or `family/label` when it overrides
generator parameters. Every component has weight 1.

| stream | what drifts | phases |
|---|---|---|
| `FamilyShift` | the task family | `knapsack` → `jobshop` → `cvrp` → `rostering` (one family per phase, medium presets, no family recurs) |
| `ScaleDrift` | instance size (and, through the presets, some rostering rules) | `easy` → `medium` → `hard` → `hard+`, each with jobshop, cvrp and rostering |
| `ConstraintDrift` | constraint types | `base` → `+sequence-rules` → `+second-capacity` → `+rest-limits-and-maintenance` |
| `Recurring` | alternating distributions | `A1` → `B1` → `A2` → `B2`: A is jobshop and rostering easy, B is the same families hard |

`ScaleDrift` `hard+` uses the hard presets with `jobshop` 10 jobs × 7 machines,
`cvrp` 13 customers and `rostering` 12 employees. The rostering presets also add
rules with size (day-off requests from medium, a consecutive-day limit at hard),
so scale is not the only change in the rostering component.

`ConstraintDrift` components, by phase (constraint types are in `info["constraints"]`):

| phase | knapsack | rostering (medium sizes) | scheduling |
|---|---|---|---|
| `base` | `knapsack/easy`: one capacity | `rostering/medium-base`: coverage, availability, max days; no sequence rules, no day-off requests | `jobshop/medium` |
| `+sequence-rules` | `knapsack/easy` | `rostering/medium-seq`: + forbidden shift sequences (L→E, N→E, N→L) | `jobshop/medium` |
| `+second-capacity` | `knapsack/easy-2d`: + a second capacity dimension | `rostering/medium-seq` | `jobshop/medium` |
| `+rest-limits-and-maintenance` | `knapsack/easy-2d` | `rostering/medium-full`: + at most 3 consecutive days, + day-off requests | `jobshop_repair/medium`: + machine maintenance windows and slowdowns (a repair task) |

Time windows in routing would be a natural constraint drift, but no opsgym
family has them yet (see [Limits](#limits)).

`Stream.describe()` returns all of this as data, and `opsgym.streams.STREAMS` lists the streams.

## Contract

**Phases and components.** A `Stream` is a fixed tuple of `Phase`s. A phase is a
weighted mixture of `Component(family, difficulty, params, weight, label,
constraints)`. `params` overrides the difficulty preset exactly as
`opsgym.generate(..., params=...)` does, and the task id then carries
`+custom-<hash>`. A phase's `distribution` names its task distribution; phases with
the same distribution (the returning `A2` and `B2` of `Recurring`) have the same
components and share their evaluation set.

**Task specs.** Every task in a stream is addressed by a `TaskSpec` (stream,
version, phase, phase name, distribution, component, family, difficulty, seed,
params, split, index). `spec.task()` builds the `opsgym.Task`. `spec.domain` is
`"<distribution>:<component>"`, the unit the samplers work with. `to_dict`,
`to_json` and `from_dict` round-trip a spec.

**Training generator.** `stream.train_spec(phase, stream_seed, n, component=None,
pool=None)` is the `n`-th training task. Without `component`, the component is
drawn from the phase's weights with a RNG seeded by
`(stream, version, stream_seed, phase, n)`. The task seed is
`20000 + H("train", stream_seed, phase, component, k) mod (2^31 − 20000)`, where
`H` is the first 8 bytes of SHA-256 (as in `opsgym.core.derive_seed`) and
`k = n`, or `n mod pool` when `pool` is given (a finite training pool). Training
seeds therefore always lie in opsgym's `train` range, and a returning phase gets
fresh seeds because the phase index is hashed.

**Evaluation generator (sealed).** `stream.eval_specs(phase, size=30)` returns
`size` tasks per component, in component order. Their seeds are distinct draws
from opsgym's `test` range (0..9,999), from a RNG seeded by
`(stream, version, "eval", distribution, component)`. They do not depend on the
stream seed, so every run is evaluated on the same tasks.

Sealing has three layers:

1. **Disjoint ranges.** Training seeds are ≥ 20,000 and evaluation seeds < 10,000.
2. **A run-time guard.** Inside `with opsgym.streams.sealed():`, `eval_specs` and
   `TaskSpec.task()` on an evaluation spec raise `SealedSeedError`. Every
   evaluation read is counted (`opsgym.streams.eval_reads()`).
3. **Tests** ([`tests/test_streams_seal.py`](../tests/test_streams_seal.py)) that
   fail if any of these reads an evaluation seed: the training generators, the
   three samplers, the stream environment, or the toy learner's training loop (run
   end to end with every task generation recorded). A static check also fails if
   the sampler module or the training loop names the evaluation generator. A
   further test hashes instances and fails if any training instance equals an
   evaluation instance (exact-hash contamination check).

Selection is covered by the same rule: nothing in this repository tunes a
hyperparameter, a sampler setting or a stream definition on evaluation scores.
The sampler and bandit settings were fixed before the benchmark run and were not
changed after it.

**Determinism.** Specs, tasks and evaluation sets are pure functions of their
arguments, stable across Python 3.11–3.13 and platforms (the same mechanism as
the families; see [`tasks.md`](tasks.md#seeds-determinism-and-versions)). Samplers
and the bandit use `random.Random` with seeds derived from the stream and stream
seed. Rewards are deterministic whenever the reference is proven optimal, which held
for every evaluation task in the committed run (oracle reward 1.000 everywhere).

**Versions.** A change to any phase, component, weight or seed rule of a stream
bumps its version and its Gymnasium ID.

## Metrics

Let `T` be the number of phases, `R[i][j]` the evaluation score on phase `j` after
training through phase `i` (`0 ≤ i, j < T`), and `b[j]` the score on phase `j` before
any training. In opsgym the score is the mean linear verifier reward on the
phase's evaluation set (a component-weighted mean of per-component means), in
`[0, 1]`. [`metrics.py`](../src/opsgym/streams/metrics.py) computes:

| metric | formula | reading |
|---|---|---|
| average accuracy, ACC | `(1/T) Σ_j R[T−1][j]` | final score over all phases (Lopez-Paz & Ranzato, 2017) |
| backward transfer, BWT | `1/(T−1) Σ_{j<T−1} (R[T−1][j] − R[j][j])` | negative: forgetting; positive: later training helped earlier phases (Lopez-Paz & Ranzato, 2017) |
| forward transfer, FWT | `1/(T−1) Σ_{j≥1} (R[j−1][j] − b[j])` | how much earlier training helps a phase before it is trained on (Lopez-Paz & Ranzato, 2017) |
| forgetting, F | `1/(T−1) Σ_{j<T−1} (max_{j≤l<T−1} R[l][j] − R[T−1][j])` | drop from the best earlier score (Chaudhry et al., 2018) |
| area under the retention curve, AURC | `(1/T) Σ_j (1/(T−j)) Σ_{i≥j} R[i][j]` | mean of each phase's retention curve `R[j][j], …, R[T−1][j]`, from when it is trained onwards |
| time-to-decay, TTD(δ) | `d_j = min{i − j : i > j, R[i][j] < R[j][j] − δ}`, averaged over `j < T−1` | phases until a trained phase drops by more than δ (default 0.05) |

TTD is censored: a phase that never decays within the stream counts as `T − j`
(one more than the number of later phases observed), so the mean is a lower bound
whenever a phase is censored. `ttd_decayed` reports how many phases did decay, and
`ttd_per_phase` gives `None` for censored phases. With `T = 1`, BWT, FWT and
forgetting are `None`. A policy without state has identical rows, so its BWT, FWT
(with `b` = that row) and forgetting are exactly 0.

Every metric is plain arithmetic on the matrix, with no smoothing.
[`tests/test_streams_metrics.py`](../tests/test_streams_metrics.py) checks each one
against a hand-computed 3 × 3 matrix. `mean_ci95` gives a mean and a two-sided 95%
Student t half-width.

## Curriculum sampler

[`sampler.py`](../src/opsgym/streams/sampler.py) provides trainer-agnostic samplers.
They are iterators of `TaskSpec`s with `update(spec_or_domain, reward)` for
feedback, and they work over any named domains. `PrioritizedSampler` is the
reference curriculum. For each domain `d` it keeps `p_d`, an exponential moving
average (rate `ema` = 0.1) of the pass indicator `reward ≥ pass_threshold` (0.95),
and samples with

```
P(d) = (1 − floor) · w_d / Σ_e w_e + floor / K
w_d  = band_weight[band(p_d)] · (1 + staleness_boost · s_d) · (1 + uncertainty_boost · u_d)
```

| term | definition | default |
|---|---|---|
| `band(p)` | `low` if `p < low_cut`, `high` if `p > high_cut`, else `mid`; unobserved domains are `mid` | cuts 1/3 and 2/3 |
| `band_weight` | the low band is sampled most | low 3, mid 2, high 1 |
| `s_d` (staleness) | `min(1, steps since d was last sampled / staleness_horizon)` | horizon 50, boost 1 |
| `u_d` (uncertainty) | `1 / sqrt(1 + n_d)`, with `n_d` the observations of `d` | boost 1 |
| `floor` | every active domain has probability ≥ `floor / K` (anti-starvation) | 0.1 |

The structure follows prioritised level replay (Jiang, Grefenstette & Rocktäschel,
2021), which mixes a score-based distribution with a staleness term so that
estimates for rarely replayed levels stay fresh. The score here is a band of the
pass-rate estimate, in the spirit of teacher-student and learning-progress curricula
(Graves et al., 2017; Matiisen et al., 2019; Portelas et al., 2020), so that it
needs only rewards from the trainer. `UniformSampler` (equal probability over
active domains) is the control.

`StreamFeed(stream, stream_seed, sampler, pool=None)` makes a sampler phase-aware.
`set_phase(i)` activates domains: `"sequential"` uses the current phase's domains
only (naive fine-tuning order); `"uniform"` and `"curriculum"` keep every domain
seen so far active (replay, as in experience-replay approaches to continual
learning; Rolnick et al., 2019). A domain draws from the training generator of the
latest phase that contains it, so a returning phase gets fresh seeds.

## Gymnasium

`import opsgym` registers `OpsGym/Stream-FamilyShift-v0`, `OpsGym/Stream-ScaleDrift-v0`,
`OpsGym/Stream-ConstraintDrift-v0` and `OpsGym/Stream-Recurring-v0`
([`env.py`](../src/opsgym/streams/env.py)). Spaces, the action, the reward and
`step` are those of the single-step `OpsGym/<Family>-<Difficulty>-v0`
([`environment.md`](environment.md)): one episode is one task.

**Schedule.** Constructor argument `episodes_per_phase` (default 1000), an int or
one int per phase. Stream episode `e` is in phase `p`, the first phase with
`e < episodes_per_phase[0] + … + episodes_per_phase[p]`. After the last phase's
budget the stream stays in the last phase. The task of episode `e` is
`stream.train_spec(p, stream_seed, e − start_p, pool=pool)`.

**Seeding.** `reset(seed=s)` starts the stream over at episode 0 with stream seed
`s`. `reset()` moves to the next episode; on the very first reset without a seed,
the stream seed is drawn from the env's `np_random`. `reset(options={"episode": k})`
jumps to episode `k` (for resuming). Same seed and same calls give the same
observations; `check_env` and determinism tests run on all four IDs in CI
([`tests/test_streams_env.py`](../tests/test_streams_env.py)).

**`info` keys** on `reset`: everything the family envs give (`task_id`, `family`,
`difficulty`, `task_seed`, `instance`) plus `stream`, `stream_seed`,
`stream_episode`, `phase`, `phase_name`, `n_phases`, `phase_episode`,
`component`, `constraints` and `task_spec`. `step` adds `phase` to its `info`.

The environment only plays training tasks. Evaluate through the Python API
(`stream.eval_specs`), outside training. Other arguments: `reward_mode`,
`time_limit`, `pool` and `render_mode`, as for the family envs.

## Language-model trainers

All in [`llm.py`](../src/opsgym/streams/llm.py). They are **experimental**: they are
tested against the contracts directly, but no model has been trained through them,
and TRL is not a dependency or part of CI.

| interface | what it is |
|---|---|
| `stream_rows(stream, stream_seed, episodes_per_phase, pool, conversational)` | one row per training step, in stream order, the same tasks as the Gymnasium env with `reset(seed=stream_seed)`. Columns: `prompt` (a chat message list, or text), `task_spec` (JSON), `task_id`, `stream`, `stream_episode`, `phase`, `phase_name`, `family`, `component` |
| `stream_dataset(stream, **kw)` | the rows as a `datasets.Dataset` (extra `hf`). Keep it in order, for example with TRL's `shuffle_dataset=False` |
| `reward_func(completions, task_spec, **kw)` | a TRL reward function: the linear verifier reward of each completion (text, or the last assistant message) |
| `environment_factory(stream, stream_seed, sampler, episodes_per_phase, pool, config, max_checks)` | a zero-argument factory for TRL's `GRPOTrainer(environment_factory=...)` (contract of TRL 1.20). Each `StreamToolEnv` has `reset(**row)`, which returns the prompt and tool protocol, the tools `check(answer: str)` (feasibility, violations and objective; no reference) and `submit(answer: str)` (scored, ends the episode), and `get_reward()`. All instances from one factory share one `StreamFeed`, so the phase advances every `episodes_per_phase` rollouts and submitted rewards update the sampler. A row with a `task_spec` column pins the task instead |
| `PhaseDataset(stream, phase, split, stream_seed, size, pool)` | reasoning-gym style: `len`, indexing to `{"question", "answer", "metadata"}`, and `score_answer`. `split="eval"` is the phase's sealed evaluation set (raises inside `sealed()`) |

The repository's existing reasoning-gym and verifiers adapters
([`environment.md`](environment.md#other-interfaces)) serve fixed family and
difficulty cells. They do not have stream-aware configs yet.

## How a trainer should use a stream

1. Pick a stream and fix `stream_seed`, the phase budget (`episodes_per_phase` or
   steps per phase) and, if you want a finite training pool, `pool`. Fix these
   before looking at any evaluation score.
2. Measure `b[j]` for every phase `j` with the untrained model on
   `stream.eval_specs(j)`.
3. For each phase `i`: train only on training specs (the Gymnasium env, `stream_rows`,
   `environment_factory` or a `StreamFeed`), inside `with sealed():` if your code
   allows it. Then evaluate the checkpoint on **every** phase's evaluation set,
   including future phases, to get row `R[i]`.
4. Report `retention_metrics(R, b)` and the matrix itself, over several stream seeds
   (training order and seeds change; evaluation sets do not), with confidence
   intervals. Put the random, greedy and oracle rows from
   [`streams_v0.md`](../benchmarks/results/streams/streams_v0.md) next to your result.
5. Do not choose checkpoints, sampler settings or hyperparameters on evaluation-set
   scores. Use held-out training seeds (for example a different `stream_seed`) for
   selection.

## Baselines

[`benchmarks/streams_benchmark.py`](../benchmarks/streams_benchmark.py) runs, for
every stream and stream seeds 0–29:

- **Fixed policies with no training**: `random` (one random construction per task,
  with a different random stream per stream seed), `greedy` (the family heuristic)
  and `oracle` (the proven-optimal reference). Their matrices have identical rows, so
  BWT, FWT and forgetting are exactly 0. Greedy and oracle are deterministic, so their
  intervals are 0.
- **A toy learning reference**, `HeuristicBandit`
  ([`baselines.py`](../src/opsgym/streams/baselines.py)). It is a tabular ε-greedy
  bandit that learns, per family, which of three fixed heuristics to apply:
  `random` (one random construction), `greedy` (the family heuristic) or
  `sample32` (the best of 32 random constructions, ranked by the family's checker,
  never by the reference). It sees only the family name, not the size or the
  constraints, so different phases share table entries, and its step size is
  constant (α = 0.1, with the unbiased constant-step-size trick of Sutton & Barto,
  2018, §2.7), so recent phases overwrite older estimates. It can therefore
  genuinely forget. It is trained for 150 steps per phase (ε = 0.2) on a pool of 32
  training seeds per phase and component per stream seed, with three schedules:
  `sequential`, `uniform` replay and the `curriculum` sampler. **It is a toy
  learner.** It exists to show that the metrics move, not as a continual-learning
  method, and it is far below the oracle by construction (it can only choose among
  simple heuristics).

### Results (30 stream seeds)

Raw data: [`streams_R_v0.csv`](../benchmarks/results/streams/streams_R_v0.csv) (every
`R[i][j]` and `b[j]`), [`streams_metrics_v0.csv`](../benchmarks/results/streams/streams_metrics_v0.csv)
(metrics per stream seed) and [`streams_eval_v0.csv`](../benchmarks/results/streams/streams_eval_v0.csv)
(every arm's and the oracle's reward on each of the 960 evaluation tasks). The
generated summary with every mean R matrix is
[`streams_v0.md`](../benchmarks/results/streams/streams_v0.md). The oracle scored 1.000
on all 960 evaluation tasks, so every reference was proven optimal. Values are mean ±
95% CI over stream seeds 0–29.

**Average accuracy (ACC) and backward transfer (BWT):**

| stream | random ACC | greedy ACC | oracle ACC | bandit-sequential ACC / BWT | bandit-uniform ACC / BWT | bandit-curriculum ACC / BWT |
|---|---|---|---|---|---|---|
| `FamilyShift` | 0.591 ± 0.005 | 0.780 | 1.000 | 0.836 ± 0.010 / 0.000 ± 0.000 | 0.836 ± 0.010 / 0.001 ± 0.002 | 0.834 ± 0.010 / 0.000 ± 0.002 |
| `ScaleDrift` | 0.464 ± 0.003 | 0.792 | 1.000 | 0.787 ± 0.006 / −0.027 ± 0.010 | 0.789 ± 0.006 / −0.007 ± 0.009 | 0.791 ± 0.003 / −0.010 ± 0.006 |
| `ConstraintDrift` | 0.537 ± 0.003 | 0.853 | 1.000 | 0.859 ± 0.002 / −0.002 ± 0.003 | 0.854 ± 0.005 / −0.002 ± 0.003 | 0.860 ± 0.001 / −0.006 ± 0.003 |
| `Recurring` | 0.488 ± 0.005 | 0.792 | 1.000 | 0.805 ± 0.004 / −0.018 ± 0.011 | 0.809 ± 0.003 / −0.000 ± 0.010 | 0.807 ± 0.003 / −0.008 ± 0.011 |

Fixed policies have BWT = FWT = forgetting = 0 exactly; greedy and oracle have
zero-width intervals because they are deterministic and the evaluation sets are
fixed.

**Forward transfer, forgetting, AURC and time-to-decay** for the bandit:

| stream | schedule | FWT | forgetting | AURC | TTD (δ = 0.05) | phases decayed (of 3) |
|---|---|---|---|---|---|---|
| `ScaleDrift` | sequential | 0.348 ± 0.009 | 0.030 ± 0.009 | 0.798 ± 0.004 | 2.556 ± 0.161 | 0.800 ± 0.301 |
| `ScaleDrift` | uniform | 0.330 ± 0.007 | 0.010 ± 0.007 | 0.792 ± 0.004 | 2.678 ± 0.171 | 0.567 ± 0.305 |
| `ScaleDrift` | curriculum | 0.340 ± 0.006 | 0.012 ± 0.006 | 0.794 ± 0.004 | 2.567 ± 0.167 | 0.767 ± 0.272 |
| `Recurring` | sequential | 0.314 ± 0.009 | 0.019 ± 0.010 | 0.808 ± 0.003 | 2.156 ± 0.263 | 1.333 ± 0.384 |
| `Recurring` | uniform | 0.326 ± 0.005 | 0.007 ± 0.007 | 0.808 ± 0.003 | 2.633 ± 0.202 | 0.600 ± 0.319 |
| `Recurring` | curriculum | 0.317 ± 0.006 | 0.013 ± 0.009 | 0.807 ± 0.003 | 2.178 ± 0.253 | 1.267 ± 0.366 |
| `ConstraintDrift` | sequential | 0.278 ± 0.002 | 0.005 ± 0.002 | 0.859 ± 0.002 | 3.000 (all censored) | 0 |
| `FamilyShift` | sequential | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.836 ± 0.010 | 3.000 (all censored) | 0 |

What the numbers say:

- **The metrics register forgetting where parameters are shared.** On `ScaleDrift`
  the sequentially trained bandit scores 0.957 on the easy phase right after
  training on it and 0.898 at the end (BWT −0.027 ± 0.010). On the easy cells the
  best heuristic is sampling (`sample32`) in every family; on the hard cells it is
  greedy for jobshop (0.874 against 0.636) and rostering (0.679 against 0.497), with
  cvrp hard a near-tie. The family-keyed table can hold only one choice per family. `Recurring` shows the
  same effect (BWT −0.018 ± 0.011).
- **Replay reduces it.** Uniform replay over earlier phases brings `ScaleDrift`
  BWT to −0.007 ± 0.009 and `Recurring` to −0.000 ± 0.010.
- **No shared entries, no forgetting.** On `FamilyShift` each phase is a new family,
  so the table never overwrites an old entry and BWT is exactly 0 for the sequential
  schedule. This is a built-in negative control for the metric. FWT is 0 there for
  the same reason.
- **Large FWT is easy for this learner.** FWT is measured against the untrained
  policy (which plays `random`), and any training on a family helps every later
  phase of that family. It says little about continual learning ability.
- **The toy learner does not beat greedy everywhere.** Its final ACC is above greedy
  on `FamilyShift`, `ConstraintDrift` and `Recurring`, but on `ScaleDrift` it is
  within noise of greedy (0.787–0.791 against 0.792). All of them are far below the
  oracle (1.000): the headroom is 0.14–0.21 ACC over the best bandit schedule.

**Curriculum sampler against uniform replay (demonstration only).** Paired
differences over the same 30 stream seeds (curriculum − uniform):

| stream | ACC | BWT | forgetting | AURC |
|---|---|---|---|---|
| `FamilyShift` | −0.003 ± 0.012 | −0.001 ± 0.003 | 0.000 ± 0.002 | −0.002 ± 0.012 |
| `ScaleDrift` | 0.002 ± 0.007 | −0.003 ± 0.011 | 0.001 ± 0.010 | 0.002 ± 0.006 |
| `ConstraintDrift` | 0.006 ± 0.005 | −0.004 ± 0.004 | 0.002 ± 0.003 | 0.006 ± 0.005 |
| `Recurring` | −0.002 ± 0.004 | −0.008 ± 0.017 | 0.006 ± 0.012 | −0.001 ± 0.004 |

The prioritised sampler is **not** better than uniform replay for this learner. Three
of the four streams are ties, with intervals that include 0. On `ConstraintDrift` it
is slightly ahead on ACC and AURC (+0.006 ± 0.005, an interval that only just
excludes 0), with a BWT difference that does not exclude 0. This is one small effect
among 16 comparisons, on a toy learner, with sampler settings that were fixed before
the run and not tuned. It is not evidence that the sampler helps real models. The
sampler is shipped as a reference implementation for trainers to test, not as a
measured win.

## Limits

- No language model has been trained on a stream yet. The only learning result is
  the toy bandit.
- Constraint drift uses the constraint types the families already have. Routing has
  no time windows yet. The last `ConstraintDrift` phase swaps plain job-shop for
  job-shop *repair* to bring in maintenance windows, which also changes the task
  (repair rather than scheduling from scratch).
- Evaluation sets have 30 tasks per component. They are fixed across stream seeds,
  so the intervals reflect training randomness only, not evaluation-set sampling.
- TTD is censored at the end of the stream. With four phases it can only take the
  values 1–4, and a censored mean is a lower bound.
- `ScaleDrift`'s rostering component also gains rules with size, so it is not a
  pure scale drift.
- The Gymnasium stream env is single-step only (no interactive variant), and it
  advances phases by episode count, not by a learner's progress.

## References

- Chaudhry, A., Dokania, P. K., Ajanthan, T., & Torr, P. H. S. (2018). Riemannian
  walk for incremental learning: understanding forgetting and intransigence. ECCV.
- Graves, A., Bellemare, M. G., Menick, J., Munos, R., & Kavukcuoglu, K. (2017).
  Automated curriculum learning for neural networks. ICML.
- Jiang, M., Grefenstette, E., & Rocktäschel, T. (2021). Prioritized level replay.
  ICML.
- Lopez-Paz, D., & Ranzato, M. (2017). Gradient episodic memory for continual
  learning. NeurIPS.
- Matiisen, T., Oliver, A., Cohen, T., & Schulman, J. (2019). Teacher-student
  curriculum learning. IEEE Transactions on Neural Networks and Learning Systems.
- Portelas, R., Colas, C., Hofmann, K., & Oudeyer, P.-Y. (2020). Teacher algorithms
  for curriculum learning of deep RL in continuously parameterized environments.
  CoRL.
- Rolnick, D., Ahuja, A., Schwarz, J., Lillicrap, T., & Wayne, G. (2019). Experience
  replay for continual learning. NeurIPS.
- Sutton, R. S., & Barto, A. G. (2018). Reinforcement learning: an introduction
  (2nd ed.). MIT Press.
