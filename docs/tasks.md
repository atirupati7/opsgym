# Task families

This page specifies every opsgym task family: what the generator draws, the answer
format, the feasibility rules, the objective, the exact solver behind the
reference, and the baselines. It also defines the reward exactly. Everything here
is read from the code in [`src/opsgym/`](../src/opsgym); file references point at
the definitions.

- [Common structure](#common-structure)
- [Reward](#reward)
- [Answer extraction](#answer-extraction)
- [Seeds, determinism and versions](#seeds-determinism-and-versions)
- Families: [jobshop](#jobshop) · [cvrp](#cvrp) · [knapsack](#knapsack) ·
  [rostering](#rostering) · [order_batching](#order_batching) ·
  [jobshop_repair](#jobshop_repair) · [roster_repair](#roster_repair)

## Common structure

`opsgym.generate(family, seed, difficulty="medium", params=None)` returns a
`Task` ([`core.py`](../src/opsgym/core.py)) with:

- `instance`: the structured problem as JSON-serialisable data;
- `prompt`: an ASCII natural-language rendering of the same instance, including the
  rules, the objective and the answer format;
- `sense` (`"min"` or `"max"`) and `objective_name`;
- `params`: the difficulty preset's knobs, after any `params` overrides;
- `id`: `opsgym/<family>-v<version>/<difficulty>/<seed>`, plus
  `+custom-<hash>` when `params` overrides were given.

Generation is pure Python and never calls a solver. The reference solution is
computed on demand by `task.solve(time_limit)`, and `opsgym.verify` calls it when it
needs a gap. It is cached on the task and carried in exported rows.

Every answer is a JSON object. Indices are integers, and numbering is as stated in
each family's prompt.

`opsgym.verify(task, answer, reward_mode="linear")` returns a `Score`:

| field | meaning |
|---|---|
| `parsed` | a JSON object was found in the answer |
| `feasible` | the object satisfies every rule of the family (no violations) |
| `objective` | the exact objective value if feasible, else `None` |
| `reference_objective` | the reference solver's objective |
| `reference_proven_optimal` | whether the reference is proven optimal |
| `gap` | the relative optimality gap (below) if feasible, else `None` |
| `reward` | the reward (below) |
| `optimal` | feasible and `gap == 0` |
| `violations` | human-readable rule violations, at most 20 plus a count line |
| `metrics` | family extras (e.g. `changed_entries`); `beats_reference: true` if the answer is better than a non-proven reference |

## Reward

`opsgym.verify` raises `ValueError` for an unknown `reward_mode` before parsing the answer.

Let `obj` be the answer's objective and `ref` the reference objective
([`api.py`](../src/opsgym/api.py), `gap_of` and `reward_of`):

```
gap = max(0, (obj - ref) / max(|ref|, 1))   for minimisation
gap = max(0, (ref - obj) / max(|ref|, 1))   for maximisation
```

| `reward_mode` | infeasible or unparseable | feasible |
|---|---|---|
| `linear` (default) | 0 | `max(0, 1 - gap)` |
| `binary` | 0 | 1 if `gap == 0`, else 0 |
| `feasibility` | 0 | 1 (no reference is computed) |

So under `linear`, an optimal answer earns 1, an answer 25% worse than the optimum
earns 0.75, and a feasible answer at least twice the optimum (minimisation) earns 0,
the same as an infeasible one. All objectives are integers, so `gap == 0` is exact.

In every family and difficulty below, the reference solver proved optimality on all
benchmark seeds ([`docs/baselines.md`](baselines.md#reference-solves)). If a reference
is not proven (a time limit was hit), the gap is measured against the best solution
found and is clamped at 0. An answer that beats it is flagged with
`metrics["beats_reference"]`.

## Answer extraction

Model output is free text. [`parsing.py`](../src/opsgym/parsing.py) reads it as follows:

1. If the text contains `<answer>...</answer>`, only the last such block is searched.
2. Otherwise, if it contains fenced code blocks (```` ``` ````), they are searched
   from last to first.
3. Otherwise the whole text is searched.

The answer is the last JSON object in the searched text that has the family's
required key (`start_times`, `routes`, `items`, `roster` or `batches`). If no object
has it, the last JSON object is used, and the checker reports the missing key. At most
the last 100,000 characters of a region and 2,000 decode attempts are examined.
Every prompt ends by asking for the answer in a ```` ```json ```` block.

## Seeds, determinism and versions

- A task is a pure function of `(family, version, difficulty, seed, params)`.
  The generator's RNG is `random.Random` seeded with the first 8 bytes of
  `sha256("opsgym:<family>:v<version>:<difficulty>:<seed>")`. Generators only use
  `random`, `randint`, `randrange`, `choice` and `shuffle`, whose output for an
  integer seed is fixed across CPython 3 versions and platforms. CI checks golden
  hashes of the seed-0 tasks on Python 3.11 and 3.13.
- Splits are fixed by seed range ([`splits.py`](../src/opsgym/splits.py)):
  `test` 0–9,999, `dev` 10,000–19,999, `train` 20,000–2³¹−1. The test split is sealed:
  only final-evaluation code reads it, and a test fails if development code does
  ([`environment.md#sealed-evaluation`](environment.md#sealed-evaluation)).
- **Reference objectives** are deterministic whenever they are proven optimal.
  The exact DP solvers (cvrp, knapsack, order_batching) are pure Python and fully
  deterministic. **The reference solution** returned by CP-SAT (jobshop, rostering
  and the repair families) is one optimal solution. With the default single worker
  it is reproducible for a given OR-Tools version, but another version may return
  a different optimal solution. Scoring only uses the objective.
- All families are at version 0. A change to any generated task bumps the family
  version (and the Gymnasium ID's `-vN`).

## Families at a glance

| family | sense | easy | medium | hard | reference solver |
|---|---|---|---|---|---|
| `jobshop` | min makespan | 3 jobs × 3 machines | 5 × 4 | 8 × 6 | CP-SAT (interval + no-overlap) |
| `cvrp` | min distance | 6 customers | 9 | 12 | DP (Held–Karp + set partition) |
| `knapsack` | max value | 8 items, 1 dim | 15 items, 1 dim, correlated | 25 items, 2 dims, correlated | DP |
| `rostering` | min cost | 4 employees × 5 days, 2 shifts | 6 × 7, 3 shifts | 9 × 7, 3 shifts, ≤ 4 days in a row | CP-SAT |
| `order_batching` | min travel | 6 orders, 4 aisles | 9 orders, 6 aisles | 12 orders, 8 aisles | DP (set partition) |
| `jobshop_repair` | min makespan | jobshop easy + 1 disruption | medium + 2 | hard + 3, violations hidden | CP-SAT |
| `roster_repair` | min cost + changes | rostering easy + 1 disruption | medium + 2, swap chains | hard + 3, swap chains, violations hidden | CP-SAT |

---

## jobshop

[`families/jobshop.py`](../src/opsgym/families/jobshop.py). Job-shop scheduling.

**Instance.** `n_jobs` jobs and `n_machines` machines. Each job visits every machine
exactly once, in its own random order. `jobs[j][k] = [machine, duration]` is
operation `k` of job `j`, with a duration drawn uniformly from `1..max_duration`.
`maintenance` is `[]` (used by `jobshop_repair`).

| knob | easy | medium | hard |
|---|---|---|---|
| `n_jobs` | 3 | 5 | 8 |
| `n_machines` | 3 | 4 | 6 |
| `max_duration` | 9 | 19 | 29 |

**Answer.** `{"start_times": [[s_00, s_01, ...], ...]}`: one list per job, with one
integer start time per operation.

**Feasible iff** the shape is `n_jobs × n_machines` integers; every start time is
≥ 0; within a job, operation `k+1` starts no earlier than operation `k` ends; and
on each machine, no two operations (or an operation and a maintenance window)
overlap. Intervals are half-open `[start, start + duration)`.

**Objective.** Makespan: the largest `start + duration`, minimised.

**Reference.** CP-SAT with fixed-size interval variables, a no-overlap constraint per
machine and a `max` makespan variable.

**Baselines.**
- `greedy`: list scheduling. Repeatedly schedule, among the next unscheduled
  operations of all jobs, the one with the earliest possible start (after its job
  predecessor and after everything already on its machine). Ties go to the most
  remaining work, then the lowest job index.
- `random`: the same list scheduling with a uniformly random job at each step.
  Always feasible.

## cvrp

[`families/cvrp.py`](../src/opsgym/families/cvrp.py). Capacitated vehicle routing.

**Instance.** The depot (node 0) and customers `1..n` at integer coordinates in
`[0, grid]²`. Demands are drawn from `1..max_demand`. The capacity is
`max(max demand, ceil(total demand / target_routes) + U{0..3})`, and any number of
vehicles may be used. `distances[i][j]` is the Euclidean distance rounded to the
nearest integer (TSPLIB `EUC_2D`: `floor(sqrt(dx² + dy²) + 0.5)`). The full matrix
is part of the instance and the prompt.

| knob | easy | medium | hard |
|---|---|---|---|
| `n_customers` | 6 | 9 | 12 |
| `target_routes` | 2 | 3 | 4 |
| `grid`, `max_demand` | 100, 9 | 100, 9 | 100, 9 |

**Answer.** `{"routes": [[c, ...], ...]}`: customer numbers in visiting order, one
list per vehicle, without the depot. Empty routes are ignored.

**Feasible iff** every entry is a customer `1..n` (listing the depot 0 is a
violation), every customer appears exactly once, and every route's total demand
is ≤ capacity.

**Objective.** Total distance: the sum over routes of depot → customers in order →
depot, minimised.

**Reference.** Exact, in pure Python. A Held–Karp DP finds the shortest route for
every capacity-feasible customer subset, then a set-partition DP over subsets
combines them. This is exact for any `n`; `n` is limited to 16 because the run time
grows exponentially.

**Baselines.**
- `greedy`: nearest neighbour. From the depot, repeatedly go to the nearest
  unvisited customer that fits the remaining capacity (ties: lower number). When
  none fits, return to the depot and start a new route.
- `random`: a random customer order, cut into consecutive routes whenever the next
  customer would exceed the capacity. Always feasible.

## knapsack

[`families/knapsack.py`](../src/opsgym/families/knapsack.py). 0/1 knapsack with one
dimension (weight) or two (weight and volume).

**Instance.** `values[i]`, `weights[d][i]` and `capacities[d]`. Weights are drawn from
`1..max_weight`. Uncorrelated values are drawn from `1..1.5·max_weight`. Correlated
values are `max(1, mean size + U{-3..8})`, a weakly correlated family that is
harder for ratio greedy. Each capacity is `max(max weight, floor(capacity_ratio ·
total weight))`.

| knob | easy | medium | hard |
|---|---|---|---|
| `n_items` | 8 | 15 | 25 |
| `dims` | 1 | 1 | 2 |
| `max_weight` | 20 | 30 | 30 |
| `correlated` | no | yes | yes |
| `capacity_ratio` | 0.4 | 0.4 | 0.35 |

**Answer.** `{"items": [i, ...]}`: the chosen item indices (0-based).

**Feasible iff** the indices are valid and distinct, and the total in each dimension
is ≤ its capacity.

**Objective.** Total value, maximised.

**Reference.** Exact dynamic programming over capacities (two-dimensional for
`dims = 2`), in pure Python.

**Baselines.**
- `greedy`: items by decreasing `value / Σ_d (weight_d / capacity_d)` (ties: lower
  index), each added if it fits.
- `random`: items in random order, each added if it fits. Always feasible.

## rostering

[`families/rostering.py`](../src/opsgym/families/rostering.py). Shift rostering with
labour rules.

**Instance.** Employees × days, with shift codes `E` (early), `L` (late) and `N`
(night). It contains:
- `requirements[d][s]`: the minimum staff per day and shift;
- `costs[e][s]`: the cost of employee `e` working shift `s`, drawn from 1..5;
- `max_days[e]` and `unavailable[e]`, which are hard rules;
- `off_requests[e]`, which are soft and cost `off_request_penalty` = 5 each when worked;
- `forbidden_sequences`: shift pairs not allowed on consecutive days for the same
  employee;
- `max_consecutive`: a limit on consecutive working days, or `null`.

Instances are **feasible by construction**. The generator first draws a hidden
roster that obeys the sequence rules and the consecutive-day limit. It sets each
requirement to that roster's staffing, lowered by one with probability 0.25. It
sets `max_days` to that roster's working days plus 0 or 1, and marks some of each
employee's days off as unavailable (probability 0.3 per day).

| knob | easy | medium | hard |
|---|---|---|---|
| employees × days | 4 × 5 | 6 × 7 | 9 × 7 |
| shifts | E, L | E, L, N | E, L, N |
| forbidden sequences | L→E | L→E, N→E, N→L | L→E, N→E, N→L |
| max consecutive days | none | none | 4 |
| day-off request probability | 0 | 0.15 | 0.15 |

**Answer.** `{"roster": ["E-L..", ...]}`: one string per employee, with one character
per day: a shift code, or `-` for a day off.

**Feasible iff** the shape and codes are valid and:
- nobody works on an unavailable day, or more days than their `max_days`;
- no forbidden sequence appears on consecutive days;
- nobody works more than `max_consecutive` days in a row;
- every (day, shift) has at least its required staff.

**Objective.** Cost: Σ `costs[e][shift]` over worked shifts, plus 5 per worked
day-off request. Minimised.

**Reference.** CP-SAT over boolean `x[e][d][s]`.

**Baselines.**
- `greedy`: fill each (day, shift) requirement in day order with eligible
  employees, meaning those for whom the assignment breaks no hard rule given the
  roster so far. It picks the cheapest first (ties: most remaining allowed days,
  then lower number). It can get stuck and leave a requirement uncovered: the
  answer is then infeasible.
- `random`: the same construction with uniformly random eligible employees,
  restarted up to 100 times. It returns the first feasible roster, or the last
  attempt.

## order_batching

[`families/batching.py`](../src/opsgym/families/batching.py). Warehouse order
batching with S-shape picker routing.

**Instance.** A single-block warehouse with `n_aisles` parallel aisles of length
`aisle_length`, spaced `aisle_spacing` apart, with cross-aisles at the front and back.
The depot is at the front of aisle 0. There are `n_orders` orders, each with 1 to
`max_lines` lines. Each line is a pick location `[aisle, depth]` with
`1 ≤ depth < aisle_length`. The picker carries at most `capacity` order lines per
tour.

| knob | easy | medium | hard |
|---|---|---|---|
| `n_orders` | 6 | 9 | 12 |
| `n_aisles` | 4 | 6 | 8 |
| `aisle_length`, `aisle_spacing` | 10, 3 | 10, 3 | 12, 3 |
| `max_lines` per order | 3 | 3 | 4 |
| `capacity` (lines per tour) | 6 | 8 | 10 |

**Answer.** `{"batches": [[o, ...], ...]}`: order numbers (0-based), one list per batch.

**Feasible iff** every order is in exactly one batch and every batch has at most
`capacity` lines in total. Orders are never split.

**Objective.** The total tour length over batches, minimised. A batch's tour length is
given by the S-shape formula. Let A be the aisles with picks, k = |A| and r = max(A).
Then the length is `2 · aisle_spacing · r`, plus `k · aisle_length` if k is even, or
`(k − 1) · aisle_length + 2 · (deepest pick in aisle r)` if k is odd. Because routing
is a fixed closed-form policy, the only decision is the batching, and travel is exact.

**Reference.** An exact set-partition DP over all capacity-feasible subsets of orders,
in pure Python. `n_orders` is limited to 16.

**Baselines.**
- `greedy`: the seed algorithm. Open a batch with the unassigned order that reaches
  the farthest aisle (ties: more lines, then lower number). Then repeatedly add the
  fitting order with the smallest increase in tour length (ties: lower number).
- `random`: a random order sequence, closing a batch when the next order does not
  fit. Always feasible.

## jobshop_repair

[`families/jobshop_repair.py`](../src/opsgym/families/jobshop_repair.py).
Perturb-and-repair for schedules.

**Generation.**
1. Draw a `jobshop` instance with the same difficulty knobs.
2. Compute a feasible **base plan**: the best of the greedy schedule and
   `plan_trials` = 50 seeded random dispatches (pure Python, no solver).
3. Inject `n_disruptions` seeded disruptions. Each one alone makes the plan
   infeasible:
   - `slowdown`: one operation's duration rises by `U{max(1, ⌊d/2⌋) .. d + 2}`;
   - `maintenance`: a machine is unavailable during `[a, b)`, a window that starts
     inside one of the plan's operations on that machine and is 2 to
     `⌊max_duration/2⌋ + 2` long. Windows on one machine do not overlap.

The instance is the disrupted `jobshop` instance, plus `current_plan` (the base
plan's start times), `disruptions` (structured descriptions) and `show_violations`.
When `show_violations` is true (easy and medium), the prompt also lists the
verifier's violations of the current plan. On hard it only says that the plan is
infeasible.

| knob | easy | medium | hard |
|---|---|---|---|
| base sizes | as jobshop easy | as jobshop medium | as jobshop hard |
| `n_disruptions` | 1 | 2 | 3 |
| `show_violations` | yes | yes | no |

**Answer, rules, objective, reference.** As `jobshop`, with maintenance windows as
blocking intervals: an operation may not overlap a window on its machine. The
objective is the makespan. `metrics["changed_operations"]` reports how many start
times differ from the current plan; it does not affect the reward.

**Baselines.**
- `greedy`: right-shift repair. Keep the current plan's operation order on every
  machine and recompute the earliest feasible start times, respecting job
  precedence, machine order and maintenance windows.
- `random`: a random dispatch schedule (as `jobshop`, maintenance-aware).
- `noop`: resubmit the current plan. Infeasible by construction; it checks that the
  disruption really breaks the plan.

## roster_repair

[`families/roster_repair.py`](../src/opsgym/families/roster_repair.py).
Perturb-and-repair for rosters.

**Generation.**
1. Draw a `rostering` instance with the same difficulty knobs.
2. Compute the **base roster**: the generator's hidden feasible roster, improved by a
   deterministic local search. The search drops assignments not needed for coverage
   and hands an assignment to a cheaper eligible employee. Every move keeps the
   roster feasible and lowers its cost.
3. Inject `n_disruptions` seeded disruptions. Each one alone makes the roster
   infeasible:
   - `absence`: an employee becomes unavailable on a day they are rostered;
   - `demand`: one (day, shift) requirement rises by one, where the roster is
     exactly at the requirement.

   A disruption is only injected if a feasible repair exists. The generator keeps a
   witness roster and updates it with each repair, so the disrupted instance is
   feasible by construction. With `prefer_chains` (medium, hard), absences are
   chosen first among those that **no single substitute can cover**: the repair needs
   a two-step chain, where someone switches shift that day and a third employee
   takes their old shift.

The instance is the disrupted `rostering` instance, plus `current_plan`,
`disruptions`, `change_cost` = 10 and `show_violations`.

| knob | easy | medium | hard |
|---|---|---|---|
| base sizes | as rostering easy | as rostering medium | as rostering hard |
| `n_disruptions` | 1 | 2 | 3 |
| `prefer_chains` | no | yes | yes |
| `show_violations` | yes | yes | no |

**Answer, rules.** As `rostering`.

**Objective.** The roster cost (as `rostering`) plus `change_cost` × the number of
(employee, day) entries that differ from `current_plan`, minimised. This means
restoring feasibility with as little disruption as possible.
`metrics["changed_entries"]` and `metrics["roster_cost"]` report the two parts.

**Reference.** CP-SAT, with the change indicator linear in the assignment variables.

**Baselines.**
- `greedy`: unassign rostered employees who became unavailable, then fill each
  short (day, shift) with the cheapest eligible employee (direct substitution
  only). It cannot perform swap chains, so it fails on instances that need one.
- `random`: the same with uniformly random eligible employees.
- `noop`: resubmit the current roster. Infeasible by construction.
