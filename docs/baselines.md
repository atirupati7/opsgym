# Baselines

Non-learned reference results for every opsgym family and difficulty: a random
baseline, a greedy heuristic, and the exact solver optimum. They are measured on the
first 30 seeds of the test split. Every non-learned number on this page comes from
[`benchmarks/results/baselines_v0.csv`](../benchmarks/results/baselines_v0.csv)
(one row per family, difficulty, seed and policy), produced by
[`benchmarks/benchmark.py`](../benchmarks/benchmark.py). The generated summary is
[`baselines_v0.md`](../benchmarks/results/baselines_v0.md). The tasks, baselines
and reward are specified in [`tasks.md`](tasks.md). The
[language-model baselines](#language-model-baselines) come from their own committed
run, in [`benchmarks/results/llm/`](../benchmarks/results/llm).

The **roles line** (repair with stakes and escalation) has its own baselines, run on
its sealed test split, with headroom and a shuffled-notes control:
[`roles.md#results`](roles.md#results).

## Summary

**Every reference is a proven optimum.** CP-SAT or exact dynamic programming proved
optimality on all 630 instances (7 families × 3 difficulties × 30 seeds). The
optimum row therefore has gap 0 and reward 1 by construction, and every gap below is
measured against a certified optimum.

Feasibility count, gap to the optimum in % (mean ± 95% CI, over feasible answers
only) and greedy reward (mean ± 95% CI over all 30 seeds, infeasible = 0):

| family | difficulty | random: feasible | random: gap % | greedy: feasible | greedy: gap % | greedy: reward |
|---|---|---|---|---|---|---|
| jobshop | easy | 30/30 | 38.0 ± 10.5 | 30/30 | 6.7 ± 2.7 | 0.933 ± 0.027 |
| jobshop | medium | 30/30 | 55.1 ± 10.7 | 30/30 | 11.4 ± 2.9 | 0.886 ± 0.029 |
| jobshop | hard | 30/30 | 68.0 ± 8.8 | 30/30 | 14.5 ± 3.0 | 0.855 ± 0.030 |
| cvrp | easy | 30/30 | 27.9 ± 6.8 | 30/30 | 12.9 ± 4.6 | 0.871 ± 0.046 |
| cvrp | medium | 30/30 | 45.7 ± 5.2 | 30/30 | 19.7 ± 3.4 | 0.803 ± 0.034 |
| cvrp | hard | 30/30 | 53.9 ± 5.6 | 30/30 | 26.0 ± 4.5 | 0.740 ± 0.045 |
| knapsack | easy | 30/30 | 29.1 ± 6.7 | 30/30 | 1.6 ± 1.1 | 0.984 ± 0.011 |
| knapsack | medium | 30/30 | 17.6 ± 2.1 | 30/30 | 2.9 ± 1.1 | 0.971 ± 0.011 |
| knapsack | hard | 30/30 | 19.7 ± 2.9 | 30/30 | 3.5 ± 1.7 | 0.965 ± 0.017 |
| rostering | easy | 30/30 | 39.6 ± 12.8 | 28/30 | 5.3 ± 2.6 | 0.884 ± 0.093 |
| rostering | medium | 29/30 | 66.6 ± 11.0 | 25/30 | 6.0 ± 2.2 | 0.783 ± 0.134 |
| rostering | hard | 30/30 | 78.8 ± 12.0 | 21/30 | 12.6 ± 3.6 | 0.612 ± 0.154 |
| order_batching | easy | 30/30 | 18.3 ± 5.6 | 30/30 | 13.1 ± 4.2 | 0.869 ± 0.042 |
| order_batching | medium | 30/30 | 22.2 ± 4.0 | 30/30 | 13.1 ± 4.0 | 0.869 ± 0.040 |
| order_batching | hard | 30/30 | 29.2 ± 4.4 | 30/30 | 11.4 ± 2.4 | 0.886 ± 0.024 |
| jobshop_repair | easy | 30/30 | 35.2 ± 8.9 | 30/30 | 0.7 ± 0.7 | 0.993 ± 0.007 |
| jobshop_repair | medium | 30/30 | 51.7 ± 11.2 | 30/30 | 9.0 ± 3.1 | 0.910 ± 0.031 |
| jobshop_repair | hard | 30/30 | 78.5 ± 8.1 | 30/30 | 20.8 ± 4.0 | 0.792 ± 0.040 |
| roster_repair | easy | 29/30 | 0.2 ± 0.3 | 29/30 | 0.0 ± 0.0 | 0.967 ± 0.068 |
| roster_repair | medium | 17/30 | 1.0 ± 1.0 | 17/30 | 0.2 ± 0.4 | 0.566 ± 0.188 |
| roster_repair | hard | 6/30 | 2.4 ± 4.2 | 7/30 | 0.0 ± 0.0 | 0.233 ± 0.161 |

What the numbers say:

- **Greedy has a higher mean reward than random in every cell.** The paired
  difference is significant (its 95% CI excludes zero) everywhere except
  `order_batching` easy (0.052 ± 0.063) and the three `roster_repair` cells, where
  both baselines use the same direct-substitution repair
  ([paired comparisons](#paired-comparisons-and-headroom)). Gaps widen with
  difficulty in `jobshop`, `cvrp`, `rostering` and `jobshop_repair`.
- **Headroom over the best baseline is largest** in `roster_repair` hard (0.77 reward),
  `roster_repair` medium (0.43), `rostering` hard (0.39), `cvrp` hard (0.26) and
  `jobshop_repair` hard (0.21). These are the cells where a learner has the most to
  gain over simple constructions.
- **Feasibility is the hard part in rostering and roster repair.**
  - The greedy rostering construction gets stuck on 2, 5 and 9 of 30 instances
    (easy, medium, hard). The randomised construction with up to 100 restarts
    finds a feasible roster on 89 of 90, but at a 40–79% gap.
  - In `roster_repair`, the greedy and random repairs both use direct substitution
    only. They succeed on 29, 17 and 7 of 30 instances (greedy) and 29, 17 and 6
    (random), and when they succeed they are near-optimal (mean gap 0.0–2.4%).
  - The failures are the instances whose absences need a swap chain, which medium
    and hard deliberately prefer ([`tasks.md#roster_repair`](tasks.md#roster_repair)).
- **Flagged as near-saturated by the greedy heuristic**, so these cells
  discriminate only weak policies:
  - `knapsack`, every difficulty: greedy gap 1.6–3.5%, headroom ≤ 0.035;
  - `jobshop_repair` easy: right-shift repair has gap 0.7%, headroom 0.007;
  - `roster_repair` easy: greedy is optimal on all 29 instances where it is
    feasible.

  They remain useful as easy curriculum stages and as tests of whether a model
  follows the rules at all. They are not evidence of reasoning ability on their own.
- **The no-op repair is infeasible on all 180 repair instances**. This confirms that
  every injected disruption breaks the plan it is applied to.
- **One small language model has been evaluated, on the easy tasks only.** A
  1.5B-parameter open model, run locally on CPU without reasoning, scores below the
  random baseline in every family
  ([language-model baselines](#language-model-baselines)). It is a floor, not a
  statement about capable models.

## Paired comparisons and headroom

The same tasks for every policy, paired by seed. Values are reward differences,
mean ± 95% CI. `greedy - random` is the paired difference. `headroom` is the optimum's
reward (1) minus the better baseline's reward: what a learner can still gain over
the best non-learned constructions measured here. It is an upper bound on
improvement, because the optimum is certified.

| family | difficulty | greedy - random (reward) | headroom over best baseline (reward) | best baseline |
|---|---|---|---|---|
| jobshop | easy | 0.314 ± 0.110 | 0.067 ± 0.027 | greedy |
| jobshop | medium | 0.423 ± 0.099 | 0.114 ± 0.029 | greedy |
| jobshop | hard | 0.524 ± 0.081 | 0.145 ± 0.030 | greedy |
| cvrp | easy | 0.150 ± 0.062 | 0.129 ± 0.046 | greedy |
| cvrp | medium | 0.261 ± 0.060 | 0.197 ± 0.034 | greedy |
| cvrp | hard | 0.279 ± 0.054 | 0.260 ± 0.045 | greedy |
| knapsack | easy | 0.275 ± 0.066 | 0.016 ± 0.011 | greedy |
| knapsack | medium | 0.147 ± 0.022 | 0.029 ± 0.011 | greedy |
| knapsack | hard | 0.162 ± 0.033 | 0.035 ± 0.017 | greedy |
| rostering | easy | 0.255 ± 0.148 | 0.116 ± 0.093 | greedy |
| rostering | medium | 0.441 ± 0.151 | 0.217 ± 0.134 | greedy |
| rostering | hard | 0.343 ± 0.165 | 0.388 ± 0.154 | greedy |
| order_batching | easy | 0.052 ± 0.063 | 0.131 ± 0.042 | greedy |
| order_batching | medium | 0.091 ± 0.053 | 0.131 ± 0.040 | greedy |
| order_batching | hard | 0.177 ± 0.045 | 0.114 ± 0.024 | greedy |
| jobshop_repair | easy | 0.345 ± 0.090 | 0.007 ± 0.007 | greedy |
| jobshop_repair | medium | 0.420 ± 0.115 | 0.090 ± 0.031 | greedy |
| jobshop_repair | hard | 0.559 ± 0.079 | 0.208 ± 0.040 | greedy |
| roster_repair | easy | 0.002 ± 0.003 | 0.033 ± 0.068 | greedy |
| roster_repair | medium | 0.005 ± 0.006 | 0.434 ± 0.188 | greedy |
| roster_repair | hard | 0.038 ± 0.068 | 0.767 ± 0.161 | greedy |

## Language-model baselines

**This is a floor, not a measurement of capable models.** The model is a
1.5B-parameter open-weights model, quantised to 4 bits, run locally on a CPU, and
asked to answer without reasoning. Its results say nothing about larger or frontier
models. They show what the verifiers do with a weak model's answers, and they give
any later model a number to beat.

| | |
|---|---|
| model | Qwen2.5-1.5B-Instruct: `qwen2.5-1.5b-instruct-q4_k_m.gguf` (Q4_K_M) from the Hugging Face repo `Qwen/Qwen2.5-1.5B-Instruct-GGUF`, revision `91cad51170dc346986eccefdc2dd33a9da36ead9`, sha256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` (1,117,320,736 bytes) |
| runtime | llama.cpp `llama-server`, build b13171 (commit `88405c1af`), the official `ubuntu-x64` CPU release binaries; 4 threads, one request at a time, no GPU |
| harness | [`opsgym.baselines.llm`](../src/opsgym/baselines/llm.py), which works with any OpenAI-compatible chat endpoint |
| prompt | template `direct-v0` (sha256 prefix `55485fee68c1`): the system message "You solve operations-research problems exactly as specified. Follow the answer format exactly.", then the task's own prompt, unchanged, followed by "Do not explain. Reply with only the final JSON object in a \`\`\`json code block." |
| decoding | temperature 0, top_p 1, seed 0, at most 256 new tokens (no reply reached the limit) |
| tasks | **easy** difficulty, all 7 families, test seeds 0–29: 210 tasks, the same tasks as the easy rows above |
| scoring | `opsgym.verify` with the linear reward, against the same proven optima |

**What was not run, and why.** Medium and hard were not run, and neither was a
reasoning (chain-of-thought) prompt on the full set. On the shared machine (load
average 40–90 on 24 cores), the server's per-request median throughput was 15 prompt
tokens/s and 3.6 generated tokens/s. The 210 easy tasks took 2.0 hours. Hard prompts
are 1.3–1.9 times longer than easy ones, and their answers are longer, so all 630
tasks would have taken well over the 2.5-hour budget for the run. A reasoning reply of
several hundred tokens takes minutes per task. A 10-task reasoning diagnostic is
reported below.

Raw rows: [`qwen2.5-1.5b-instruct-q4_k_m.csv`](../benchmarks/results/llm/qwen2.5-1.5b-instruct-q4_k_m.csv)
(one row per task). Every reply, verbatim:
[`.jsonl`](../benchmarks/results/llm/qwen2.5-1.5b-instruct-q4_k_m.jsonl). Generated
summary: [`.md`](../benchmarks/results/llm/qwen2.5-1.5b-instruct-q4_k_m.md).
Run metadata: [`.meta.json`](../benchmarks/results/llm/qwen2.5-1.5b-instruct-q4_k_m.meta.json).

Outcomes are counted per task. `feasible` means the answer satisfies every rule.
`infeasible` means it is well formed but breaks a rule. `bad format` means the JSON
lacks the required key, or the key's value has the wrong type or shape. `no JSON`
means no JSON object was found. All non-feasible outcomes score 0. Rewards are
mean ± 95% CI over the 30 seeds. `LLM - random` is the paired per-seed difference
against the committed random baseline.

| family (easy) | feasible | infeasible | bad format | no JSON | LLM reward | random reward | greedy reward | LLM - random |
|---|---|---|---|---|---|---|---|---|
| jobshop | 0/30 | 30 | 0 | 0 | 0.000 ± 0.000 | 0.620 ± 0.105 | 0.933 ± 0.027 | -0.620 ± 0.105 |
| cvrp | 0/30 | 30 | 0 | 0 | 0.000 ± 0.000 | 0.721 ± 0.068 | 0.871 ± 0.046 | -0.721 ± 0.068 |
| knapsack | 0/30 | 30 | 0 | 0 | 0.000 ± 0.000 | 0.709 ± 0.067 | 0.984 ± 0.011 | -0.709 ± 0.067 |
| rostering | 0/30 | 0 | 30 | 0 | 0.000 ± 0.000 | 0.629 ± 0.102 | 0.884 ± 0.093 | -0.629 ± 0.102 |
| order_batching | 2/30 | 28 | 0 | 0 | 0.051 ± 0.073 | 0.817 ± 0.056 | 0.869 ± 0.042 | -0.767 ± 0.092 |
| jobshop_repair | 0/30 | 30 | 0 | 0 | 0.000 ± 0.000 | 0.648 ± 0.089 | 0.993 ± 0.007 | -0.648 ± 0.089 |
| roster_repair | 0/30 | 0 | 30 | 0 | 0.000 ± 0.000 | 0.965 ± 0.068 | 0.967 ± 0.068 | -0.965 ± 0.068 |

What the numbers say:

- **2 of 210 answers are feasible.** Both are in `order_batching`, with gaps of 9.4%
  and 38.6% to the optimum, and none is optimal. The gap over feasible answers
  (24.0 ± 185.5%, n = 2) is too uncertain to mean anything.
- **The model is worse than the random baseline in every family.** In all seven
  cells the paired difference is negative, and its 95% CI excludes zero.
- **Format was not the main problem.** Every reply contained a parseable JSON object
  with the required key, and none was truncated. All 60 `bad format` answers come from
  the two rostering families:
  - 43 give one string (for example `"E-E-E-E"`) where the format asks for a list
    with one string per employee. The format line's example shows a single row.
  - 16 give a list of 5 strings for 4 employees.
  - 1 has a row of the wrong length.
- **The answers barely depend on the instance.** The raw replies show the patterns:
  - `knapsack`: 28 of 30 replies are the identical `{"items": [0, 1, 2, 3, 4, 5, 6, 7]}`,
    which takes all 8 items. All 30 replies exceed the weight capacity.
  - `order_batching`: 26 of 30 replies put all 6 orders in one batch. 28 of 30 replies
    exceed the picker capacity.
  - `jobshop`: in all 30 replies job 0 starts every operation at time 0, which breaks
    precedence.
  - `cvrp`: 19 replies list the depot as a customer, and the other 11 overload a
    vehicle.
  - `jobshop_repair`: 29 of 30 replies resubmit the broken plan unchanged. That is the
    no-op, which is infeasible on every instance by construction.
- **Not discriminating at this scale.** Every cell is at or near 0, so this run cannot
  rank models of this size. It does confirm that the verifiers give no reward to
  well-formed JSON that looks plausible but is wrong.

**Roles line.** The same harness also runs the roles tasks, with a shuffled-notes
control. Qwen2.5-3B-Instruct (Q4_K_M, `direct-v0`) escalated on all 60 sealed easy roles
tasks, which is exactly the always-escalate baseline; see
[`roles.md`](roles.md#language-model-baselines).

**Reasoning diagnostic (10 tasks, not a baseline).** The `reason-v0` template sends
the task prompt unchanged. That prompt allows reasoning before the final JSON block.
We ran it on `knapsack` easy, seeds 0–9, with at most 1024 new tokens. Seven of the 10
replies skipped the reasoning and gave the same "take all 8 items" answer at once. Two
reasoned through the items, then also chose all 8 items, and wrongly stated that they
fit. One reasoned until the token limit and gave no JSON. The result
was 0 feasible of 10 (reward 0.000 against 0.715 ± 0.138 for random on the same
seeds), so on this sample, allowing reasoning did not help. Files:
[`qwen2.5-1.5b-instruct-q4_k_m.reason-v0.*`](../benchmarks/results/llm/qwen2.5-1.5b-instruct-q4_k_m.reason-v0.csv).

Reproduce (any OpenAI-compatible server works; these are the exact commands used):

```bash
pip install -e .
# Model and runtime (downloads about 1.1 GB):
curl -LO https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf
echo "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e  qwen2.5-1.5b-instruct-q4_k_m.gguf" | sha256sum -c
# llama.cpp: https://github.com/ggml-org/llama.cpp/releases/tag/b13171, asset llama-b13171-bin-ubuntu-x64.tar.gz
llama-server -m qwen2.5-1.5b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 18731 \
    -t 4 -tb 4 -c 4096 --parallel 1 --no-webui --seed 0
python -m opsgym.baselines.llm --base-url http://127.0.0.1:18731/v1 \
    --model qwen2.5-1.5b-instruct-q4_k_m --label qwen2.5-1.5b-instruct-q4_k_m \
    --families all --difficulties easy --seeds 30 --max-tokens 256
# Re-score the stored replies without a model (what produced the committed CSV):
python -m opsgym.baselines.llm --label qwen2.5-1.5b-instruct-q4_k_m --families all \
    --difficulties easy --rescore
```

The run metadata records the file's SHA256 but not the repository revision. The
revision above was read from the Hugging Face API on 2026-12-17: it is the repository's
latest commit (2024-09-20, before the run), and the file it serves has exactly the
recorded SHA256, so the pin identifies the bytes that were run.

Three tasks were requested twice from the same server process, once in a probe
before the run and once in the run. The two replies were byte-identical each time.
Repeatability was not tested further. Another llama.cpp build, thread count,
quantisation or CPU may change individual replies. The scoring of a stored reply is deterministic. The committed CSV was re-scored from
the stored replies after the `bad format` outcome was extended to type and shape
errors. Only the `outcome` column changed: 60 rostering replies moved from
`infeasible` to `bad format`, and their rewards stayed at 0. In CI, the parser and
scorer are tested with canned replies
([`tests/test_llm_baseline.py`](../tests/test_llm_baseline.py)). CI does not
download or run a model.

## Reference solves

| | |
|---|---|
| solver | CP-SAT (`jobshop`, `rostering`, both repair families) or exact DP (`cvrp`, `knapsack`, `order_batching`) |
| CP-SAT settings | 1 worker, `random_seed = 0`, `linearization_level = 2`, 60 s wall-clock limit |

Solve times were measured on a shared machine under heavy load, with 6 benchmark
processes in parallel, so treat them as indicative only:

| family | difficulty | proven optimal | median s | max s |
|---|---|---|---|---|
| jobshop | easy | 30/30 | 0.00 | 0.22 |
| jobshop | medium | 30/30 | 0.02 | 0.47 |
| jobshop | hard | 30/30 | 0.22 | 8.85 |
| cvrp | easy | 30/30 | 0.00 | 0.02 |
| cvrp | medium | 30/30 | 0.01 | 0.01 |
| cvrp | hard | 30/30 | 0.10 | 0.65 |
| knapsack | easy | 30/30 | 0.00 | 0.00 |
| knapsack | medium | 30/30 | 0.00 | 0.00 |
| knapsack | hard | 30/30 | 0.06 | 2.93 |
| rostering | easy | 30/30 | 0.00 | 0.16 |
| rostering | medium | 30/30 | 0.01 | 0.38 |
| rostering | hard | 30/30 | 0.02 | 2.46 |
| order_batching | easy | 30/30 | 0.00 | 0.00 |
| order_batching | medium | 30/30 | 0.00 | 0.28 |
| order_batching | hard | 30/30 | 0.12 | 11.66 |
| jobshop_repair | easy | 30/30 | 0.00 | 0.66 |
| jobshop_repair | medium | 30/30 | 0.01 | 0.03 |
| jobshop_repair | hard | 30/30 | 0.13 | 6.81 |
| roster_repair | easy | 30/30 | 0.00 | 0.05 |
| roster_repair | medium | 30/30 | 0.01 | 1.65 |
| roster_repair | hard | 30/30 | 0.03 | 1.92 |

## Method

- **Tasks.** `opsgym.generate(family, seed, difficulty)` for all 7 families, the 3
  difficulty presets, and seeds 0–29 (the first 30 test-split seeds). That gives
  n = 30 per cell, and every policy sees the same 30 tasks.
- **Policies** (defined in [`tasks.md`](tasks.md)):
  - `random`: the family's random baseline. Its RNG is seeded with
    `sha256("benchmark-random:<family>:<difficulty>:<seed>")`, so it is reproducible.
  - `greedy`: the family's greedy heuristic.
  - `noop`: repair families only; resubmit the broken plan.
  - `optimum`: the reference solution.
- **Scoring.** Every answer goes through `opsgym.verify` with the default `linear`
  reward: 0 if infeasible, else `max(0, 1 − gap)`.
- **Statistics.** Mean ± 95% confidence interval, Student t with n − 1 degrees of
  freedom. Gaps are averaged over feasible answers only, so the feasible count is
  reported beside them. Rewards are averaged over all seeds. Paired differences are
  taken per seed.
- **Sealed seeds.** Seeds 0–29 are in the sealed test split. Develop and tune with
  `--split dev` (seeds 10,000 and up), which cannot read a test seed
  ([`environment.md#sealed-evaluation`](environment.md#sealed-evaluation)). The
  seal was added after this run; the split table predates it.
- **Code version.** The generated summary records the commit (`226a232`), Python
  3.13.15 and OR-Tools 9.15.6755. It does not record the machine; the solve times
  above come from a shared machine under heavy load. `benchmark.py` now writes a
  `machine` line (CPU model and core count) into every new summary. All columns except `solve_seconds` are
  deterministic. CI recomputes seeds 0–1 for every family and difficulty on a fresh
  runner and checks that they match the committed CSV exactly
  (`--check-committed`).

Reproduce:

```bash
pip install -e .
python benchmarks/benchmark.py --seeds 30 --jobs 6            # about 40 s here with 6 processes
python benchmarks/benchmark.py --seeds 2 --check-committed    # what CI runs
python benchmarks/benchmark.py --split dev --seeds 30 --jobs 6  # development runs (dev seeds)
```

### Resuming LLM runs

The harness records model, template hash and decoding settings in `<label>.meta.json`
before making requests, including when called through `run()`. Reusing a label
requires the same provenance and row template; use a new `--label` for a different
model, template, token limit or request seed. Families, difficulties and seed ranges
can be extended without changing the run identity. CSV `model` values remain display
labels. Legacy library runs without metadata cannot establish the actual model or
decoding settings and fail closed when they contain completed rows; preserve those
files and choose a new label. Existing CLI metadata is checked in its original format.
`--note` cannot override the model, template or decoding provenance.
