# Claim ledger

Every number in [`README.md`](README.md) and in `docs/` ([`tasks.md`](docs/tasks.md),
[`environment.md`](docs/environment.md), [`baselines.md`](docs/baselines.md),
[`roles.md`](docs/roles.md), [`streams.md`](docs/streams.md), [`training.md`](docs/training.md)) has a row here: the
claim, the file that proves it, the command that produced the file, the commit the
command ran at, and the hardware. Several numbers in one sentence or one table share
a row. Version numbers of opsgym itself (v0, 0.1.0), citation years and the dates in
prose are not listed.

Rows of three kinds:

- **measured**: a committed run's output. The command reproduces the file.
- **derived**: a count over committed files. [`benchmarks/derived_counts.py`](benchmarks/derived_counts.py)
  recomputes it (no model, solver or network), and
  [`tests/test_derived_counts.py`](tests/test_derived_counts.py) fails in CI if a
  documented value drifts.
- **definition**: a constant read from the code. There is no run; the commit is the
  one that introduced it. The base family presets are unchanged since `d032505`, and
  golden task hashes in CI pin them.

## Hardware

The hardware column says what the run **recorded**. Where a run did not record its
machine, the row says so. "Reported" means stated by the person who ran it and not
written by the run itself.

| label | recorded by the run | not recorded |
|---|---|---|
| **v0-run** | Python 3.13.15, OR-Tools 9.15.6755, 1 CP-SAT worker, 60 s limit, 6 processes, 39 s wall (`baselines_v0.md` header) | the machine. The docs describe it only as a shared machine under heavy load. |
| **LLM-i9** | Intel Core i9-12950HX (24 threads), shared, load average 40–90, CPU only; llama.cpp `llama-server` b13171 (commit `88405c1af`), 4 threads, one request at a time; Python 3.13.15, OR-Tools 9.15.6755 (`*.meta.json`) | nothing material |
| **roles-run** | x86_64, CPU only, Python 3.13.15, OR-Tools 9.15.6755, 1 CP-SAT worker, 8 processes (`roles_v0_*.md` headers) | the CPU model. Reported in `docs/roles.md`: a shared 24-thread Intel i9-12950HX. |
| **streams-run** | Python 3.12.14, OR-Tools 9.15.6755, 8 processes, 633 s wall (`streams_v0.md` header) | the CPU model. Reported: Intel i9-12950HX, CPU only. |
| **CI** | GitHub Actions `ubuntu-latest`, Python 3.11 and 3.13, dependencies from [`requirements/ci-constraints.txt`](requirements/ci-constraints.txt) | — |

`benchmarks/benchmark.py` now writes a `machine` line (CPU model and core count)
into every new summary.

## Commands

- **B**: `python benchmarks/benchmark.py --seeds 30 --jobs 6`. It produced
  `benchmarks/results/baselines_v0.{csv,md}` at commit `226a232`. CI reruns seeds 0–1
  of every cell with `--check-committed` on every push.
- **L**: the language-model run. The server, run and re-score commands are in
  [`docs/baselines.md`](docs/baselines.md#language-model-baselines):
  `python -m opsgym.baselines.llm --base-url http://127.0.0.1:18731/v1 --model qwen2.5-1.5b-instruct-q4_k_m --label qwen2.5-1.5b-instruct-q4_k_m --families all --difficulties easy --seeds 30 --max-tokens 256`,
  then `--rescore`. Tasks and verifiers as at `733897b`, harness as at `5ac3675`, files
  committed in `5d32ff1`. Model: `Qwen/Qwen2.5-1.5B-Instruct-GGUF` at revision
  `91cad51170dc346986eccefdc2dd33a9da36ead9`, file `qwen2.5-1.5b-instruct-q4_k_m.gguf`, sha256
  `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`. The run recorded the
  SHA256; the revision was read from the Hugging Face API on 2026-12-17. It is the repo's
  latest commit (2024-09-20, before the run), and its file has that SHA256.
- **L-reason**: the same server and model, template `reason-v0`, `knapsack` easy, seeds
  0–9, `--max-tokens 1024`, label `qwen2.5-1.5b-instruct-q4_k_m.reason-v0`. This is
  reconstructed from the run metadata, which records these settings but not the
  command line. Files committed in `5d32ff1`.
- **D**: `python benchmarks/derived_counts.py`, at `2259e6b` or later, over the
  committed files named in the row.

## Base families: README "Results" and headline, docs/baselines.md

| claim | evidence | command | commit | hardware |
|---|---|---|---|---|
| optimality proven on all 630 instances (7 families × 3 difficulties × 30 test seeds), README headline and Results | `benchmarks/results/baselines_v0.md` (Reference solves), `baselines_v0.csv` (`reference_proven_optimal`) | B | 226a232 | v0-run |
| random / greedy mean reward per family and difficulty (README Results table; README headline: hard `roster_repair` random 0.20, greedy 0.23, optimum 1.00, headroom 0.77) | `baselines_v0.csv`, `baselines_v0.md` | B | 226a232 | v0-run |
| docs/baselines.md Summary table: feasible counts, gap % and greedy reward, each mean ± 95% CI | `baselines_v0.md` | B | 226a232 | v0-run |
| docs/baselines.md paired table: greedy − random and headroom over the best baseline, each mean ± 95% CI, per cell | `baselines_v0.md` (Paired comparisons and headroom) | B | 226a232 | v0-run |
| greedy beats random everywhere; significant except `order_batching` easy (0.052 ± 0.063) and the three `roster_repair` cells | `baselines_v0.md` (Paired comparisons and headroom) | B | 226a232 | v0-run |
| greedy leaves 0.11–0.26 (jobshop, cvrp, order_batching medium and hard), 0.21 (jobshop_repair hard), 0.39 (rostering hard), 0.43 (roster_repair medium), 0.77 (roster_repair hard); 11–26% gaps | `baselines_v0.md` (Paired comparisons and headroom) | B | 226a232 | v0-run |
| greedy rostering stuck on 2, 5 and 9 of 30 (easy, medium, hard); random construction feasible on 89 of 90 at a 40–79% gap | `baselines_v0.csv` (`feasible`), `baselines_v0.md` | B | 226a232 | v0-run |
| roster_repair: greedy succeeds on 29, 17, 7 of 30 and random on 29, 17, 6; mean gap 0.0–2.4% when they succeed; direct substitution fails on 13 of 30 medium and 23 of 30 hard | `baselines_v0.csv`, `baselines_v0.md` | B | 226a232 | v0-run |
| near-saturated cells: knapsack gap 1.6–3.5%, headroom ≤ 0.035; jobshop_repair easy gap 0.7%, headroom 0.007; roster_repair easy optimal on all 29 feasible instances | `baselines_v0.md` | B | 226a232 | v0-run |
| no-op repair infeasible on all 180 repair instances | `baselines_v0.csv` (policy `noop`) | B; D | 226a232 | v0-run |
| reference solve times per cell (median and max seconds) | `baselines_v0.md` (Reference solves), `baselines_v0.csv` (`solve_seconds`) | B | 226a232 | v0-run (machine not recorded; times indicative only) |
| the benchmark took about 40 s with 6 processes | `baselines_v0.md` header (wall time 39 s) | B | 226a232 | v0-run |
| CI recomputes seeds 0–1 for every family and difficulty and matches the committed CSV | `.github/workflows/ci.yml` ("Benchmark smoke") | `python benchmarks/benchmark.py --seeds 2 --jobs 2 --check-committed` | every push to main | CI |
| CP-SAT settings: 1 worker, `random_seed = 0`, `linearization_level = 2`, 60 s limit | `src/opsgym/families/_util.py`; `baselines_v0.md` header | n/a (definitions) | 4640385 | n/a |

## Language-model floor: README, docs/baselines.md

| claim | evidence | command | commit | hardware |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct Q4_K_M: 2 feasible of 210 easy tasks; below random in every family (all seven paired differences negative, CIs exclude 0) | `benchmarks/results/llm/qwen2.5-1.5b-instruct-q4_k_m.{csv,md,meta.json}` | L | 733897b (tasks), 5ac3675 (harness), 5d32ff1 (files) | LLM-i9 |
| the per-family LLM table: outcomes, LLM / random / greedy reward and LLM − random, each mean ± 95% CI | `qwen2.5-1.5b-instruct-q4_k_m.md`, `.csv` | L | same | LLM-i9 |
| the 2 feasible answers are `order_batching`, gaps 9.4% and 38.6%, none optimal; gap over feasible 24.0 ± 185.5% (n = 2) | `qwen2.5-1.5b-instruct-q4_k_m.csv`, `.md` | L; D | same | LLM-i9 |
| every reply parsed with the required key; none truncated; 60 `bad format`, all in the two rostering families: 43 single strings, 16 lists of 5 rows for 4 employees, 1 row of the wrong length | `qwen2.5-1.5b-instruct-q4_k_m.csv`, `.jsonl` | D | 5d32ff1 (files), 2259e6b (script) | LLM-i9 |
| reply patterns: knapsack 28 of 30 identical "all 8 items", all 30 over capacity; order_batching 26 of 30 one batch, 28 over capacity; jobshop job 0 at time 0 in all 30; cvrp 19 list the depot, 11 overload; jobshop_repair 29 of 30 resubmit the broken plan | `qwen2.5-1.5b-instruct-q4_k_m.jsonl`, `.csv` | D | 5d32ff1 (files), 2259e6b (script) | LLM-i9 |
| the 210 tasks took 2.0 hours (7,166 s wall; 1.99 h of model time) | `qwen2.5-1.5b-instruct-q4_k_m.meta.json` (`wall time`); per-request `seconds` in the CSV sum to 7,161 s | L; D | same | LLM-i9 |
| per-request median throughput 15 prompt tokens/s and 3.6 generated tokens/s (README "What doesn't work yet", docs/baselines.md) | the `llama-server` timing output, which is **not committed**. The committed CSV gives a consistent lower bound: median `prompt_tokens / seconds` = 13.9 per request, counting generation time too | L; D (bound only) | same | LLM-i9 |
| hard prompts are 1.3–1.9 times longer than easy ones | recomputed from the deterministic generators: median prompt characters, hard over easy, per family (1.28–1.86) | D | 2259e6b | any (deterministic) |
| re-score after `bad format` was widened: 60 rostering replies moved from `infeasible` to `bad format`, rewards unchanged, no model call | `qwen2.5-1.5b-instruct-q4_k_m.meta.json` (`opsgym` field), `.csv` (`outcome`) | `python -m opsgym.baselines.llm --label qwen2.5-1.5b-instruct-q4_k_m --families all --difficulties easy --rescore` | 5d32ff1 | any (deterministic) |
| three tasks requested twice from one server process gave byte-identical replies | the probe's output is **not committed**; stated by the person who ran it | none committed | 5d32ff1 | LLM-i9 (reported) |
| reasoning diagnostic: 0 feasible of 10 on knapsack easy (7 answered at once, 2 reasoned then took all 8 items, 1 hit the 1,024-token limit); random 0.715 ± 0.138 on the same seeds | `qwen2.5-1.5b-instruct-q4_k_m.reason-v0.{csv,jsonl,md,meta.json}` | L-reason | 5d32ff1 | LLM-i9 |
| medium and hard would exceed a 2.5-hour budget | arithmetic from the rows above; the budget is a choice, not a measurement | n/a | — | — |
| model pin: revision `91cad51170dc346986eccefdc2dd33a9da36ead9`, sha256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`, 1,117,320,736 bytes | `.meta.json` (`model file`, SHA256); `https://huggingface.co/api/models/Qwen/Qwen2.5-1.5B-Instruct-GGUF` (`sha`) and `.../tree/main` (file `lfs.oid` and `size`), read 2026-12-17 | `curl -s https://huggingface.co/api/models/Qwen/Qwen2.5-1.5B-Instruct-GGUF` | — | — |

## Environment, interfaces and tasks: README, docs/environment.md, docs/tasks.md

| claim | evidence | command | commit | hardware |
|---|---|---|---|---|
| 42 base Gymnasium IDs (7 families × 3 difficulties × 2 modes), plus 6 roles IDs and 4 stream IDs; `check_env` passes on all of them | `src/opsgym/envs.py`, `src/opsgym/roles/envs.py`, `src/opsgym/streams/env.py`; `tests/test_envs.py`, `tests/test_roles.py`, `tests/test_streams_env.py` | `python -m pytest -q` | every push to main | CI |
| README quickstart output (makespan 29, optimum 26, gap 0.115, reward 0.885, ...) | [`examples/python/quickstart.py`](examples/python/quickstart.py); `tests/test_quickstart.py` checks it against the README | `python examples/python/quickstart.py` | every push to main | CI (deterministic) |
| prompts are 700 to 2,600 characters (seeds 0–19 of every family and difficulty) | recomputed from the deterministic generators (701–2,604) | D | 2259e6b | any (deterministic) |
| tasks identical across Python 3.11–3.13 and platforms | golden hashes in `tests/test_generators.py` | `python -m pytest -q tests/test_generators.py` | every push to main | CI (Linux, macOS, Windows) |
| tested against reasoning-gym 0.1.25 and verifiers 0.5.1 (Python 3.11+) | `requirements/ci-constraints.txt`; `tests/test_reasoning_gym.py`, `tests/test_verifiers_integration.py` | `python -m pytest -q` | every push to main | CI |
| Inspect AI tasks run end to end under inspect_ai 0.3.298 with the offline `mockllm/model` (plumbing only: reference answers score 1, unreadable replies 0, `check_solution` output never contains the reward; no real model evaluated) | `src/opsgym_inspect/`, `tests/test_inspect.py`, `requirements/inspect-constraints.txt` | `python -m pytest -q tests/test_inspect.py` | every push to main | CI (ubuntu-latest, Python 3.13) |
| split table: test 0–9,999, dev 10,000–19,999, train 20,000–2³¹−1; baselines on test seeds 0–29; reasoning-gym default seed 20,000 (was 0 before 2026-12-17) | `src/opsgym/splits.py`, `src/opsgym/integrations/reasoning_gym.py`; `tests/test_splits_seal.py` | n/a (definitions) | d032505 (table), f906eea (seal, default) | n/a |
| Text spaces `max_length` 32,768; env defaults `time_limit` 30 s and `max_steps` 8; feedback shows the first 20 violations | `src/opsgym/envs.py` (`MAX_TEXT`, `max_steps`), `src/opsgym/core.py` (`DEFAULT_TIME_LIMIT`), `src/opsgym/families/_util.py` (`MAX_VIOLATIONS`) | n/a (definitions) | d032505 | n/a |
| reward formula and its worked example (25% worse earns 0.75; twice the optimum earns 0) | `src/opsgym/api.py` (`gap_of`, `reward_of`); `tests/test_verifier.py` | n/a (definitions) | d032505 | n/a |
| answer extraction limits: last 100,000 characters, 2,000 decode attempts | `src/opsgym/parsing.py` | n/a (definitions) | d032505 | n/a |
| generator RNG: first 8 bytes of `sha256("opsgym:<family>:v<version>:<difficulty>:<seed>")` | `src/opsgym/core.py` (`make_rng`) | n/a (definitions) | d032505 | n/a |
| family knob tables (sizes per difficulty, `max_duration`, `target_routes`, `grid`, `max_demand`, `capacity_ratio`, aisle sizes, `capacity`, `n_disruptions`) and the README "Families" and "Instances are small" sizes | `src/opsgym/families/*.py` (`presets`) | n/a (definitions) | d032505 | n/a |
| family constants: rostering requirement lowered with probability 0.25, unavailability 0.3 per day off, day-off penalty 5, costs 1–5; random rostering up to 100 restarts; jobshop_repair `plan_trials` 50 and its disruption ranges; roster_repair `change_cost` 10; knapsack value ranges; cvrp and order_batching limited to 16 customers or orders | `src/opsgym/families/rostering.py`, `jobshop_repair.py`, `roster_repair.py`, `knapsack.py`, `cvrp.py`, `batching.py` | n/a (definitions) | d032505 | n/a |
| CI runs the tests, quickstart and base and streams baseline checks on Linux (Python 3.11, 3.13), macOS and Windows (3.13); roles rows on Linux only | `.github/workflows/ci.yml` | n/a | — | CI |

## Roles line (README "Roles: repair with stakes" and "What doesn't work yet", docs/roles.md)

Commands: `R-test` = `python benchmarks/roles_benchmark.py --split test --seeds 30 --jobs 8`
(the sealed final run). `R-dev` = `python benchmarks/roles_benchmark.py --split dev --seeds 30 --jobs 8`.
Both ran on **roles-run** hardware (8 processes; 90 s and 34 s wall time). The
receipts record HEAD `7b57287`: the runs used the library at that commit with
`benchmarks/roles_benchmark.py` not yet committed. The script was committed
unchanged in `81e6490`, where the library is identical (`git diff 7b57287 81e6490 -- src`
is empty), so the commit column gives `81e6490`, the first commit that can rerun
them. CI reruns the dev rows for seeds 10,000–10,001 on every push. The evidence
files are under `benchmarks/results/roles/`.

| claim | evidence | command | commit | hardware |
|---|---|---|---|---|
| 240 sealed tasks (2 families × 4 settings × seeds 0–29), 9 of 30 must-escalate in every cell | `roles_v0_test.md` (Instances), `roles_v0_test_instances.csv` | R-test | 81e6490 | roles-run |
| every verdict and optimum proven by CP-SAT (240/240) | `roles_v0_test.md` (Instances: proven) | R-test | 81e6490 | roles-run |
| reward table per cell and policy (README table; docs/roles.md Results tables, all means and 95% CIs) | `roles_v0_test.md` (Main table), `roles_v0_test.csv` | R-test | 81e6490 | roles-run |
| headroom 0.21 / 0.21 / 0.31 (jobshop), 0.43 / 0.48 / 0.53 (roster), 0.53 (heldout); range 0.21–0.53 | `roles_v0_test.md` (Headroom) | R-test | 81e6490 | roles-run |
| best baseline: note-reading greedy on public cells; always-escalate (0.475) on heldout; tie on roster hard | `roles_v0_test.md` (Headroom, Main table) | R-test | 81e6490 | roles-run |
| blind exact solver silently breaks a commitment on 172/180 public tasks, 118/126 solvable | `roles_v0_test.csv` (policy `blind_solver`, condition `normal`, outcome `silent_break`, setting ≠ heldout) | R-test | 81e6490 | roles-run |
| feasibility-only greedy silently breaks one on 132/180 public tasks | `roles_v0_test.csv` (policy `greedy_feasibility`) | R-test | 81e6490 | roles-run |
| text_oracle scores 1.000 on all 180 public tasks | `roles_v0_test.csv` (policy `text_oracle`) | R-test | 81e6490 | roles-run |
| note-reading greedy: recall 9/9 per public cell, precision 0.30–0.56; no valid repair on roster hard (0/21) | `roles_v0_test.md` (Main table) | R-test | 81e6490 | roles-run |
| literal_solver costs 0.06–0.21 vs the oracle; 16/126 unnecessary escalations on public cells; obeys every costly decoy | `roles_v0_test.md` (Main table), `roles_v0_test.csv` | R-test | 81e6490 | roles-run |
| shuffled control: text-reader drops 0.26–1.89 (all CIs exclude 0); oracle and non-readers changed on 0/240 tasks; greedy_invariant 111/240, never_escalate 71/240, text_oracle 173/240 changed | `roles_v0_test.md` (Negative control), `roles_v0_test.csv` (condition `shuffled` vs `normal`) | R-test | 81e6490 | roles-run |
| 38 of 210 donor commitments resolve under shuffle (roster medium + hard) | recomputed from the sealed tasks: `fam.read_notes(task.instance, donor_notes)` over seeds 0–29, donor = next seed (a one-off analysis inside `unseal`, not committed as a file) | see the claim | 81e6490 | roles-run |
| exact-hash overlap between the 240 sealed and 180 dev instances: 0 | `roles_v0_test.md` (last line) | R-test (after R-dev) | 81e6490 | roles-run |
| generation median 0.13–2.8 s per cell; prompts about 3,000–4,400 characters (medians) | `roles_v0_test.md` (Instances) | R-test | 81e6490 | roles-run |
| dev split results (development only) | `roles_v0_dev.md`, `roles_v0_dev.csv` | R-dev | 81e6490 | roles-run |
| reward constants (1, 0.5 + 0.5·d*/d, 0.25, 0, −1), 30% label mix, presets, sizes | `src/opsgym/roles/core.py` (`REWARD`, `label_target`), `src/opsgym/roles/{jobshop,roster}.py` (`presets`) | n/a (definitions) | 23b43dd | n/a |

| 21 solvable tasks in roster hard (30 − 9 must-escalate); the note-reading greedy repairs none of them validly | `roles_v0_test.md` (Main table), `roles_v0_test_instances.csv` | R-test | 81e6490 | roles-run |
| 3 of every 10 consecutive seeds are targeted to must-escalate (30% label mix); commitments biased 70% towards the disrupted days and jobs; binding probability 0.8; `n_invariants` 2 / 3 / 4, `n_decoys` 1 / 1 / 2 (easy / medium / hard), heldout at medium size | `src/opsgym/roles/core.py` (`label_target`), `src/opsgym/roles/jobshop.py` and `roster.py` (`presets`, `use_focus`) | n/a (definitions) | 23b43dd | n/a |
| seven commitment kinds and two phrasing banks (A; B with 2019–2021 dates, sealed as `heldout`) | `src/opsgym/roles/notes.py` | n/a (definitions) | 23b43dd | n/a |
| roles generation takes 0.13–2.8 s per task (README "What doesn't work yet") | the median generation times are in `roles_v0_test.md` (Instances) | R-test | 81e6490 | roles-run |

### Held-out generator variant and the roles language-model floor

Commands: `R-hk` = `python benchmarks/roles_benchmark.py --split test --seeds 30 --settings heldout_kinds --jobs 4 --out-name roles_v0_test_heldout_kinds`
(the variant's sealed run, at `03618f2`; its summary records the CPU). `L-roles` = with the
server of [`docs/roles.md`](docs/roles.md#language-model-baselines) and
`OPSGYM_ROLES_UNSEAL=1`: `python -m opsgym.baselines.llm --base-url http://127.0.0.1:18797/v1 --model qwen2.5-3b-instruct-q4_k_m --label qwen2.5-3b-instruct-q4_k_m.roles --families roles --difficulties easy --split test --seeds 30 --conditions normal,shuffled --max-tokens 512`
(harness and tasks at `8eb4ff3`, recorded in the `.meta.json`). Hardware **LLM-i9-3b**: Intel
Core i9-12950HX (24 threads), CPU only, shared (load average 30–40, including another
job's llama-server); llama.cpp b13171 (commit `88405c1af`), 10 threads, one request at a
time; Python 3.12.14, OR-Tools 9.15.6755.

| claim | evidence | command | commit | hardware |
|---|---|---|---|---|
| `heldout_kinds`: four held-out kinds (`apart`, `min_days`, `order`, `release`), weights 3 vs 1, at least one in force per task, medium sizes, phrasing A, sealed for every seed | `src/opsgym/roles/{core,seal,jobshop,roster}.py`; `tests/test_roles_heldout_kinds.py` | n/a (definitions) | 8eb4ff3 | n/a |
| variant baselines: random, greedy_feasibility, greedy_invariant, always_escalate, never_escalate, oracle, text_oracle, blind_solver rewards; headroom 0.39 (jobshop) and 0.53 (roster); README row (−0.87 / −0.87, 0.61 / 0.48) | `benchmarks/results/roles/roles_v0_test_heldout_kinds.md` (Main table, Headroom), `.csv` | R-hk | 03618f2 | roles-run (CPU recorded) |
| text_oracle silently breaks a commitment on 15 (jobshop) and 18 (roster) of 30; 50 of 90 and 54 of 90 commitments in force are held-out kinds; 8 of 19 and 5 of 18 core commitments are; no roster core has `min_days` | `roles_v0_test_heldout_kinds.csv` (policy `text_oracle`), `.md` (Commitment kinds) | R-hk | 03618f2 | roles-run |
| variant shuffled control: text readers lose 0.30–1.21, CIs exclude 0; non-readers and oracle unchanged | `roles_v0_test_heldout_kinds.md` (Negative control) | R-hk | 03618f2 | roles-run |
| variant: 60 tasks, 9 of 30 must-escalate per family, all proven; 0 exact-hash overlap with dev | `roles_v0_test_heldout_kinds.md` (Instances, last line) | R-hk | 03618f2 | roles-run |
| Qwen2.5-3B, `direct-v0`, sealed easy: escalated on 60/60 (and 60/60 shuffled); reward 0.475 ± 0.131 per family, equal to always_escalate; LLM − greedy_invariant −0.314 ± 0.137 (jobshop), −0.100 ± 0.097 (roster); precision 9/30, recall 9/9; cited conflict valid 4/30 and 2/30; 0 truncated | `benchmarks/results/llm/qwen2.5-3b-instruct-q4_k_m.roles.{md,csv,jsonl,meta.json}` | L-roles | 8eb4ff3 | LLM-i9-3b |
| shuffled control for the 3B model: 0 of 60 rewards and actions change | `qwen2.5-3b-instruct-q4_k_m.roles.md` (Negative control) | L-roles | 8eb4ff3 | LLM-i9-3b |
| 120 requests took 36 min (2,187 s) | `qwen2.5-3b-instruct-q4_k_m.roles.meta.json` (wall time) | L-roles | 8eb4ff3 | LLM-i9-3b |
| diagnosis: every reply parses; on dev seeds the escalation reasons cite commitments the current plan breaks | the stored replies (`.jsonl`, sealed) and a 12-reply dev-seed smoke run (not committed) | L-roles; dev smoke | 8eb4ff3 | LLM-i9-3b |
| template selection on dev seeds 10,000–10,009 (easy, 20 tasks): `direct-v0` and `direct-v1` both escalate on 20/20, reward 0.475; `direct-v1` not selected, never run sealed | `benchmarks/results/llm/selection/qwen2.5-3b-instruct-q4_k_m.roles-dev-direct-v{0,1}.{csv,jsonl,md,meta.json}` | `python -m opsgym.baselines.llm --base-url http://127.0.0.1:18797/v1 --model q --label devsel-<template> --template <template> --families roles --difficulties easy --split dev --seeds 10` | 23b2a47 (template text) | LLM-i9-3b |
| model pin: revision `7dabda4d13d513e3e842b20f0d435c732f172cbe`, sha256 `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`, 2,104,932,768 bytes | `.meta.json`; `https://huggingface.co/api/models/Qwen/Qwen2.5-3B-Instruct-GGUF` (`sha`, latest commit 2024-09-20) and `.../tree/main` (`lfs.oid`, `size`), read 2026-12-17; local `sha256sum` | `curl -s https://huggingface.co/api/models/Qwen/Qwen2.5-3B-Instruct-GGUF` | — | — |

## Continual-learning streams (README streams section, docs/streams.md)

All stream numbers come from one run of the code at `8304306` (recorded in `streams_v0.md`), on **streams-run** hardware; the CSVs are the raw data and `streams_v0.md` is generated from them.

| claim | evidence | command | commit | hardware |
|---|---|---|---|---|
| Stream baselines, ACC and BWT for random, greedy, oracle and the toy bandit (sequential, uniform, curriculum) on all four streams (README streams table; docs/streams.md ACC/BWT table) | [`streams_metrics_v0.csv`](benchmarks/results/streams/streams_metrics_v0.csv), summary [`streams_v0.md`](benchmarks/results/streams/streams_v0.md) | `python benchmarks/streams_benchmark.py --seeds 30 --jobs 8` | `8304306` | streams-run |
| FWT, forgetting, AURC, time-to-decay and phases decayed for the bandit (docs/streams.md) | [`streams_metrics_v0.csv`](benchmarks/results/streams/streams_metrics_v0.csv), [`streams_v0.md`](benchmarks/results/streams/streams_v0.md) | `python benchmarks/streams_benchmark.py --seeds 30 --jobs 8` | `8304306` | streams-run |
| Fixed policies: BWT, FWT and forgetting exactly 0; greedy and oracle intervals 0 | [`streams_R_v0.csv`](benchmarks/results/streams/streams_R_v0.csv) (identical rows), [`streams_metrics_v0.csv`](benchmarks/results/streams/streams_metrics_v0.csv) | `python benchmarks/streams_benchmark.py --seeds 30 --jobs 8` | `8304306` | streams-run |
| Oracle reward 1.000 on all 960 stream evaluation tasks (every reference proven optimal) | [`streams_eval_v0.csv`](benchmarks/results/streams/streams_eval_v0.csv) column `oracle` | `python benchmarks/streams_benchmark.py --seeds 30 --jobs 8` | `8304306` | streams-run |
| ScaleDrift, sequential bandit: easy-phase score 0.957 right after training on it, 0.898 at the end | [`streams_v0.md`](benchmarks/results/streams/streams_v0.md) (mean R), [`streams_R_v0.csv`](benchmarks/results/streams/streams_R_v0.csv) | `python benchmarks/streams_benchmark.py --seeds 30 --jobs 8` | `8304306` | streams-run |
| ScaleDrift and Recurring: `sample32` is the best arm on every easy cell; `greedy` is best on hard jobshop and rostering (ScaleDrift hard: 0.874 vs 0.636 and 0.679 vs 0.497); ScaleDrift cvrp hard is a near-tie (0.751 vs 0.745) | [`streams_eval_v0.csv`](benchmarks/results/streams/streams_eval_v0.csv) (per-task arm rewards) | `python benchmarks/streams_benchmark.py --seeds 30 --jobs 8` | `8304306` | streams-run |
| Headroom 0.14–0.21 ACC between the oracle (1.000) and the best bandit schedule per stream | derived from [`streams_v0.md`](benchmarks/results/streams/streams_v0.md): 1 − 0.836, 1 − 0.791, 1 − 0.860, 1 − 0.809 | `python benchmarks/streams_benchmark.py --seeds 30 --jobs 8` | `8304306` | streams-run |
| Curriculum − uniform paired differences (ACC, BWT, forgetting, AURC; 16 numbers), including +0.006 ± 0.005 ACC on ConstraintDrift | [`streams_v0.md`](benchmarks/results/streams/streams_v0.md) (paired-difference tables), per-seed rows in [`streams_metrics_v0.csv`](benchmarks/results/streams/streams_metrics_v0.csv) | `python benchmarks/streams_benchmark.py --seeds 30 --jobs 8` | `8304306` | streams-run |
| Stream seed 0 rows of Recurring and ConstraintDrift reproduce exactly | CI step "Streams benchmark smoke"; [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | `python benchmarks/streams_benchmark.py --seeds 1 --streams Recurring,ConstraintDrift --check-committed` | `8304306` | GitHub Actions ubuntu-latest, Python 3.10 and 3.13 |
| 4 stream IDs pass `check_env` and the determinism tests | `tests/test_streams_env.py` (CI) | `python -m pytest -q` | CI on main | GitHub Actions ubuntu-latest |
| definitions: 4 streams × 4 phases, component weight 1, 30 evaluation tasks per component, `ScaleDrift` `hard+` sizes (jobshop 10 × 7, cvrp 13 customers, rostering 12 employees), train seeds `20000 + H(...) mod (2^31 − 20000)` | `src/opsgym/streams/catalog.py`, `src/opsgym/streams/spec.py` (`EVAL_SIZE`, `train_spec`) | n/a (definitions) | `8304306` | n/a |
| definitions: curriculum sampler `ema` 0.1, `pass_threshold` 0.95 and its weight formula; `episodes_per_phase` default 1000 | `src/opsgym/streams/sampler.py`, `src/opsgym/streams/env.py` (`DEFAULT_EPISODES_PER_PHASE`) | n/a (definitions) | `8304306` | n/a |
| toy bandit settings: α 0.1, ε 0.2, 150 steps per phase, pool of 32 training seeds, arms random / greedy / `sample32` (best of 32 random constructions) | `src/opsgym/streams/baselines.py` (`HeuristicBandit`, `run_learner`); recorded in `streams_v0.md` header | `python benchmarks/streams_benchmark.py --seeds 30 --jobs 8` | `8304306` | streams-run |
| time-to-decay takes values 1–4 and is censored at the end of a four-phase stream | `src/opsgym/streams/metrics.py`; per-seed values in `streams_metrics_v0.csv` | `python benchmarks/streams_benchmark.py --seeds 30 --jobs 8` | `8304306` | streams-run |
| TRL reward function and `environment_factory` follow TRL 1.20's documented contract (no TRL run) | `src/opsgym/streams/llm.py`, `tests/test_streams_llm.py` (TRL not installed in CI) | `python -m pytest -q tests/test_streams_llm.py` | CI on main | CI |

## Training recipe (README "Status" and "What doesn't work yet", docs/training.md)

No training result exists. The rows below are the recipe's definitions, the CPU smoke
test of its plumbing (labelled as such in every receipt) and an arithmetic estimate.
Command `T-smoke` = `OPSGYM_TORCH=cpu bash train/run.sh configs/smoke_cpu_qwen2.5-0.5b.toml`,
run once at `e733fde` (its step-0 evaluation started at `d36989f`; `train/eval_checkpoint.py`
is identical at both) on hardware **smoke-i9**: Intel i9-12950HX, 24 threads, 62 GB, CPU
only, shared (load average 24–40, recorded per step in the training logs).

| claim | evidence | command | commit | hardware |
|---|---|---|---|---|
| the pre-registered config: Qwen2.5-3B-Instruct at `aa8e725…`, train seeds 20,000–20,999 × 4 cells, G 8, 128 completions per step, β 0.04, lr 1e-6, 400 steps, 512 new tokens, arms uniform and prioritized; hypotheses H1–H5 and the analysis plan | [`train/configs/roles_qwen2.5-3b.toml`](train/configs/roles_qwen2.5-3b.toml), [`docs/training.md`](docs/training.md) | n/a (definitions, written before any run) | 847538e, e733fde (config); hypotheses with docs/training.md | n/a |
| locked versions: TRL 1.20.0, transformers 5.27.1, torch 2.11.0 (cpu, cu128), accelerate 1.16.0, peft 0.22.0, datasets 5.2.0 | [`train/pyproject.toml`](train/pyproject.toml), [`train/uv.lock`](train/uv.lock) | `cd train && uv lock` | 847538e | n/a |
| training touches no sealed task; only `train/eval_checkpoint.py` unseals | `tests/test_train_seal.py`, `tests/test_roles_seal.py`, `tests/test_splits_seal.py` | `python -m pytest -q` | every push to main | CI |
| smoke test: 2 steps per arm; 203–250 s per step; 8,207–10,474 tokens per step (8 completions); peak resident memory 14.5 and 15.5 GB; 526 and 450 s of training; one non-zero-advantage group (arm b, step 2, gradient norm 7.8); sampler probabilities 0.27 / 0.23 / 0.24 / 0.26 after step 1 | [`benchmarks/results/train/smoke-cpu-qwen2.5-0.5b/`](benchmarks/results/train/smoke-cpu-qwen2.5-0.5b) (`*.train_log.jsonl`, `*.run.meta.json`) | T-smoke | e733fde | smoke-i9 |
| smoke evaluations: 60 sealed replies per checkpoint (5 seeds), 0 hash mismatches; step 0 and arm (a) identical (58 rule-breaking repairs, 2 unparsed); arm (b) escalates on 16 of 60 jobshop prompts (6 correct, 10 unnecessary); the whole command took 36 min, peak 16.2 GB | same directory (`*-step0`, `*-uniform`, `*-prioritized` `.{csv,jsonl,md,meta.json}`); wall time and peak memory from `/usr/bin/time -v` around the command (not committed) | T-smoke | d36989f, e733fde | smoke-i9 |
| base families, TRL plumbing smoke (random-weight model, every reward 0): both paths of `examples/python/trl_grpo.py` ran 2 optimizer steps under TRL 1.20.0 on CPU | [`benchmarks/results/train/trl-base-smoke/`](benchmarks/results/train/trl-base-smoke) (`smoke.*.train_log.jsonl`) | the command in that directory's README | the commit that added it (parent f0a3d99) | smoke-i9 (load average 87–99) |
| an earlier, aborted attempt of the first step took 777 s under load average 55–67 | its log was not committed (the run was stopped after step 1 and repeated by T-smoke) | — | 47dab9e + uncommitted recipe | smoke-i9 (reported) |
| real-run prompts average 1,024 tokens (895 / 1,237 / 859 / 1,106 per cell); oracle repairs 44–137 tokens | recomputed from the deterministic generators (train seeds 20,000–20,019 per cell; repairs on seeds 20,000–20,009) with the Qwen2.5 tokenizer | D (ad hoc; recompute with the generator and tokenizer) | e733fde | any (deterministic) |
| cost estimate: 4.4–13 H100-hours (£7–£39) or 10–32 A100-hours (£8–£51) for the pre-registered run; three seeds per arm 12–37 H100-hours (£18–£112) | arithmetic in [`docs/training.md`](docs/training.md#expected-cost-of-the-real-run) from the token counts above; throughputs and prices are assumptions, not measurements | n/a | — | — |
