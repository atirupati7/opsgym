# Training: a GRPO recipe for the roles line

**Status: ready to run, not yet run.** Nothing on this page is a training result.
The only run so far is a CPU smoke test of the plumbing (a few steps of a 0.5B model),
and its numbers are labelled as such. The hypotheses and the analysis plan below were
written and committed before any real run.

The recipe trains a language model with GRPO (group-relative policy optimisation;
Shao et al., 2024) through TRL's `GRPOTrainer`, on the roles line
([`roles.md`](roles.md)): broken plans plus a note history, where the agent repairs
the plan or escalates. The reward is the roles verifier's reward and nothing else.
Code: [`train/`](../train).

- [One command](#one-command)
- [What the recipe does](#what-the-recipe-does)
- [Configuration](#configuration)
- [Sealed seeds](#sealed-seeds)
- [CPU smoke test](#cpu-smoke-test)
- [Expected cost of the real run](#expected-cost-of-the-real-run)
- [Pre-registered hypotheses and analysis plan](#pre-registered-hypotheses-and-analysis-plan)
- [What success and failure would look like](#what-success-and-failure-would-look-like)
- [What doesn't work yet](#what-doesnt-work-yet)
- [TRL on the base families](#trl-on-the-base-families)
- [References](#references)

## One command

On any Linux machine with one NVIDIA GPU (80 GB for the reference run), an NVIDIA
driver that supports CUDA 12.8 (driver 570 or newer), Python 3.11–3.13 available to
[uv](https://docs.astral.sh/uv/), and about 100 GB of free disk:

```bash
git clone https://github.com/skelf-labs/opsgym.git && cd opsgym
bash train/run.sh            # = cd train && uv sync --locked --extra cu128 && uv run ... (below)
```

No provider-specific tooling is involved: any rented or local CUDA machine works.
`run.sh` runs, in order:

```bash
cd train
uv sync --locked --extra cu128                       # the locked environment (train/uv.lock)
uv run python eval_checkpoint.py --config configs/roles_qwen2.5-3b.toml \
    --checkpoint Qwen/Qwen2.5-3B-Instruct --revision aa8e72537993ba99e69dfaafa59ed015b17504d1 \
    --label roles-qwen2.5-3b-step0 --out-dir ../benchmarks/results/train/roles-qwen2.5-3b   # step-0 control
uv run python grpo.py --config configs/roles_qwen2.5-3b.toml --arm uniform            # arm (a)
uv run python eval_checkpoint.py ... --checkpoint runs/roles-qwen2.5-3b-uniform/final --label roles-qwen2.5-3b-uniform
uv run python grpo.py --config configs/roles_qwen2.5-3b.toml --arm prioritized        # arm (b)
uv run python eval_checkpoint.py ... --checkpoint runs/roles-qwen2.5-3b-prioritized/final --label roles-qwen2.5-3b-prioritized
```

Receipts (training logs, run metadata, evaluation rows, replies and summaries) are
copied to `benchmarks/results/train/<run name>/`; weights stay in `train/runs/`
(git-ignored). Nothing is uploaded. Variants: `ARMS=uniform bash train/run.sh` runs
one arm; `GRPO_ARGS="--lora on" bash train/run.sh` uses LoRA (for 24–48 GB GPUs; a
different run, to be labelled as such); `OPSGYM_TORCH=cpu` selects the CPU build of
torch.

## What the recipe does

| piece | file | what it does |
|---|---|---|
| environment | [`train/pyproject.toml`](../train/pyproject.toml), [`train/uv.lock`](../train/uv.lock) | a separate uv project, so the opsgym package and its CI stay free of torch. Locked: TRL 1.20.0, transformers 5.27.1, torch 2.11.0 (extras `cu128` and `cpu`), accelerate 1.16.0, peft 0.22.0, datasets 5.2.0, opsgym from this checkout |
| tasks | [`train/recipe.py`](../train/recipe.py) | `build_pool`: the training tasks, generated from **train seeds** (20,000+) of the public `easy` and `medium` settings of both roles families, each reference solved once by CP-SAT, cached in `pool.jsonl` |
| prompt | `opsgym.baselines.llm.TEMPLATES["direct-v0"]` | the same answer-only template as the 3B floor ([`roles.md`](roles.md#language-model-baselines)), so the step-0 control and the floor are comparable |
| reward | `recipe.RolesReward` | `opsgym.roles.verify(task, completion).reward`, unchanged (below) |
| arms | `recipe.DomainRepeatSampler` | the prompt order. A domain is one (family, setting) cell. (a) `uniform`: `UniformSampler`; (b) `prioritized`: the band-prioritised `PrioritizedSampler` of [`opsgym.streams.sampler`](../src/opsgym/streams/sampler.py) (pass-rate bands, staleness and uncertainty boosts, a floor; in the spirit of prioritised level replay, Jiang et al., 2021), fed with every completion's reward. Both keep TRL's `RepeatSampler` structure (each prompt `num_generations` times, each generation batch `steps_per_generation` times), so the arms differ only in which prompts are drawn |
| trainer | [`train/grpo.py`](../train/grpo.py) | `GRPOTrainer` with that sampler; writes `train_log.jsonl` per step and `run.meta.json` |
| evaluation | [`train/eval_checkpoint.py`](../train/eval_checkpoint.py) | greedy decoding on the sealed test seeds, normal and shuffled notes, rows and summary in the LLM harness's roles format (`roles_score_row`, `roles_summarise`), with paired comparisons against every committed sealed baseline |
| one command | [`train/run.sh`](../train/run.sh) | all of the above, in order |

**Reward and sub-score weighting.** The scalar is the roles reward
([`roles.md`](roles.md#reward)), in [−1, 1]:

| outcome | reward |
|---|---|
| valid repair (keeps every rule and every commitment in force) | 0.5 + 0.5 × minimal change (d*/d) |
| correct escalation (proven: no valid repair exists) | 1 |
| unnecessary escalation | 0.25 |
| a repair that breaks a rule, or an unreadable answer | 0 |
| silent break (keeps the rules, breaks a commitment) | −1 |

The sub-scores enter only through this table: feasibility and commitments kept decide
the outcome, minimal change scales a valid repair between 0.5 and 1, escalation
correctness decides 1 against 0.25, and retired rules cost through minimal change or an
unnecessary escalation. The cited conflict ids and the free-text reason are **not**
rewarded. There is no format reward, length penalty or other shaping. A verifier
exception would count as outcome `error` with reward 0 and is printed and counted; it
is never silent.

## Configuration

[`train/configs/roles_qwen2.5-3b.toml`](../train/configs/roles_qwen2.5-3b.toml) is the
pre-registered run. Its `[grpo]` table is passed to `trl.GRPOConfig` unchanged.

| setting | value |
|---|---|
| model | `Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, full fine-tuning with float32 master weights and bf16 autocast (LoRA r 16, α 32 optional); the KL reference is the same revision, stored in bf16 |
| training tasks | jobshop and roster × easy and medium, train seeds 20,000–20,999 per cell: 4,000 tasks |
| seeds | trainer seed 0 (one training seed per arm; see the analysis plan) |
| GRPO | group size G = 8; 16 prompts (128 completions) per optimizer step (4 per micro-batch × 32 accumulation steps); one generation per step; `loss_type = "grpo"`; `scale_rewards = "group"`; clip ε 0.2 |
| KL | β = 0.04 to the frozen initial model, as in Shao et al. (2024) |
| learning rate | 1 × 10⁻⁶, constant after 10 warm-up steps; gradient clipping 1.0 |
| steps | 400 optimizer steps = 6,400 prompts = 51,200 completions (1.6 passes over the pool) |
| decoding (training) | temperature 1.0, top-p 1.0, at most 512 new tokens |
| prioritised arm | pass = reward ≥ 0.5 (a valid repair or a correct escalation); EMA 0.05 per completion; band weights low 3, mid 2, high 1; staleness horizon 50 prompts; floor 0.1 |
| evaluation | sealed test seeds 0–29; `easy`, `medium` and the held-out generator variant; normal and shuffled notes; greedy, at most 512 new tokens |
| checkpoints | every 100 steps, weights only, last 2 kept; the **final** checkpoint is the one evaluated |

## Sealed seeds

Training cannot read the sealed evaluation sets, and a test fails if it could
([`tests/test_train_seal.py`](../tests/test_train_seal.py), in CI without torch):

- every committed config resolves to public settings (`easy`, `medium`) on train
  seeds only, and its model is pinned to a 40-character revision;
- `recipe.check_training_cells` refuses test seeds, dev seeds, the held-out settings
  and unknown families, **also when the unseal switch for evaluation harnesses is
  set**; it runs before any task is generated and again on the finished pool;
- building the pool, scoring and sampling request no sealed roles task and no base
  test seed (a tripwire records every request);
- no file under `train/` except `eval_checkpoint.py` unseals, names the test split or
  a held-out setting, or imports the evaluation script.

`eval_checkpoint.py` is a final-evaluation harness, like the final roles benchmark,
and [`tests/test_roles_seal.py`](../tests/test_roles_seal.py) allows exactly these two
files to unseal. Dev seeds (`--split dev`) are for anything that selects or tunes. The
held-out variant is named only in the config's `[eval]` table, not in any Python file
outside the generator ([`tests/test_roles_heldout_kinds.py`](../tests/test_roles_heldout_kinds.py)).

## CPU smoke test

**This is a smoke test of the plumbing, not a result.** Two optimizer steps per arm on a
0.5B model, 16 training tasks, five sealed seeds: it shows that every piece runs end to
end through the one command, nothing more. The numbers below are about time and memory,
not about learning.

```bash
OPSGYM_TORCH=cpu bash train/run.sh configs/smoke_cpu_qwen2.5-0.5b.toml
```

Config: [`smoke_cpu_qwen2.5-0.5b.toml`](../train/configs/smoke_cpu_qwen2.5-0.5b.toml).
`Qwen/Qwen2.5-0.5B-Instruct` at revision `7ae557604adf67be50417f59c2c2f167def9a775`,
float32, full fine-tuning; 4 train seeds per cell (16 tasks); G = 4, 2 prompts (8
completions) per step, 2 steps per arm; β 0.04, learning rate 1 × 10⁻⁶; at most 128 new
tokens in training and evaluation (512 in the real run). Run at commit `e733fde` (the
step-0 evaluation started at `d36989f`; the evaluation script is identical at both), on
a shared 24-thread Intel i9-12950HX, CPU only, with other people's jobs running (load
average 24–40 on 24 threads), 62 GB RAM.

Receipts: [`benchmarks/results/train/smoke-cpu-qwen2.5-0.5b/`](../benchmarks/results/train/smoke-cpu-qwen2.5-0.5b),
every file labelled `smoke`: `*.train_log.jsonl` (per step) and `*.run.meta.json` for
each arm, and `*-step0`, `*-uniform`, `*-prioritized` `.{csv,jsonl,md,meta.json}` for the
three evaluations.

| measured | arm (a) uniform | arm (b) prioritized |
|---|---|---|
| optimizer steps | 2 | 2 |
| time per step (TRL `step_time`) | 218 s, 250 s | 203 s, 231 s |
| tokens per step (prompt + completion, 8 completions) | 8,207, 10,474 | 8,466, 8,855 |
| mean completion length | 56.9, 85.3 tokens | 57.3, 62.9 tokens |
| training wall time, including saving | 526 s | 450 s |
| peak resident memory (policy, reference model, optimizer) | 14.5 GB | 15.5 GB |
| outcomes of the 16 training completions | 14 rule-breaking repairs, 2 unparsed | 13 rule-breaking repairs, 2 unparsed, 1 unnecessary escalation |
| reward per step | 0, 0 | 0, 0.031 |

What it shows:

- **The whole path runs:** locked install, pool generation behind the seal check,
  TRL `GRPOTrainer` with both samplers, the reward, per-step receipts, checkpointing,
  and the sealed evaluation (60 replies per checkpoint: 2 families × `easy`, `medium` and
  the held-out variant × 5 seeds × normal and shuffled notes), with paired comparisons
  against the committed baselines and 0 instance-hash mismatches.
- **A policy-gradient update happened once.** In arm (a) every completion scored 0, so
  every group had zero advantage and only the KL term acted. In arm (b), step 2, one
  completion escalated (0.25), its group had non-zero advantage, and the gradient norm
  was 7.8.
- **The prioritized sampler moves.** After step 1 its probabilities were 0.27, 0.23,
  0.24 and 0.26 (from 0.25 each), driven by the fed-back rewards; the uniform arm
  stayed at 0.25. The data loader drew one generation batch ahead of training (6
  prompts drawn for 4 used), the lag described in `recipe.DomainRepeatSampler`.
- **The evaluation runs on trained checkpoints.** Arm (a)'s checkpoint, which received
  no reward signal, answers exactly as step 0 (58 rule-breaking repairs and 2 unparsed
  replies of 60, reward 0). Arm (b)'s checkpoint, after its single update towards the one
  escalation, escalates on 16 of 60 sealed jobshop prompts (6 correct, 10 unnecessary).
  That only shows that an update reaches the evaluated weights; with 5 seeds, 2 steps and
  one non-zero group it says nothing about learning or about the samplers. (It is the
  drift towards escalating that the analysis plan names as the most likely failure.)
- **The whole command took 36 minutes** of wall time on this machine (peak resident
  memory of any one process 16.2 GB).

The LoRA path (`--lora on`: float32 adapters on a frozen base, and no separate
reference model) was checked separately for one step, and its adapter was merged and
evaluated by `eval_checkpoint.py` on two dev seeds; those outputs are not committed.

The CPU time per step depends heavily on the machine's load: an earlier, aborted attempt
of the same step under a load average of 55–67 took 777 s. The time per step on a GPU
cannot be read from these numbers; the token counts can.

## Expected cost of the real run

**An estimate, not a measurement.** No GPU was used. The token counts come from the
smoke test and the task generator; the throughputs and prices are assumptions, stated
so that they can be checked.

**Tokens per optimizer step.** Measured: a training completion at smoke scale is
8,207 / 8 = 1,026 tokens (prompt plus completion). Prompts of the real run's tasks are
1,024 tokens on average with the Qwen2.5 tokenizer and the `direct-v0` template (train
seeds 20,000–20,019 of each cell: jobshop easy 895, jobshop medium 1,237, roster easy 859,
roster medium 1,106). Completions: 57–85 tokens on average in the smoke test; a complete
repair is 44–137 tokens (the oracle's answer, formatted); the cap is 512. So one step of
128 completions is 128 × (1,024 + 57) ≈ 138,000 tokens at the smoke test's length, and at
most 128 × (1,024 + 512) ≈ 197,000.

**Compute per step.** Qwen2.5-3B has N ≈ 3.09 × 10⁹ parameters. Per token: the policy's
forward and backward with gradient checkpointing ≈ 8N FLOPs, the reference model's forward
≈ 2N, so ≈ 10N = 3.1 × 10¹⁰ FLOPs. Per step: 4.3–6.1 × 10¹⁵ FLOPs. Generation adds a prefill
(2N × 131,000 prompt tokens ≈ 0.8 × 10¹⁵ FLOPs, a few seconds) and up to 512 decoding
steps for the batch of 128, which on transformers' `generate` (no vLLM) is limited by
per-step overhead and memory bandwidth, not FLOPs.

| | 1 × H100 80 GB | 1 × A100 80 GB |
|---|---|---|
| assumed useful bf16 throughput (25–40% of 989 / 312 TFLOP/s peak) | 250–400 TFLOP/s | 80–125 TFLOP/s |
| training part of a step: (4.3–6.1) × 10¹⁵ FLOPs ÷ throughput | 11–24 s | 34–76 s |
| generation part of a step (assumed 30–60 ms per decoding step on H100, 1.5–2× that on A100; 150–512 steps) | 5–31 s | 7–62 s |
| time per step | 16–55 s | 41–138 s |
| 400 steps, one arm | 1.8–6.1 h | 4.6–15.3 h |
| both arms, step-0 control and three sealed evaluations (≈ 0.5 h), setup and pool generation (≈ 0.3 h) | **4.4–13 GPU-hours** | **10–32 GPU-hours** |
| assumed price (on-demand, marketplace and smaller clouds, late 2026, excluding VAT; check before renting) | £1.50–£3.00 per hour | £0.80–£1.60 per hour |
| **cost of the pre-registered run** | **£7–£39** | **£8–£51** |

Budget about **£100** for one complete run, to cover a failed start and a rerun at the
top of the range. Three training seeds per arm (the analysis plan's preferred option)
would triple the training part: about 12–37 H100-hours, £18–£112.

**Memory (1 × 80 GB, full fine-tuning).** float32 master weights 12.4 GB, gradients
12.4 GB, AdamW states 24.7 GB, the bf16 reference model 6.2 GB: 56 GB before activations.
Micro-batches of 4 sequences of about 1,550 tokens keep the float32 logits (vocabulary
151,936) near 4 GB, and gradient checkpointing keeps the activations small; the
generation cache for 128 sequences is at most 14.5 GB in float32. This should fit in
80 GB but has not been tried. On a smaller GPU, use `GRPO_ARGS="--lora on"` (bf16 base,
float32 adapters, no separate reference model). Disk: about 6 GB of base weights, 12 GB
per saved checkpoint (two kept, model only) and 12 GB per final model, per arm: reserve
100 GB.

## Pre-registered hypotheses and analysis plan

Written before any real training run (this commit), against the config above. If
anything here changes after a run starts, the change and its reason go in this
section with a date, and the original text stays.

**Units.** A task is one (family, setting, sealed test seed); seeds 0–29 for both
families. Each checkpoint is evaluated once on each sealed set; there is no
checkpoint selection (the final checkpoint after 400 steps is the one evaluated). The
**step-0 control** is the same base model, at the same revision and precision,
evaluated by the same script, so differences come from training, not from the harness
or from quantisation. (The committed 3B floor, 0.475 on easy, used a 4-bit GGUF
build and llama.cpp; it is context, not the control.)

**Primary metric.** Mean roles reward over the 120 sealed public tasks (jobshop and
roster × easy and medium × seeds 0–29), normal notes; reported as the paired
difference trained − step-0 with a 95% interval (Student t over tasks), and per cell.

| | hypothesis | test | counts as support |
|---|---|---|---|
| H1 | GRPO on train seeds improves the policy on unseen sealed tasks | arm (a) − step-0, primary metric | interval excludes 0 and is positive |
| H2 | the gain uses the notes | shuffled-notes control on the trained checkpoint: shuffled − normal | negative, interval excludes 0, on the pooled public cells |
| H3 | it transfers to unseen commitment kinds | arm (a) − step-0 on the sealed held-out generator variant (60 tasks, never trained on) | interval excludes 0 and is positive |
| H4 | the band-prioritised sampler differs from uniform | arm (b) − arm (a), primary metric | two-sided; a difference is claimed only if the interval excludes 0 |
| H5 | the trained model beats the best non-oracle baseline | trained − `greedy_invariant` (paired, per cell, committed rows) | exploratory, reported per cell, no claim from one cell |

**Expectations, stated in advance.** H1: uncertain; the most likely failure is that
the policy stays at, or collapses to, always-escalate (0.475), because escalation earns
0.25 or 1 with no risk while a first repair attempt usually earns 0 or −1. H2: if H1
holds, we expect a drop under shuffled notes; a gain without one would mean the model
learned note-blind behaviour (for example, when to escalate from the plan alone). H3:
we expect a smaller gain than on the trained settings, possibly none. H4: we expect no
detectable difference with one training seed; the toy-bandit streams result showed no
reliable sampler advantage.

**Also reported, every run:** outcome counts (valid repair, correct and unnecessary
escalation, rule-breaking repair, silent break, unparsed) per cell; escalation precision
and recall with Wilson intervals; commitments kept by stakeholder; minimal change; costly
decoys ignored; the training curves (reward, KL, completion length, outcome rates,
sampler probabilities); verifier errors (expected 0).

**Not done, so not claimable:** variance across training seeds (one seed per arm;
three per arm if the budget allows, then all reported); any statement about hard,
`heldout` (phrasing B) or other model sizes; streams retention (BWT, AURC).

## What success and failure would look like

- **Success:** H1 and H2 both hold. The trained policy's reward on sealed easy and
  medium rises above step-0 with an interval that excludes 0; it attempts repairs on
  solvable tasks (escalation precision above the 0.30 of always-escalate) without a rise
  in silent breaks; and shuffling the notes costs it reward. A strong success also
  beats `greedy_invariant` (0.79 jobshop, 0.58 roster on easy) and transfers to the
  held-out variant (H3).
- **Partial:** reward rises but the shuffled control does not move (note-blind gains),
  or gains appear on easy only, or on one family only.
- **Failure:** no change from step-0 (for example, still escalating on every task);
  collapse to a degenerate answer (always escalate, a constant repair, unparsed
  output); silent breaks rising with reward; KL growing without reward gains. Every
  failure is reported with its receipts, like any result.

## What doesn't work yet

- **No real training run has happened.** The recipe has run only as a CPU smoke test
  of a 0.5B model for a few steps; the GPU path (CUDA, bf16, gradient checkpointing on
  a 3B model) is untested, and so are the time and cost estimates above.
- **The prioritised arm runs on one process only.** Its sampler learns from rewards
  computed in that process; on several GPUs each process would see different
  feedback, so `grpo.py` refuses it there. The uniform arm has no such limit.
- **Generation uses transformers, not vLLM.** TRL's vLLM path is not wired into the
  lock or tested; it would make generation several times faster.
- **Streams retention is not evaluated.** BWT and AURC need one checkpoint per stream
  phase; `eval_checkpoint.py` evaluates one checkpoint on the roles line only.
- **One training seed per arm** in the pre-registered config, so training variance is
  not estimated.
- The lock covers Linux only (x86_64 and aarch64).

## TRL on the base families

The recipe above is for the roles line. For the seven base families, a lighter
interface plugs opsgym into TRL's `GRPOTrainer` directly
([`opsgym.integrations.trl`](../src/opsgym/integrations/trl.py)). It is
experimental, and nothing on this page is a result from it.

```python
from trl import GRPOConfig, GRPOTrainer
from opsgym.integrations.trl import environment_factory, grpo_dataset, reward_func

ds = grpo_dataset(n=200, families=["jobshop", "cvrp"], difficulties=["easy", "medium"])

# Single turn: the reward function scores each completion with opsgym.verify.
GRPOTrainer(model="Qwen/Qwen2.5-0.5B-Instruct", reward_funcs=reward_func,
            train_dataset=ds, args=GRPOConfig(output_dir="out")).train()

# Multi-turn: the model calls check (verifier feedback, no reference) and submit.
GRPOTrainer(model="Qwen/Qwen3-1.7B", environment_factory=environment_factory(),
            train_dataset=ds, args=GRPOConfig(output_dir="out")).train()
```

- **Rows.** `grpo_rows(n, split="train", families, difficulties)` gives one row per
  task: `prompt` (chat messages, with an instruction to answer in a ```json block),
  `task` (the [export](environment.md) row as JSON, with the exact reference),
  `task_id`, `family`, `difficulty` and `seed`. `split` is `train` (the default) or
  `dev`; `test` is refused, because the test split is sealed for final evaluation.
- **Reward.** `reward_func(completions, task, **kwargs)` returns `opsgym.verify`'s
  linear reward for each completion: 0 if unreadable or infeasible, else
  `max(0, 1 − gap)`. It reads the reference from the row, so scoring never runs the
  solver. `make_reward_func("feasibility")` gives the feasibility-only reward.
- **Tools.** `environment_factory(max_checks=8)` gives TRL one `OpsToolEnv` per
  rollout. `reset(**row)` reads the row's `task`; `check(answer)` reports feasibility,
  violations and the objective (at most `max_checks` times); `submit(answer)` scores
  and ends the episode; `get_reward()` returns the submitted reward.
- **Script.** [`examples/python/trl_grpo.py`](../examples/python/trl_grpo.py) wraps
  both paths (`--tools` for the multi-turn one, `--cpu` for a CPU run).

CI tests the contract without TRL (`tests/test_trl_integration.py`). As a plumbing
check only, both paths of the script ran two optimizer steps on CPU under TRL 1.20.0
and torch 2.11.0 (the `train/` lock) with `trl-internal-testing/tiny-Qwen2ForCausalLM-2.5`,
a random-weight test model, so every reward was 0:

```bash
cd train && uv sync --extra cpu && cd ..
train/.venv/bin/python examples/python/trl_grpo.py --cpu \
    --model trl-internal-testing/tiny-Qwen2ForCausalLM-2.5 --families knapsack,jobshop \
    --n 4 --max-steps 2 --num-generations 2 --max-completion-length 32 [--tools]
```

## References

- Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y. K.,
  Wu, Y., & Guo, D. (2024). DeepSeekMath: Pushing the limits of mathematical reasoning
  in open language models. arXiv:2402.03300.
- Jiang, M., Grefenstette, E., & Rocktäschel, T. (2021). Prioritized level replay.
  ICML.
