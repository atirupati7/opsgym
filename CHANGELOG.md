# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- The LLM harness refuses to resume a run whose stored rows used a different template, model or decoding configuration, instead of mixing them into the new summary (#25).

- Interactive environments end the episode with reward 0 when a `submit` command has no `answer`, instead of raising `KeyError` (#20).
- The CLI reports missing files, malformed task JSON and invalid seeds without tracebacks (#17).

### Added

- Procedural operations-research tasks (scheduling, routing, packing, rostering,
  batching and repair) with exact, solver-checked verifiers, as Gymnasium
  environments (`OpsGym/*-v0`) and a CLI.
- Random, greedy and exact-solver baselines over 30 seeds, with a sealed test split
  and a dev benchmark path.
- The roles line: repair with stakes and escalation, with sealed results and a
  shuffled-notes control.
- Continual-learning streams (`OpsGym/Stream-<Name>-v0`) with retention metrics and
  a prioritised curriculum sampler.
- reasoning-gym dataset and verifiers taskset integrations, and an LLM baseline
  harness for any OpenAI-compatible chat endpoint.
- A GRPO training recipe for the roles line (TRL `GRPOTrainer`).
- `CLAIMS.md`, a ledger of every number in the README and docs.
- TRL integration for the base families: `opsgym.integrations.trl` gives training rows,
  a `GRPOTrainer` reward function scored by `opsgym.verify`, and a check/submit
  `environment_factory`, with `examples/python/trl_grpo.py` (#1).

### Fixed

- The README and CLAIMS.md no longer say CI is Linux-only; tests run on Linux, macOS and Windows (#23).

[Unreleased]: https://github.com/skelf-labs/opsgym/commits/main
