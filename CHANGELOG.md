# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Export validates comma-separated family/difficulty names before writing and replaces JSONL files atomically, preserving existing output on failure or interruption (#16).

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

[Unreleased]: https://github.com/skelf-labs/opsgym/commits/main
