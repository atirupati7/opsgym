# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- `opsgym.verify` rejects an unknown `reward_mode` even when the answer does not parse (#21).
- Export validates comma-separated family/difficulty names before writing and replaces JSONL files atomically, preserving existing output on failure or interruption (#16).

## [0.1.0] - 2026-12-24

First release.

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

### Changed

- CI runs the tests on macOS and Windows as well as Linux, including the golden
  task hashes and committed baseline rows
  ([#7](https://github.com/skelf-labs/opsgym/pull/7), thanks @RishiGoswami-code).
- Updated the pinned development and CI dependencies
  ([#14](https://github.com/skelf-labs/opsgym/pull/14)).
- `.github/workflows/release.yml`: a tag push builds, checks and creates the GitHub
  Release but no longer uploads to PyPI; publishing to PyPI is a manual
  `workflow_dispatch` run on the release tag, once the owner approves
  (see `RELEASING.md`).

### Fixed

- Interactive environments end the episode with reward 0 when a `submit` command has
  no `answer`, instead of raising `KeyError` (#20;
  [#43](https://github.com/skelf-labs/opsgym/pull/43), thanks @atirupati7).
- The CLI reports missing files, malformed task JSON and invalid seeds without
  tracebacks (#17; [#18](https://github.com/skelf-labs/opsgym/pull/18), thanks @atirupati7).
- The README and CLAIMS.md no longer say CI is Linux-only; tests run on Linux, macOS
  and Windows (#23).

[Unreleased]: https://github.com/skelf-labs/opsgym/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/skelf-labs/opsgym/releases/tag/v0.1.0
