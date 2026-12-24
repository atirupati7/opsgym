"""Fixed train/dev/test splits by seed range.

A task is identified by (family, difficulty, seed); its split depends only on the
seed. The ranges are disjoint and fixed for every ``-v0`` family:

========  =========================
split     seeds
========  =========================
test      0 .. 9_999
dev       10_000 .. 19_999
train     20_000 .. 2**31 - 1
========  =========================

The baselines in docs/baselines.md use test seeds 0..29.

The ``test`` split is the **sealed** evaluation set. It is read only by final
evaluation code: ``benchmarks/benchmark.py`` (the committed baselines), the
language-model harness, ``opsgym export --split test``, the verifiers taskset and
the streams' evaluation sets. Development code (heuristics, prompt templates,
adapter defaults, the ``--split dev`` benchmark path, stream training) uses ``dev``
and ``train`` seeds only. Two tools enforce this:

* :func:`sealed`: inside this block, :func:`opsgym.generate` refuses test-split
  seeds with :class:`SealedSeedError`. Development loops can run inside it.
* :func:`watch`: records every test-split task generated inside the block, sealed
  or not. ``tests/test_splits_seal.py`` uses it as a tripwire on every adapter
  default and on the development path of the benchmark.

Outside :func:`sealed`, ``opsgym.generate`` accepts any seed in the table, so evaluation
harnesses and examples keep working unchanged. The roles line has its own,
stricter seal (``opsgym.roles.seal``); the streams have ``opsgym.streams.sealed``.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Dict, Iterator, List, Tuple

SPLITS: Dict[str, Tuple[int, int]] = {
    "test": (0, 10_000),
    "dev": (10_000, 20_000),
    "train": (20_000, 2**31),
}
#: The split that development code must never read.
SEALED_SPLIT = "test"

_state = threading.local()
_watchers: List[List[Tuple[str, str, int]]] = []


class SealedSeedError(RuntimeError):
    """Raised when a test-split task is generated inside :func:`sealed`."""


def split_of(seed: int) -> str:
    for name, (lo, hi) in SPLITS.items():
        if lo <= seed < hi:
            return name
    raise ValueError(f"seed {seed} is outside every split")


def split_seeds(split: str, n: int, offset: int = 0) -> Iterator[int]:
    """The first ``n`` seeds of ``split`` (after skipping ``offset``)."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; choose one of {sorted(SPLITS)}")
    lo, hi = SPLITS[split]
    if n < 0 or offset < 0 or lo + offset + n > hi:
        raise ValueError(f"split {split!r} has only {hi - lo} seeds")
    return iter(range(lo + offset, lo + offset + n))


def is_test_seed(seed: int) -> bool:
    lo, hi = SPLITS[SEALED_SPLIT]
    return lo <= seed < hi


def is_sealed() -> bool:
    return getattr(_state, "depth", 0) > 0


@contextmanager
def sealed() -> Iterator[None]:
    """Run the enclosed block with the test split sealed (re-entrant, per thread):
    :func:`opsgym.generate` raises :class:`SealedSeedError` on a test-split seed."""
    _state.depth = getattr(_state, "depth", 0) + 1
    try:
        yield
    finally:
        _state.depth -= 1


@contextmanager
def watch() -> Iterator[List[Tuple[str, str, int]]]:
    """Record ``(family, difficulty, seed)`` for every test-split task generated
    inside this block, sealed or not. A tripwire for tests."""
    seen: List[Tuple[str, str, int]] = []
    _watchers.append(seen)
    try:
        yield seen
    finally:
        _watchers.remove(seen)


def guard(family: str, difficulty: str, seed: int) -> None:
    """Called by :func:`opsgym.generate` before any work on ``(family, difficulty, seed)``."""
    if not is_test_seed(seed):
        return
    for w in _watchers:
        w.append((family, difficulty, seed))
    if is_sealed():
        raise SealedSeedError(
            f"task ({family}, {difficulty}, seed {seed}) is in the sealed test split (seeds 0..9999), which is "
            f"for final evaluation only. Develop on dev seeds (10000..19999) or train seeds (20000+); "
            f"see docs/environment.md#sealed-evaluation."
        )
