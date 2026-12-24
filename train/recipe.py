"""The torch-free half of the GRPO recipe (docs/training.md).

Everything here runs without torch or TRL, so the seal tests in CI can import it:

* :func:`load_config` reads a recipe config (TOML) and fills defaults.
* :func:`check_training_cells` refuses any training task that is sealed: the roles
  test split (seeds 0..9,999), the ``heldout`` settings, anything outside the
  public settings, and any seed outside the train split. It does not depend on
  the unseal switch: a sealed seed is refused even inside an evaluation harness.
* :func:`build_pool` generates the training tasks (train seeds only) and solves
  their references, in parallel, with an optional on-disk cache.
* :func:`build_rows` turns the pool into trainer rows: a conversational
  ``prompt`` (the same ``direct-v0`` template as the language-model floor) and a
  ``task_key`` column.
* :class:`RolesReward` is the TRL reward function: the roles verifier's reward,
  unchanged (docs/roles.md#reward), plus outcome counters.
* :class:`DomainRepeatSampler` yields dataset indices in the order TRL's
  ``RepeatSampler`` would (each prompt ``num_generations`` times, each generation
  batch ``repeat_count`` times), but picks every prompt through an opsgym
  domain sampler: :class:`~opsgym.streams.sampler.UniformSampler` (arm a) or the
  band-prioritised :class:`~opsgym.streams.sampler.PrioritizedSampler` (arm b).
  A domain is one (family, setting) cell; rewards are fed back to it.

Training never reads the sealed evaluation sets; ``eval_checkpoint.py`` is the
only file under ``train/`` that may, and ``tests/test_train_seal.py`` enforces both.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import opsgym
from opsgym import roles
from opsgym.baselines.llm import TEMPLATES, build_messages
from opsgym.roles import seal as roles_seal
from opsgym.streams.sampler import PrioritizedConfig, PrioritizedSampler, UniformSampler

try:  # Python 3.11+
    import tomllib as _toml
except ImportError:  # pragma: no cover - Python < 3.11 only
    import tomli as _toml  # type: ignore[no-redef]

HERE = Path(__file__).resolve().parent
#: The only split training may draw from. Dev seeds are for checkpoint selection
#: (``eval_checkpoint.py --split dev``); test seeds are sealed.
TRAIN_SPLIT = "train"
#: Settings training may use: the public settings of the roles line.
TRAINABLE_SETTINGS = tuple(s for s in roles.PUBLIC_SETTINGS if s not in roles_seal.SEALED_SETTINGS)
ARMS = {"uniform": UniformSampler, "prioritized": PrioritizedSampler}

DEFAULTS: Dict[str, Dict[str, Any]] = {
    "run": {"seed": 0, "output_dir": "runs/{name}-{arm}"},
    "model": {"dtype": "auto"},
    "lora": {"enabled": False, "r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear"},
    "data": {"families": ["jobshop", "roster"], "settings": ["easy", "medium"], "split": TRAIN_SPLIT,
             "seed_offset": 0, "pool_per_cell": 1000, "template": "direct-v0", "time_limit": 60.0, "jobs": 0},
    "sampler": {"arm": "uniform"},
    "grpo": {},
    "eval": {},
}


# --------------------------------------------------------------------------- provenance
def git_commit() -> str:
    """The checkout's short commit, with ``+dirty`` if tracked files differ from it."""
    import subprocess

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()

    try:
        sha = git("rev-parse", "--short", "HEAD")
        return sha + ("+dirty" if git("status", "--porcelain", "--untracked-files=no") else "")
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------- config
def load_config(path: os.PathLike, arm: Optional[str] = None) -> Dict[str, Any]:
    """Read a recipe config and fill the defaults. ``arm`` overrides ``[sampler] arm``."""
    with open(path, "rb") as f:
        raw = _toml.load(f)
    cfg: Dict[str, Any] = {}
    for section, default in DEFAULTS.items():
        cfg[section] = {**default, **raw.get(section, {})}
    for section in raw:
        if section not in cfg:
            raise ValueError(f"unknown config section [{section}] in {path}")
    if arm is not None:
        cfg["sampler"]["arm"] = arm
    if cfg["sampler"]["arm"] not in ARMS:
        raise ValueError(f"[sampler] arm must be one of {sorted(ARMS)}")
    for key in ("name",):
        if key not in cfg["run"]:
            raise ValueError(f"[run] {key} is required")
    for key in ("id", "revision"):
        if not cfg["model"].get(key):
            raise ValueError(f"[model] {key} is required (pin the Hugging Face revision)")
    if cfg["data"]["template"] not in TEMPLATES:
        raise ValueError(f"[data] template must be one of {sorted(TEMPLATES)}")
    cfg["run"]["output_dir"] = cfg["run"]["output_dir"].format(name=cfg["run"]["name"], arm=cfg["sampler"]["arm"])
    cfg["_path"] = str(path)
    return cfg


def config_sha256(path: os.PathLike) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def prioritized_config(cfg: Dict[str, Any]) -> PrioritizedConfig:
    names = {f.name for f in fields(PrioritizedConfig)}
    kw = {k: v for k, v in cfg["sampler"].items() if k in names}
    return PrioritizedConfig(**kw)


# --------------------------------------------------------------------------- the seal
def training_cells(cfg: Dict[str, Any]) -> List[Tuple[str, str, int]]:
    """Every (family, setting, seed) the config trains on, after the seal check."""
    d = cfg["data"]
    seeds = list(roles.split_seeds(d["split"], int(d["pool_per_cell"]), int(d["seed_offset"]))) \
        if d["split"] in roles_seal.SPLITS else []
    cells = [(f, s, seed) for f in d["families"] for s in d["settings"] for seed in seeds]
    check_training_cells(cells, split=d["split"])
    return cells


def check_training_cells(cells: Sequence[Tuple[str, str, int]], split: str = TRAIN_SPLIT) -> None:
    """Raise ``ValueError`` unless every cell is a public setting on a train seed."""
    if split != TRAIN_SPLIT:
        raise ValueError(f"training draws from the {TRAIN_SPLIT!r} split only, not {split!r} "
                         f"(dev seeds are for selection, test seeds are sealed)")
    for family, setting, seed in cells:
        if family not in roles.ROLE_FAMILIES:
            raise ValueError(f"unknown roles family {family!r}")
        if setting not in TRAINABLE_SETTINGS:
            raise ValueError(f"setting {setting!r} is not trainable; training uses {TRAINABLE_SETTINGS} only")
        if not isinstance(seed, int) or seed < 0:
            raise ValueError(f"bad seed {seed!r}")
        if roles_seal.is_sealed(seed, setting) or roles_seal.split_of(seed) != TRAIN_SPLIT \
                or opsgym.splits.split_of(seed) != TRAIN_SPLIT:
            raise ValueError(f"({family}, {setting}, seed {seed}) is not a training task: training uses train "
                             f"seeds ({roles_seal.SPLITS[TRAIN_SPLIT][0]}+) only")


# --------------------------------------------------------------------------- the pool
def domain_of(family: str, setting: str) -> str:
    return f"roles_{family}:{setting}"


def task_key(family: str, setting: str, seed: int) -> str:
    return f"{family}|{setting}|{seed}"


def _make(args: Tuple[str, str, int, float]) -> Dict[str, Any]:
    family, setting, seed, time_limit = args
    check_training_cells([(family, setting, seed)])
    with opsgym.splits.sealed():
        task = roles.generate(family, seed, setting)
        task.solve(time_limit)
    return task.to_dict()


def build_pool(cfg: Dict[str, Any], cache: Optional[os.PathLike] = None, log: Callable[[str], None] = print
               ) -> Dict[str, roles.RoleTask]:
    """Generate (or load from ``cache``) every training task, keyed by :func:`task_key`."""
    cells = training_cells(cfg)
    d = cfg["data"]
    pool: Dict[str, roles.RoleTask] = {}
    cache_path = Path(cache) if cache else None
    if cache_path and cache_path.exists():
        for line in cache_path.read_text().splitlines():
            t = roles.RoleTask.from_dict(json.loads(line))
            pool[task_key(t.family, t.setting, t.seed)] = t
    todo = [c for c in cells if task_key(*c) not in pool]
    if todo:
        log(f"generating {len(todo)} training tasks ({len(pool)} cached)")
        jobs = int(d["jobs"]) or max(1, (os.cpu_count() or 2) - 1)
        args = [(f, s, seed, float(d["time_limit"])) for f, s, seed in todo]
        if jobs == 1:
            dicts = [_make(a) for a in args]
        else:
            with ProcessPoolExecutor(jobs) as ex:
                dicts = list(ex.map(_make, args, chunksize=4))
        for dd in dicts:
            t = roles.RoleTask.from_dict(dd)
            pool[task_key(t.family, t.setting, t.seed)] = t
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("w") as f:
                for c in cells:
                    f.write(json.dumps(pool[task_key(*c)].to_dict()) + "\n")
    wanted = {task_key(*c) for c in cells}
    pool = {k: v for k, v in pool.items() if k in wanted}
    check_training_cells([(t.family, t.setting, t.seed) for t in pool.values()])
    return pool


def build_rows(pool: Dict[str, roles.RoleTask], template: str) -> List[Dict[str, Any]]:
    """Trainer rows in a fixed order (by family, setting, seed)."""
    rows = []
    for key in sorted(pool, key=lambda k: (k.split("|")[0], k.split("|")[1], int(k.split("|")[2]))):
        t = pool[key]
        rows.append({"prompt": build_messages(t, template), "task_key": key, "domain": domain_of(t.family, t.setting),
                     "must_escalate": int(t.must_escalate)})
    return rows


def pool_sha256(pool: Dict[str, roles.RoleTask]) -> str:
    """One hash over every training task's world (instance and hidden commitments)."""
    h = hashlib.sha256()
    for key in sorted(pool):
        h.update(f"{key}={roles.instance_sha256(pool[key])}\n".encode())
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------- reward
def completion_text(c: Any) -> str:
    """The assistant text of a TRL completion (plain or conversational)."""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        for m in reversed(c):
            if isinstance(m, dict) and m.get("role") == "assistant":
                content = m.get("content", "")
                return content if isinstance(content, str) else json.dumps(content)
        return ""
    if isinstance(c, dict):
        return str(c.get("content", ""))
    return str(c)


class RolesReward:
    """TRL reward function: ``opsgym.roles.verify(task, completion).reward``, unchanged.

    The scalar is the roles reward (docs/roles.md#reward): a valid repair earns
    0.5 + 0.5 x minimal change, a correct escalation 1, an unnecessary escalation
    0.25, a rule-breaking or unreadable answer 0, a silent commitment break -1.
    The sub-scores (feasibility, commitments kept, minimal change, escalation
    correctness) enter only through that outcome table; the cited conflict and the
    free-text reason are not rewarded. No shaping term is added.

    ``feedback(domain, reward)`` is called for every completion (the domain
    sampler learns from it). A verifier exception is counted as outcome ``error``
    with reward 0 and logged; it is never silent.
    """

    __name__ = "roles_verifier"

    def __init__(self, pool: Dict[str, roles.RoleTask], time_limit: float = 60.0,
                 feedback: Optional[Callable[[str, float], None]] = None) -> None:
        self.pool = pool
        self.time_limit = time_limit
        self.feedback = feedback
        self.counts: Dict[str, int] = {}
        self.calls = 0

    def __call__(self, prompts: Optional[List[Any]] = None, completions: Optional[List[Any]] = None,
                 task_key: Optional[List[str]] = None, **kwargs: Any) -> List[float]:
        completions = completions or []
        task_key = task_key or []
        if len(task_key) != len(completions):
            raise ValueError("the reward function needs one task_key per completion")
        log_metric = kwargs.get("log_metric")
        out: List[float] = []
        step: Dict[str, int] = {}
        for c, key in zip(completions, task_key):
            task = self.pool[key]
            try:
                s = roles.verify(task, completion_text(c), time_limit=self.time_limit)
                outcome, reward = s.outcome, float(s.reward)
            except Exception as e:  # noqa: BLE001 - counted and reported, never silent
                print(f"[roles_verifier] verifier error on {key}: {type(e).__name__}: {e}", file=sys.stderr)
                outcome, reward = "error", 0.0
            step[outcome] = step.get(outcome, 0) + 1
            self.counts[outcome] = self.counts.get(outcome, 0) + 1
            if self.feedback is not None:
                self.feedback(domain_of(task.family, task.setting), reward)
            out.append(reward)
        self.calls += 1
        if callable(log_metric) and completions:
            for o in tuple(roles.OUTCOMES) + ("error",):
                log_metric(f"outcome/{o}", step.get(o, 0) / len(completions))
        return out


# --------------------------------------------------------------------------- sampler
class DomainRepeatSampler:
    """Dataset indices in TRL ``RepeatSampler`` order, with prompts chosen by an
    opsgym domain sampler (one domain per (family, setting) cell).

    Each generation batch holds ``batch_size`` prompts. For each prompt the domain
    sampler picks a domain, and the domain's next task is taken from a seeded
    permutation of its pool (a fresh permutation each time the pool is used up).
    Each index is yielded ``mini_repeat_count`` times (the GRPO group) and each
    batch ``repeat_count`` times, exactly as ``RepeatSampler`` does. One pass has
    ``len(rows) // batch_size`` batches, as in ``RepeatSampler``.

    The prioritised arm reads rewards fed back through :meth:`update`. The data
    loader may draw up to one generation batch ahead, so the feedback lags by at
    most that much. Single process only: every process would need the same
    feedback, which this sampler does not gather.
    """

    def __init__(self, rows: Sequence[Dict[str, Any]], arm: str, mini_repeat_count: int, batch_size: int = 1,
                 repeat_count: int = 1, seed: int = 0, config: Optional[PrioritizedConfig] = None) -> None:
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {sorted(ARMS)}")
        self.arm = arm
        self.num_samples = len(rows)
        self.mini_repeat_count, self.batch_size, self.repeat_count = mini_repeat_count, batch_size, repeat_count
        self.by_domain: Dict[str, List[int]] = {}
        for i, r in enumerate(rows):
            self.by_domain.setdefault(r["domain"], []).append(i)
        self.seed = seed
        self.sampler = (PrioritizedSampler(seed, config) if arm == "prioritized" else UniformSampler(seed))
        for name in sorted(self.by_domain):
            self.sampler.add_domain(name, self._source(name))

    def _source(self, name: str) -> Callable[[int], int]:
        idx = self.by_domain[name]
        perms: Dict[int, List[int]] = {}

        def source(n: int) -> int:
            cycle = n // len(idx)
            if cycle not in perms:
                perms.clear()
                p = list(idx)
                random.Random(f"opsgym-train-pool/{self.seed}/{name}/{cycle}").shuffle(p)
                perms[cycle] = p
            return perms[cycle][n % len(idx)]

        return source

    def __iter__(self) -> Iterator[int]:
        for _ in range(self.num_samples // self.batch_size):
            chunk = [next(self.sampler) for _ in range(self.batch_size)]
            for _ in range(self.repeat_count):
                for index in chunk:
                    for _ in range(self.mini_repeat_count):
                        yield index

    def __len__(self) -> int:
        return (self.num_samples // self.batch_size) * self.batch_size * self.mini_repeat_count * self.repeat_count

    def update(self, domain: str, reward: float) -> None:
        self.sampler.update(domain, reward)

    def probabilities(self) -> Dict[str, float]:
        return self.sampler.probabilities()

    def drawn(self) -> Dict[str, int]:
        """Prompts drawn per domain so far."""
        return {name: st.draws for name, st in self.sampler.stats.items()}
