"""Export tasks as flat rows: JSONL files or a Hugging Face ``datasets.Dataset``.

Every row has the same columns whatever the family, so a file can mix families
(nested data are JSON strings):

``id, family, version, difficulty, seed, split, sense, objective_name, prompt,
instance, params, answer, reference_objective, reference_proven_optimal,
reference_solver``

``answer`` is one optimal (or best-found) solution as a JSON string. Scoring never
compares against it, only against ``reference_objective``; use
:func:`row_to_task` and :func:`opsgym.verify` to score a model answer.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Union

from .api import generate
from .core import DEFAULT_TIME_LIMIT, DIFFICULTIES, Reference, Task
from .families import FAMILIES
from .splits import split_of, split_seeds

COLUMNS = (
    "id", "family", "version", "difficulty", "seed", "split", "sense", "objective_name", "prompt",
    "instance", "params", "answer", "reference_objective", "reference_proven_optimal", "reference_solver",
)


def task_to_row(task: Task, time_limit: float = DEFAULT_TIME_LIMIT) -> Dict[str, Any]:
    ref = task.solve(time_limit)
    return {
        "id": task.id,
        "family": task.family,
        "version": task.version,
        "difficulty": task.difficulty,
        "seed": task.seed,
        "split": split_of(task.seed),
        "sense": task.sense,
        "objective_name": task.objective_name,
        "prompt": task.prompt,
        "instance": json.dumps(task.instance, separators=(",", ":")),
        "params": json.dumps(task.params, separators=(",", ":"), sort_keys=True),
        "answer": json.dumps(ref.solution, separators=(",", ":")),
        "reference_objective": ref.objective,
        "reference_proven_optimal": ref.proven_optimal,
        "reference_solver": ref.solver,
    }


def row_to_task(row: Dict[str, Any]) -> Task:
    """Rebuild a :class:`Task` (with its reference) from an exported row."""
    load = lambda v: json.loads(v) if isinstance(v, str) else v  # noqa: E731
    task = Task(
        family=row["family"],
        version=int(row["version"]),
        difficulty=row["difficulty"],
        seed=int(row["seed"]),
        params=load(row["params"]),
        instance=load(row["instance"]),
        prompt=row["prompt"],
        sense=row["sense"],
        objective_name=row["objective_name"],
        custom="+custom-" in row["id"],
    )
    task.reference = Reference(
        objective=int(row["reference_objective"]),
        solution=load(row["answer"]),
        proven_optimal=bool(row["reference_proven_optimal"]),
        solver=row["reference_solver"],
    )
    return task


def iter_rows(
    split: str,
    n: int,
    families: Optional[Sequence[str]] = None,
    difficulties: Optional[Sequence[str]] = None,
    offset: int = 0,
    time_limit: float = DEFAULT_TIME_LIMIT,
) -> Iterator[Dict[str, Any]]:
    """Rows for the first ``n`` seeds of ``split`` for every (family, difficulty)."""
    fams = list(families or FAMILIES)
    diffs = list(difficulties or DIFFICULTIES)
    for fam in fams:
        for diff in diffs:
            for seed in split_seeds(split, n, offset):
                yield task_to_row(generate(fam, seed, diff), time_limit)


def write_jsonl(rows: Iterable[Dict[str, Any]], path: Union[str, Path]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    # A private directory lets normal file creation apply umask without changing it.
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".opsgym-export-") as directory:
        temporary = Path(directory) / "output.jsonl"
        with temporary.open("x", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")
                count += 1
        try:
            shutil.copymode(path, temporary)
        except FileNotFoundError:
            pass  # A new export keeps the mode assigned at creation.
        temporary.replace(path)
        return count


def read_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_hf_dataset(rows: Iterable[Dict[str, Any]]):
    """A ``datasets.Dataset`` with the columns in :data:`COLUMNS` (needs the ``hf`` extra)."""
    try:
        import datasets
    except ImportError as e:  # pragma: no cover
        raise ImportError("to_hf_dataset needs the `datasets` package: pip install 'opsgym[hf]'") from e
    rows = list(rows)
    return datasets.Dataset.from_dict({c: [r[c] for r in rows] for c in COLUMNS})
