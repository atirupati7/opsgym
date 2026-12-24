"""Command-line interface: ``opsgym families | generate | verify | export``."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from . import DIFFICULTIES, FAMILIES, generate, get_family, verify
from .core import DEFAULT_TIME_LIMIT, Task
from .export import iter_rows, to_hf_dataset, write_jsonl
from .splits import SPLITS


def _families(_: argparse.Namespace) -> int:
    for name in FAMILIES:
        fam = get_family(name)
        print(f"{name:16s} {fam.sense}  {fam.objective_name:28s} {fam.title}")
    return 0


def _generate(a: argparse.Namespace) -> int:
    task = generate(a.family, a.seed, a.difficulty, solve=a.solve, time_limit=a.time_limit)
    if a.prompt:
        print(task.prompt)
    else:
        print(json.dumps(task.to_dict(), indent=2 if a.pretty else None))
    return 0


def _verify(a: argparse.Namespace) -> int:
    with open(a.task, encoding="utf-8") as f:
        task = Task.from_dict(json.load(f))
    if a.answer == "-":
        answer = sys.stdin.read()
    else:
        with open(a.answer, encoding="utf-8") as f:
            answer = f.read()
    score = verify(task, answer, reward_mode=a.reward_mode, time_limit=a.time_limit)
    print(json.dumps(score.to_dict(), indent=2))
    return 0


def _csv_names(value: str, choices, kind: str) -> List[str]:
    names = [name.strip() for name in value.split(",")]
    for name in names:
        if name not in choices:
            raise argparse.ArgumentTypeError(f"unknown {kind} {name!r}; choose from {', '.join(sorted(choices))}")
    return names


def _export(a: argparse.Namespace) -> int:
    fams = a.families
    diffs = a.difficulties
    rows = iter_rows(a.split, a.n, fams, diffs, a.offset, a.time_limit)
    if a.format == "jsonl":
        n = write_jsonl(rows, a.out)
        print(f"wrote {n} rows to {a.out}")
    else:
        ds = to_hf_dataset(rows)
        ds.save_to_disk(a.out)
        print(f"wrote {len(ds)} rows to {a.out} (datasets.load_from_disk)")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="opsgym", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("families", help="list the task families").set_defaults(fn=_families)

    g = sub.add_parser("generate", help="print one task as JSON (or its prompt)")
    g.add_argument("family", choices=FAMILIES)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--difficulty", choices=DIFFICULTIES, default="medium")
    g.add_argument("--solve", action="store_true", help="include the reference solution")
    g.add_argument("--prompt", action="store_true", help="print only the natural-language prompt")
    g.add_argument("--pretty", action="store_true")
    g.add_argument("--time-limit", type=float, default=DEFAULT_TIME_LIMIT)
    g.set_defaults(fn=_generate)

    v = sub.add_parser("verify", help="score an answer for a task JSON file")
    v.add_argument("task", help="task JSON (from `opsgym generate`)")
    v.add_argument("answer", help="answer text file, or - for stdin")
    v.add_argument("--reward-mode", default="linear", choices=("linear", "binary", "feasibility"))
    v.add_argument("--time-limit", type=float, default=DEFAULT_TIME_LIMIT)
    v.set_defaults(fn=_verify)

    e = sub.add_parser("export", help="export a split as JSONL or a Hugging Face dataset")
    e.add_argument("--split", choices=sorted(SPLITS), default="test")
    e.add_argument("--n", type=int, default=100, help="seeds per (family, difficulty)")
    e.add_argument("--offset", type=int, default=0)
    e.add_argument("--families", type=lambda value: _csv_names(value, FAMILIES, "family"), help="comma-separated (default: all)")
    e.add_argument(
        "--difficulties", type=lambda value: _csv_names(value, DIFFICULTIES, "difficulty"), help="comma-separated (default: all)"
    )
    e.add_argument("--format", choices=("jsonl", "hf"), default="jsonl")
    e.add_argument("--out", required=True)
    e.add_argument("--time-limit", type=float, default=DEFAULT_TIME_LIMIT)
    e.set_defaults(fn=_export)

    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"opsgym: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
