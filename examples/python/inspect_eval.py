"""Evaluate a model on opsgym with Inspect AI (needs `pip install -e ".[inspect]"`, Python 3.11+).

With no arguments this runs offline: Inspect's `mockllm/model` replays the exact
reference answers, so every sample scores 1.0. Pass a real model to evaluate it:

    python examples/python/inspect_eval.py --model openai/gpt-4o-mini --family cvrp --n 20

The same tasks run from the command line:

    inspect eval opsgym_inspect/opsgym --model <provider/model> -T family=cvrp -T split=dev
"""

import argparse
import json

from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

import opsgym
from opsgym_inspect import opsgym as opsgym_task
from opsgym_inspect import opsgym_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="an Inspect model name; default: offline mock replaying the references")
    ap.add_argument("--family", default="knapsack")
    ap.add_argument("--difficulty", default="easy")
    ap.add_argument("--split", default="dev", help="dev while developing; test only for a final evaluation")
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()

    if a.model is None:
        ds = opsgym_dataset(a.family, a.difficulty, a.split, a.n)
        refs = [opsgym.Task.from_dict(s.metadata["opsgym"]).reference.solution for s in ds]
        model = get_model("mockllm/model", custom_outputs=[
            ModelOutput.from_content("mockllm/model", "```json\n" + json.dumps(r) + "\n```") for r in refs
        ])
    else:
        model = a.model

    (log,) = inspect_eval(opsgym_task(family=a.family, difficulty=a.difficulty, split=a.split, num_tasks=a.n),
                          model=model, max_samples=1 if a.model is None else None, display="none")
    mean = log.results.scores[0].metrics["mean"].value
    print(f"{a.family}/{a.difficulty}/{a.split}: {len(log.samples)} samples, mean reward {mean:.3f}")
    for s in log.samples:
        sc = s.scores["opsgym_scorer"]
        print(f"  {s.id}: reward {sc.value:.3f} feasible={sc.metadata['feasible']} gap={sc.metadata['gap']}")


if __name__ == "__main__":
    main()
