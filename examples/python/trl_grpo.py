"""GRPO on opsgym's base families with TRL, scored by opsgym.verify (experimental).

    pip install -e ".[hf]" trl
    python examples/python/trl_grpo.py --model Qwen/Qwen2.5-0.5B-Instruct --families jobshop,knapsack
    python examples/python/trl_grpo.py --tools ...   # multi-turn: check/submit tools
    python examples/python/trl_grpo.py --cpu --model trl-internal-testing/tiny-Qwen2ForCausalLM-2.5 \
        --n 4 --max-steps 2 --num-generations 2 --max-completion-length 32   # plumbing check

The reward is the verifier's: 0 if the answer is unreadable or infeasible, else
max(0, 1 - gap) against the exact optimum stored in each row. Training rows come
from the train split (seeds from 20,000); evaluate on the sealed test split with
``opsgym export --split test`` or ``python -m opsgym.baselines.llm``, never here.

This script is a starting point, not a tuned recipe: the defaults are sized for a
smoke run on a laptop. The roles-line recipe in ``train/`` is the tuned one.
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--families", default="jobshop,knapsack,cvrp")
    ap.add_argument("--difficulties", default="easy")
    ap.add_argument("--n", type=int, default=64, help="train seeds per (family, difficulty)")
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--max-completion-length", type=int, default=512)
    ap.add_argument("--tools", action="store_true", help="use the check/submit environment_factory")
    ap.add_argument("--cpu", action="store_true", help="train on CPU in float32 (smoke runs)")
    ap.add_argument("--output-dir", default="runs/trl_grpo")
    args = ap.parse_args()

    from trl import GRPOConfig, GRPOTrainer

    from opsgym.integrations.trl import environment_factory, grpo_dataset, reward_func

    ds = grpo_dataset(
        args.n,
        families=args.families.split(","),
        difficulties=args.difficulties.split(","),
    )
    config = GRPOConfig(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.num_generations,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        logging_steps=1,
        report_to="none",
        **({"use_cpu": True, "bf16": False} if args.cpu else {}),
    )
    extra = {"environment_factory": environment_factory()} if args.tools else {"reward_funcs": reward_func}
    trainer = GRPOTrainer(model=args.model, train_dataset=ds, args=config, **extra)
    trainer.train()
    trainer.save_model(args.output_dir + "/final")


if __name__ == "__main__":
    main()
