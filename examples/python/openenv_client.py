"""A scripted agent for the opsgym OpenEnv server (no model involved).

    pip install -e ".[openenv]"
    python -m opsgym.integrations.openenv &        # serves on 127.0.0.1:8000
    python examples/python/openenv_client.py [--url http://127.0.0.1:8000]

It plays one dev-split task per family with the family's greedy heuristic: reads the
task, checks the answer, submits it, and prints the reward the server returned next
to the reward `opsgym.verify` gives the same answer locally. A model-driven agent
replaces the heuristic with the model's answer.
"""

import argparse
import json

from openenv.core.env_server.mcp_types import CallToolAction

import opsgym
from opsgym.integrations.openenv import OpsGymClient


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--difficulty", default="easy", choices=opsgym.DIFFICULTIES)
    args = ap.parse_args()
    with OpsGymClient(base_url=args.url).sync() as env:
        print("tools:", [t.name for t in env.list_tools()])
        for i, family in enumerate(opsgym.FAMILIES):
            seed = 10_000 + i  # dev split; the test split (0..9,999) is refused
            env.reset(family=family, difficulty=args.difficulty, seed=seed)
            prompt = env.call_tool("get_task")
            task = opsgym.generate(family, seed, args.difficulty)
            answer = json.dumps(opsgym.get_family(family).heuristic(task.instance))
            # step(CallToolAction(...)) is the training path: it counts toward the episode
            # and returns done/reward. call_tool() is OpenEnv's plain MCP path (no reward).
            env.step(CallToolAction(tool_name="check", arguments={"answer": answer}))
            last = env.step(CallToolAction(tool_name="submit", arguments={"answer": answer}))
            assert last.done
            result = env.state().result
            local = opsgym.verify(task, answer).reward
            print(f"{family:16s} prompt {len(prompt):5d} chars | feasible {result['score']['feasible']!s:5s} | "
                  f"server reward {result['reward']:.4f} | local verify {local:.4f}")


if __name__ == "__main__":
    main()
