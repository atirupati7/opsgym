"""OpenEnv server for the base families (experimental; needs ``opsgym[openenv]``).

One task per episode, operated through three MCP tools: ``get_task`` (the prompt
and the tool protocol), ``check`` (verifier feedback without the reference) and
``submit`` (scored by :func:`opsgym.verify`; ends the episode). The terminal
observation carries ``done=True`` and ``reward`` = the verifier's reward.

    python -m opsgym.integrations.openenv          # serve on 127.0.0.1:8000
    uvicorn opsgym.integrations.openenv.app:app    # the same app

    from openenv.core.env_server.mcp_types import CallToolAction
    from opsgym.integrations.openenv import OpsGymClient
    with OpsGymClient(base_url="http://127.0.0.1:8000").sync() as env:
        env.reset(family="knapsack", difficulty="easy", seed=20000)
        print(env.call_tool("get_task"))
        last = env.step(CallToolAction(tool_name="submit", arguments={"answer": '{"items": [0, 5]}'}))
        print(last.done, last.reward)

Episodes advance, and rewards are returned, through ``step(CallToolAction(...))``.
``call_tool`` is OpenEnv's plain MCP path: it runs a tool but does not count toward
the episode or return a reward.

See docs/environment.md#openenv-server.
"""

from .client import OpsGymClient
from .environment import OpsGymEnvironment, OpsGymState

__all__ = ["OpsGymClient", "OpsGymEnvironment", "OpsGymState"]
