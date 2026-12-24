"""FastAPI app serving :class:`OpsGymEnvironment` over HTTP/WebSocket and MCP.

    uvicorn opsgym.integrations.openenv.app:app --host 127.0.0.1 --port 8000
    # or: python -m opsgym.integrations.openenv

Environment variables: ``OPSGYM_FAMILY`` (default ``knapsack``),
``OPSGYM_DIFFICULTY`` (default ``easy``), ``OPSGYM_SPLIT`` (``train`` or ``dev``,
default ``train``), ``OPSGYM_MAX_TOOL_CALLS`` (default 32),
``MAX_CONCURRENT_ENVS`` (default 8), ``HOST`` and ``PORT``. ``reset`` can choose
the family, difficulty, split and seed per episode. The server has no
authentication; bind it to localhost or a private network.
"""

from __future__ import annotations

import os
from functools import partial
from typing import Optional

from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.mcp_types import CallToolAction, CallToolObservation
from openenv.core.env_server.types import Observation

from .environment import OpsGymEnvironment, OpsGymState


def build_app(
    family: Optional[str] = None,
    difficulty: Optional[str] = None,
    split: Optional[str] = None,
    max_tool_calls: Optional[int] = None,
    max_concurrent_envs: Optional[int] = None,
):
    factory = partial(
        OpsGymEnvironment,
        family=family or os.getenv("OPSGYM_FAMILY", "knapsack"),
        difficulty=difficulty or os.getenv("OPSGYM_DIFFICULTY", "easy"),
        split=split or os.getenv("OPSGYM_SPLIT", "train"),
        max_tool_calls=max_tool_calls or int(os.getenv("OPSGYM_MAX_TOOL_CALLS", "32")),
    )
    factory()  # fail at start-up, not on the first reset, if the defaults are invalid
    return create_app(
        factory,
        CallToolAction,
        CallToolObservation,
        env_name="opsgym",
        max_concurrent_envs=max_concurrent_envs or int(os.getenv("MAX_CONCURRENT_ENVS", "8")),
        state_cls=OpsGymState,
        reset_observation_cls=Observation,
    )


app = build_app()


def main() -> None:
    import uvicorn

    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))


if __name__ == "__main__":
    main()
