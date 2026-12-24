"""Typed OpenEnv client for the opsgym server."""

from __future__ import annotations

from typing import Any, Dict

from openenv.core.mcp_client import MCPToolClient

from .environment import OpsGymState


class OpsGymClient(MCPToolClient):
    """``MCPToolClient`` whose ``state()`` returns the full :class:`OpsGymState`."""

    def _parse_state(self, payload: Dict[str, Any]) -> OpsGymState:
        return OpsGymState(**payload)
