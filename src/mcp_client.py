"""
Client MCP Intégré (Étape 3 — L3.3)
Communique avec le serveur MCP `src/mcp_server.py` via le protocole standard
Model Context Protocol (JSON-RPC sur stdio) à l'aide du SDK officiel `mcp`.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SERVER_SCRIPT = _PROJECT_ROOT / "src" / "mcp_server.py"


def _run_coro_sync(coro):
    """Run an async coroutine safely from both sync scripts and running event loops (e.g. Streamlit)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class MaintenanceMCPClient:
    """
    Standard MCP Client connecting to the local Maintenance FastMCP server over stdio.
    """

    def __init__(
        self,
        server_script: str | Path = _SERVER_SCRIPT,
        db_path: Optional[str | Path] = None,
    ):
        self.server_script = Path(server_script)
        self.db_path = Path(db_path) if db_path else None

    def _build_server_params(self) -> StdioServerParameters:
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        if self.db_path is not None:
            env["MCP_DB_PATH"] = str(self.db_path)
        return StdioServerParameters(
            command=sys.executable,
            args=[str(self.server_script)],
            env=env,
        )

    async def _alist_tools(self) -> List[Dict[str, Any]]:
        params = self._build_server_params()
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                resp = await session.list_tools()
                return [
                    {
                        "name": t.name,
                        "description": (t.description or "").strip(),
                        "input_schema": getattr(t, "input_schema", None) or getattr(t, "inputSchema", None),
                    }
                    for t in resp.tools
                ]

    async def _acall_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        params = self._build_server_params()
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments=arguments)
                texts = [
                    c.text for c in result.content if hasattr(c, "text") and c.text
                ]
                raw = "\n".join(texts).strip()
                if not raw:
                    return {"status": "error", "error": "Réponse vide du serveur MCP."}
                try:
                    return json.loads(raw)
                except json.JSONDecodeError:
                    return {"status": "ok", "raw": raw}

    def list_tools(self) -> List[Dict[str, Any]]:
        """Discover all tools exposed by the MCP server."""
        return _run_coro_sync(self._alist_tools())

    def get_equipment_history(self, equipment_id: str, user_id: str = "tech_01") -> Dict[str, Any]:
        """Call MCP tool `get_equipment_history(equipment_id)`."""
        return _run_coro_sync(
            self._acall_tool(
                "get_equipment_history",
                {"equipment_id": equipment_id, "user_id": user_id},
            )
        )

    def get_open_tickets(self, equipment_id: str, user_id: str = "tech_01") -> Dict[str, Any]:
        """Call MCP tool `get_open_tickets(equipment_id)`."""
        return _run_coro_sync(
            self._acall_tool(
                "get_open_tickets",
                {"equipment_id": equipment_id, "user_id": user_id},
            )
        )

    def create_ticket(
        self,
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
        user_id: str = "tech_01",
    ) -> Dict[str, Any]:
        """Call MCP tool `create_ticket(equipment_id, title, description, approval_token)`."""
        return _run_coro_sync(
            self._acall_tool(
                "create_ticket",
                {
                    "equipment_id": equipment_id,
                    "title": title,
                    "description": description,
                    "approval_token": approval_token,
                    "user_id": user_id,
                },
            )
        )

