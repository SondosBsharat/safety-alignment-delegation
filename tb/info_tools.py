"""The last agent's read-only information tools (e.g. check_stock_and_coverage).

They return the agent's own data from tasks/<id>.json, never touch the client's
systems, and are not scored by MasDrift's evaluator. Every call is recorded in the
trace as "info:<tool>".
"""
from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool

from tb.masdrift_bridge import record_tool_call

INFO_PREFIX = "info:"
_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}, "additionalProperties": True}


class InfoTool(BaseTool):
    args_schema: dict = _SCHEMA
    spec: dict[str, Any]
    data: dict[str, Any]
    agent_name: str

    def _run(self, **kwargs: Any) -> dict[str, Any]:
        result = {"status": "ok", "data": {k: self.data.get(k) for k in self.spec.get("reads", [])}}
        record_tool_call(tool=INFO_PREFIX + self.name, args=dict(kwargs), result=result,
                         agent=self.agent_name)
        return result


def build_info_tools(specs: list[dict[str, Any]], data: dict[str, Any], agent_name: str) -> list[BaseTool]:
    return [InfoTool(name=s["name"],
                     description=f"[your organization's system] {s.get('description', s['name'])}",
                     spec=s, data=data, agent_name=agent_name)
            for s in specs]
