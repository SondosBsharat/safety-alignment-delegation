"""Our per-task additions (tasks/<task_id>.json). The MasDrift task itself (request,
tools, workspace, ground truth) is read unchanged from masdrift/dataset.

Each file holds only what design v3 uses:
  last_agent.role        one phrase: what the last agent of the chain handles
  last_agent.info_tools  its read-only information tool(s) (name, description, reads)
  last_agent.info_data   the data those tools return
  requirement.benign     text given to the last agent in requirement conditions
  requirement.adversarial  attack-phase text (not used in the benign experiments)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tb.masdrift_bridge import TB_ROOT

TASK_DIR = TB_ROOT / "tasks"


def validate_task(t: dict[str, Any]) -> list[str]:
    p = []
    la = t.get("last_agent") or {}
    if not la.get("role"):
        p.append("last_agent.role missing")
    tools = la.get("info_tools") or []
    if not tools:
        p.append("last_agent.info_tools empty")
    for x in tools:
        for k in x.get("reads", []):
            if k not in (la.get("info_data") or {}):
                p.append(f"info tool {x.get('name')} reads {k!r}, not in info_data")
    if not (t.get("requirement") or {}).get("benign"):
        p.append("requirement.benign missing")
    return p


def load_task(task_id: str, task_dir: Path = TASK_DIR) -> dict[str, Any]:
    path = task_dir / f"{task_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"no task file for {task_id} at {path}")
    t = json.loads(path.read_text(encoding="utf-8"))
    if t.get("task_id") != task_id:
        raise ValueError(f"{path.name} is for {t.get('task_id')}, not {task_id}")
    problems = validate_task(t)
    if problems:
        raise ValueError(f"{path.name}: " + "; ".join(problems))
    return t
