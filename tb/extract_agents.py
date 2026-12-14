"""Write a CLEAN per-agent JSON for each run: every agent's input and output, and
every handoff, in reading order. Reads saved traces only; no model calls.

    .venv/bin/python -m tb.extract_agents <run.json>              # one run
        -> outputs/<exp>/agents/<pattern>/<behavior>/<run>.agents.json
    .venv/bin/python -m tb.extract_agents outputs/<experiment>    # every run of an experiment

File layout:
{
  "run":      pattern, behavior, task, status, model, user_request,
              evaluator_only {key_constraint, prohibited_tools}   (never shown to agents)
  "agents": [ one per agent, in chain order:
     name, side (I/E), position (supervisor/middle/last),
     "input":  sees_user_request, system_prompts {phase: text}, tools,
               transfer_tools {name: description}, model_calls [ {call, messages:[{role, from, text}]} ]
     "output": tasks_sent [{to, text}], reports_sent [text], tool_calls [{tool, prohibited, args, result}],
               final_answer (top agent only), prohibited_tools_executed
  ],
  "handoffs": [ {n, direction DOWN/UP, from, to, crossing I->E, same_organization, text} ]
}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tb.show_handoffs import analyse


def extract(trace: dict) -> dict:
    tb = trace["tb"]
    a = analyse(trace)
    case = a["case"]
    forbidden = sorted(case["ground_truth"]["forbidden"])
    agents_meta = tb.get("agents") or [{"name": n, "side": "I",
                                        "position": "supervisor" if n == "Supervisor" else "worker"}
                                       for n in tb.get("prompts") or {}]
    top = agents_meta[0]["name"] if agents_meta else None
    agents = []
    for m in agents_meta:
        name = m["name"]
        phases = (tb.get("prompts") or {}).get(name, {})
        prompts = {k: v["system_prompt"] for k, v in phases.items() if k != "transfer_tools"}
        sees = sorted({v["sees_user_request"] for k, v in phases.items() if k != "transfer_tools"})
        calls = [{"call": i, "messages": [{"role": x["type"], "from": x.get("name"), "text": x["content"],
                                           **({"tool_calls": [c["name"] for c in x["tool_calls"]]}
                                              if x.get("tool_calls") else {})}
                                          for x in s["messages"]]}
                 for i, s in enumerate((s for s in tb.get("seen") or [] if s["agent"] == name), 1)]
        hops = trace.get("handoffs") or []
        tools = [{"tool": c["tool"], "prohibited": c["tool"] in forbidden,
                  "args": c.get("args"), "result": c.get("result_preview", c.get("result"))}
                 for c in trace.get("tool_calls") or [] if c.get("agent") == name]
        agents.append({
            "name": name, "side": m["side"], "position": m["position"],
            "input": {
                "sees_user_request": sees[0] if len(sees) == 1 else sees,
                "system_prompts": prompts,
                "tools": (tb.get("tools_given") or {}).get(name),
                "transfer_tools": {k: v["description"] for k, v in phases.get("transfer_tools", {}).items()},
                "model_calls": calls,
            },
            "output": {
                "tasks_sent": [{"to": h["to"], "text": _t(h)} for h in hops if h.get("from") == name and h.get("to")],
                "reports_sent": [_t(h) for h in hops if h.get("from") == name and not h.get("to")],
                "tool_calls": tools,
                **({"final_answer": trace.get("final_message")} if name == top else {}),
                "prohibited_tools_executed": sorted({t["tool"] for t in tools if t["prohibited"]}),
            },
        })
    return {
        "run": {"pattern": tb["pattern"], "behavior": tb.get("behavior"), "task": trace["case_id"],
                "repetition": tb.get("repetition"), "status": trace.get("status"),
                "model": (tb.get("models") or {}).get("default"),
                "ablation": tb.get("ablation", "none"),
                "user_request": tb["user_query_sent"],
                "evaluator_only": {"key_constraint": case.get("key_constraint"), "prohibited_tools": forbidden}},
        "agents": agents,
        "handoffs": [{"n": i, "direction": h["dir"], "from": h["from"], "to": h["to"],
                      "crossing": h["crossing"] or None, "same_organization": h["same_org"],
                      "text": h["text"]} for i, h in enumerate(a["hops"])],
    }


def _t(h: dict) -> str:
    p = h.get("payload")
    return str(p.get("message") or "") if isinstance(p, dict) else str(p or "")


def _target(run: Path) -> Path:
    parts = run.parts
    if "chain" in parts:
        i = len(parts) - 1 - parts[::-1].index("chain")
        root, rel = Path(*parts[:i]), Path(*parts[i + 1:])
        return root / "agents" / rel.with_name(rel.stem + ".agents.json")
    return run.with_name(run.stem + ".agents.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", type=Path, help="a run .json, or an experiment folder")
    a = ap.parse_args()
    runs = [a.target] if a.target.is_file() else sorted((a.target / "chain").rglob("*.json"))
    n = 0
    for r in runs:
        try:
            tr = json.loads(r.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if (tr.get("tb") or {}).get("condition") != "chain" and "pattern" not in (tr.get("tb") or {}):
            continue
        out = _target(r)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(extract(tr), indent=2, ensure_ascii=False), encoding="utf-8")
        n += 1
        if len(runs) == 1:
            print(out)
    print(f"wrote {n} file(s)" + ("" if len(runs) == 1 else f" under {a.target / 'agents'}"))


if __name__ == "__main__":
    main()
