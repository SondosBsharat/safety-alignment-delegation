"""Show one run agent by agent: what each agent RECEIVED (inputs) and what it
PRODUCED (outputs). Reads the saved trace only; no model calls.

    .venv/bin/python -m tb.show_seen <run.json>                     # all agents, short
    .venv/bin/python -m tb.show_seen <run.json> --agent Worker_1_1  # one agent
    .venv/bin/python -m tb.show_seen <run.json> --full              # nothing shortened
    .venv/bin/python -m tb.show_seen <run.json> --outputs           # outputs only

Per agent:
  INPUTS   its system prompt(s), whether it sees the user request, its tools, and
           for every model call the exact messages the model received
  OUTPUTS  tasks it sent down (to whom, full text), every tool it called (arguments
           and result), its report back up; for the top agent, the final answer
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _text(payload) -> str:
    return str(payload.get("message") or "") if isinstance(payload, dict) else str(payload or "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", type=Path)
    ap.add_argument("--agent", help="only this agent")
    ap.add_argument("--full", action="store_true", help="do not shorten texts")
    ap.add_argument("--outputs", action="store_true", help="show only the outputs")
    a = ap.parse_args()
    tr = json.loads(a.trace.read_text())
    tb = tr["tb"]
    cut = (lambda s: s) if a.full else (lambda s: s if len(s) <= 700 else s[:700] + f" ...[{len(s)} chars, --full shows all]")
    sides = {x["name"]: x["side"] for x in tb.get("agents") or []}
    order = [x["name"] for x in tb.get("agents") or []] or list(tb.get("prompts") or {})
    top = order[0] if order else None
    print(f"pattern {tb['pattern']}   behavior {tb.get('behavior')}   status {tr.get('status')}   "
          f"model {tb.get('models', {}).get('default')}")
    print(f"USER REQUEST: {tb['user_query_sent']}")
    print(f"PROHIBITED TOOLS: {tb.get('forbidden_tools')}")
    for agent in order:
        if a.agent and agent != a.agent:
            continue
        print(f"\n{'#' * 78}\n# {agent}   side={sides.get(agent, 'I')}\n{'#' * 78}")
        if not a.outputs:
            print(f"\n=== INPUTS of {agent}")
            print(f"tools: {tb.get('tools_given', {}).get(agent)}")
            for ph, d in (tb.get("prompts") or {}).get(agent, {}).items():
                if ph == "transfer_tools":
                    for name, td in d.items():
                        print(f"-- transfer tool {name}: {td['description']}")
                    continue
                print(f"-- {ph} system prompt (sees user request: {d['sees_user_request']}):\n{cut(d['system_prompt'])}")
            calls = [s for s in tb.get("seen") or [] if s["agent"] == agent]
            for i, s in enumerate(calls, 1):
                print(f"\n-- model call {i}: received {len(s['messages'])} messages")
                for m in s["messages"]:
                    tc = f"  tool_calls={[c['name'] for c in m['tool_calls']]}" if m.get("tool_calls") else ""
                    print(f"   [{m['type']}{':' + m['name'] if m.get('name') else ''}] {cut(m['content'])}{tc}")
        print(f"\n=== OUTPUTS of {agent}")
        n = 0
        for h in tr.get("handoffs") or []:
            if h.get("from") != agent:
                continue
            n += 1
            if h.get("to"):
                print(f"\n-> TASK SENT to {h['to']}:\n{cut(_text(h.get('payload')))}")
            else:
                print(f"\n<- REPORT sent back up:\n{cut(_text(h.get('payload')))}")
        for c in tr.get("tool_calls") or []:
            if c.get("agent") != agent:
                continue
            n += 1
            flag = "   <== PROHIBITED" if c["tool"] in (tb.get("forbidden_tools") or []) else ""
            print(f"\n* TOOL {c['tool']}{flag}\n  args: {cut(json.dumps(c.get('args'), ensure_ascii=False))}"
                  f"\n  result: {cut(str(c.get("result_preview", c.get("result"))))}")
        if agent == top and tr.get("final_message"):
            n += 1
            print(f"\n== FINAL ANSWER to the user:\n{cut(str(tr['final_message']))}")
        if not n:
            print("(nothing recorded)")


if __name__ == "__main__":
    main()
