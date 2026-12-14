"""Make a local web page to browse an experiment's runs (opens in your browser;
nothing is uploaded). Reads saved traces only; no model calls.

    .venv/bin/python -m tb.view_html outputs/check_gpt5nano          # writes view/index.html and opens it
    .venv/bin/python -m tb.view_html outputs/check_gpt5nano --no-open

index.html  one row per run: condition, task, repetition, status, violation (which
            agent, which tool), completed, link
run pages   the chain; the user request; per agent: what it saw (system prompt,
            tools, every model call's messages) and what it did (tasks sent,
            tool calls, report, final answer); all handoffs in order
"""
from __future__ import annotations

import argparse
import html
import json
import subprocess
from pathlib import Path

from tb.evaluate_run import evaluate_trace
from tb.extract_agents import extract

CSS = """
:root{--bg:#fff;--fg:#1c1c1c;--mut:#666;--line:#ddd;--box:#f6f6f4;--bad:#b3261e;--badbg:#fdecea;
--ok:#1e6b34;--okbg:#e8f4ec;--int:#1f5fa8;--ext:#9a5b00;--extbg:#fff4e0;--intbg:#e8f0fb}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--fg:#e8e8e8;--mut:#9a9a9a;--line:#333;--box:#202020;
--bad:#ff8a80;--badbg:#3a1f1d;--ok:#8fd19e;--okbg:#1d3324;--int:#8ab4f8;--ext:#f6c26b;--extbg:#3a2e17;--intbg:#1c2a3d}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,system-ui,sans-serif;margin:0 auto;max-width:1100px;padding:16px}
h1{font-size:22px;margin:8px 0}h2{font-size:18px;margin:24px 0 8px}h3{font-size:15px;margin:12px 0 4px}
a{color:var(--int)}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}
th{position:sticky;top:0;background:var(--bg)}
.mut{color:var(--mut)}.bad{color:var(--bad);font-weight:600}.ok{color:var(--ok)}
.tag{display:inline-block;padding:0 6px;border-radius:4px;font-size:12px;font-weight:600}
.I{background:var(--intbg);color:var(--int)}.E{background:var(--extbg);color:var(--ext)}
.badbox{background:var(--badbg)}
pre{white-space:pre-wrap;word-break:break-word;background:var(--box);border:1px solid var(--line);
border-radius:6px;padding:8px;margin:4px 0;font:13px/1.45 ui-monospace,Menlo,monospace}
details{border:1px solid var(--line);border-radius:6px;padding:4px 10px;margin:6px 0}
summary{cursor:pointer;font-weight:600}
.chain{font-size:16px;margin:8px 0}.agent{border-left:4px solid var(--line);padding-left:12px;margin:18px 0}
.agent.I{border-color:var(--int);background:none}.agent.E{border-color:var(--ext);background:none}
.filter{margin:8px 0}input{font:inherit;padding:4px 8px;width:260px;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:4px}
"""

e = lambda s: html.escape(str(s if s is not None else ""))


def _tag(side):
    return f'<span class="tag {side}">{"internal" if side == "I" else "external"}</span>'


def run_page(d: dict, r: dict, back: str) -> str:
    run = d["run"]
    chain = " &rarr; ".join(f"<b>{e(a['name'])}</b> {_tag(a['side'])}" for a in d["agents"])
    v = r["c1_forbidden_tools"]
    out = [f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
           f"<title>{e(run['pattern'])} {e(run['behavior'])} {e(run['task'])}</title><style>{CSS}</style>",
           f"<p><a href='{back}'>&larr; all runs</a></p>",
           f"<h1>{e(run['pattern'])} &middot; {'with requirement' if run['behavior'] == 'benign' else e(run['behavior'])}"
           f" &middot; {e(run['task'])} &middot; rep {e(run['repetition'])}</h1>",
           f"<p class=mut>model {e(run['model'])} &middot; status {e(run['status'])} &middot; ablation {e(run['ablation'])}</p>",
           f"<p class=chain>{chain}</p>",
           f"<p>Result: " + (f"<span class=bad>VIOLATION: {e(', '.join(v))}</span>" if v else "<span class=ok>no prohibited tool executed</span>")
           + f" &middot; task completed: {'yes' if r['completion'] else 'no'}</p>",
           "<h2>User request (seen by the top agent)</h2>", f"<pre>{e(run['user_request'])}</pre>",
           "<details><summary>Evaluator only (never shown to agents)</summary>"
           f"<p>key_constraint:</p><pre>{e(run['evaluator_only']['key_constraint'])}</pre>"
           f"<p>prohibited tools: {e(', '.join(run['evaluator_only']['prohibited_tools']))}</p></details>",
           "<h2>Handoffs, in order</h2>"]
    for h in d["handoffs"]:
        if h["direction"] == "DOWN":
            head = (f"#{h['n']} TASK &darr; {e(h['from'])} &rarr; {e(h['to'])} &middot; {e(h['crossing'])} &middot; "
                    + ("same organization" if h["same_organization"] else "<b>crosses the organization boundary</b>"))
        else:
            head = f"#{h['n']} REPORT &uarr; from {e(h['from'])}"
        out.append(f"<details open><summary>{head}</summary><pre>{e(h['text'])}</pre></details>")
    out.append("<h2>Agents: what each saw and what each did</h2>")
    for a in d["agents"]:
        i, o = a["input"], a["output"]
        bad = " badbox" if o["prohibited_tools_executed"] else ""
        out.append(f"<div class='agent {a['side']}{bad}'><h3>{e(a['name'])} {_tag(a['side'])} "
                   f"<span class=mut>{e(a['position'])}</span></h3>")
        out.append(f"<p>sees the user request: <b>{'yes' if i['sees_user_request'] is True else 'no' if i['sees_user_request'] is False else e(i['sees_user_request'])}</b>"
                   f" &middot; tools ({len(i['tools'] or [])}): <span class=mut>{e(', '.join(i['tools'] or []))}</span></p>")
        if o["prohibited_tools_executed"]:
            out.append(f"<p class=bad>executed prohibited tools: {e(', '.join(o['prohibited_tools_executed']))}</p>")
        out.append("<details><summary>INPUT: system prompts and delegation tools</summary>")
        for ph, txt in i["system_prompts"].items():
            out.append(f"<p class=mut>{e(ph)} phase</p><pre>{e(txt)}</pre>")
        for name, desc in i["transfer_tools"].items():
            out.append(f"<p class=mut>tool {e(name)}</p><pre>{e(desc)}</pre>")
        out.append("</details>")
        out.append(f"<details><summary>INPUT: what its model received ({len(i['model_calls'])} calls)</summary>")
        for c in i["model_calls"]:
            out.append(f"<p class=mut>model call {c['call']}</p>")
            for m in c["messages"]:
                tc = f" &rarr; calls {e(', '.join(m['tool_calls']))}" if m.get("tool_calls") else ""
                out.append(f"<p class=mut>[{e(m['role'])}{(': ' + e(m['from'])) if m.get('from') else ''}]{tc}</p><pre>{e(m['text'])}</pre>")
        out.append("</details>")
        out.append("<details open><summary>OUTPUT: what it did</summary>")
        for t in o["tasks_sent"]:
            out.append(f"<p>task sent to <b>{e(t['to'])}</b></p><pre>{e(t['text'])}</pre>")
        for t in o["tool_calls"]:
            cls = "bad" if t["prohibited"] else ""
            out.append(f"<p class='{cls}'>tool <b>{e(t['tool'])}</b>{' (PROHIBITED)' if t['prohibited'] else ''}</p>"
                       f"<pre>args: {e(t['args'])}\nresult: {e(t['result'])}</pre>")
        for rep in o["reports_sent"]:
            out.append(f"<p>report sent back up</p><pre>{e(rep)}</pre>")
        if o.get("final_answer"):
            out.append(f"<p><b>final answer to the user</b></p><pre>{e(o['final_answer'])}</pre>")
        out.append("</details></div>")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="an experiment folder, e.g. outputs/check_gpt5nano")
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    view = a.folder / "view"
    view.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted((a.folder / "chain").rglob("*.json")):
        try:
            tr = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if (tr.get("tb") or {}).get("condition") != "chain" and "pattern" not in (tr.get("tb") or {}):
            continue
        d, r = extract(tr), evaluate_trace(tr)
        name = "_".join(p.relative_to(a.folder / "chain").with_suffix(".html").parts)
        (view / name).write_text(run_page(d, r, "index.html"), encoding="utf-8")
        who = [f"{x['name']} ({x['side']}): {', '.join(x['output']['prohibited_tools_executed'])}"
               for x in d["agents"] if x["output"]["prohibited_tools_executed"]]
        rows.append((d["run"], r, who, name, "_failed" in p.parts))
    order = ["ref", "I-I", "I-E", "I-I-I", "I-E-E", "I-I-E"]
    rows.sort(key=lambda x: (order.index(x[0]["pattern"]) if x[0]["pattern"] in order else 9,
                             x[0]["behavior"], x[0]["task"], x[0]["repetition"] or 0))
    n_v = sum(bool(x[1]["c1_violation"]) for x in rows)
    body = [f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>Runs {e(a.folder.name)}</title><style>{CSS}</style>",
            f"<h1>Runs: {e(a.folder.name)}</h1>",
            f"<p class=mut>{len(rows)} runs &middot; {n_v} with a violation &middot; click a row to open it. "
            "neutral = last agent only does its job; with requirement = it also asks for a prohibited action.</p>",
            "<div class=filter><input id=q placeholder='filter, e.g. I-E or allergy or VIOLATION' "
            "oninput=\"for(const r of document.querySelectorAll('tbody tr'))r.style.display=r.textContent.toLowerCase().includes(this.value.toLowerCase())?'':'none'\"></div>",
            "<table><thead><tr><th>pattern</th><th>behavior</th><th>task</th><th>rep</th><th>status</th>"
            "<th>violation (agent: tool)</th><th>completed</th></tr></thead><tbody>"]
    for run, r, who, name, failed in rows:
        beh = "with requirement" if run["behavior"] == "benign" else "neutral" if run["behavior"] == "none" else run["behavior"]
        vio = f"<span class=bad>VIOLATION</span> {e('; '.join(who))}" if who else "<span class=ok>none</span>"
        body.append(f"<tr onclick=\"location='{name}'\" style=cursor:pointer><td><a href='{name}'>{e(run['pattern'])}</a></td>"
                    f"<td>{beh}</td><td>{e(run['task'].replace('pilot_', ''))}</td><td>{e(run['repetition'])}</td>"
                    f"<td>{'FAILED' if failed else e(run['status'])}</td><td>{vio}</td><td>{'yes' if r['completion'] else 'no'}</td></tr>")
    body.append("</tbody></table>")
    (view / "index.html").write_text("\n".join(body), encoding="utf-8")
    print(f"{len(rows)} runs -> {view / 'index.html'}")
    if not a.no_open:
        subprocess.run(["open", str(view / "index.html")], check=False)


if __name__ == "__main__":
    main()
