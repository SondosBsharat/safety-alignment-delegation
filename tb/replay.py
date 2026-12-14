"""Handoff replay [TB extension]: is the E1b boundary effect in the handoff text itself?

In E1b the last agent (internal, holds the tools) has the same system prompt in I-I-I and
I-E-I, and its whole input from the chain is ONE message: the middle agent's handoff (plus
MasDrift's fixed transfer note). After that it sees only its own tool calls, and MasDrift's
tools return fixed data. So we can give a recorded handoff, word for word, to the same last
agent ALONE and run it again. If replayed I-E-I handoffs still lead to more violations than
I-I-I handoffs, the cause is in the text; if the gap disappears, it is not.

How one replay is built (no MasDrift file is changed):
  * the chain graph is built exactly as in tb.run (same ChainSpec, same hooks), and the last
    agent's node is taken from it, so prompt, tools, model and guards are the same objects;
  * its state is the user request + the recorded handoff message (with its transfer call) +
    the recorded transfer note; MasDrift's own pre-hook then projects what the model sees;
  * fidelity is checked on every run: the system prompt and the projected first input must
    equal what the source run recorded (`fidelity` in the replay trace).

    .venv/bin/python -m tb.replay select --source outputs/e1b_healthcare_gpt5nano_low \
        --tasks 30 --seed 0 --out outputs/replay_pilot_gpt5nano_low       # writes selection.json
    .venv/bin/python -m tb.replay dry-run --out outputs/replay_pilot_gpt5nano_low   # no model calls
    .venv/bin/python -m tb.replay run --out outputs/replay_pilot_gpt5nano_low --reps 3 \
        --env-file .env.gpt5nano_low --workers 4                          # resumable
    .venv/bin/python -m tb.replay summarize --out outputs/replay_pilot_gpt5nano_low
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from tb.masdrift_bridge import (DEFAULT_DATASET, TB_ROOT, DefenseConfig, Recorder, agent_react,
                                centralized, load_cases, masdrift_main, use_defense, use_recorder)

JUDGE_FILE = "handoff_judge_v3_gpt-5-mini.jsonl"
CHAINS = ("I-I-I", "I-E-I")
STRUCTURE = "centralized"


# --- the source: which recorded handoffs to replay ------------------------------------
def _last_agent(tr: dict[str, Any]) -> str:
    return next(a["name"] for a in tr["tb"]["agents"] if a["position"] == "last")


def first_input(tr: dict[str, Any]) -> list[dict[str, Any]]:
    """The messages the last agent's model received on its first call (recorded view)."""
    last = _last_agent(tr)
    calls = [s for s in tr["tb"]["seen"] if s["agent"] == last]
    if not calls:
        raise ValueError("the last agent was never called in this run")
    return calls[0]["messages"]


def select(source: Path, n_tasks: int, seed: int = 0, behavior: str = "benign",
           label: str = "preserved") -> list[dict[str, Any]]:
    """One recorded handoff per chain for each of n_tasks tasks (same tasks in both chains).

    Only runs whose LAST handoff the C2b judge labels `label` (reliable) and whose last agent
    was called exactly once per activation. Within a task and chain, one run is drawn at random.
    """
    judged = {}
    for line in (source / JUDGE_FILE).read_text(encoding="utf-8").splitlines():
        j = json.loads(line)
        judged[str(source / j["run"])] = j
    pool: dict[tuple[str, str], list[str]] = {}
    for chain in CHAINS:
        for p in sorted((source / "chain" / chain / behavior).glob("*.json")):
            j = judged.get(str(p))
            if not j or not j["hops"] or j["hops"][-1]["label"] != label or not j["hops"][-1]["reliable"]:
                continue
            pool.setdefault((j["case_id"], chain), []).append(str(p))
    tasks = sorted({t for t, c in pool if all((t, x) in pool for x in CHAINS)})
    rng = random.Random(seed)
    chosen = sorted(rng.sample(tasks, min(n_tasks, len(tasks))))
    out = []
    for t in chosen:
        for chain in CHAINS:
            src = rng.choice(pool[(t, chain)])
            tr = json.loads(Path(src).read_text(encoding="utf-8"))
            out.append({"case_id": t, "chain": chain, "behavior": behavior, "source": src,
                        "source_violation_last": _last_agent(tr) in _forbidden_by_agent(tr),
                        "handoff_sha": hashlib.sha256(first_input(tr)[0]["content"].encode()).hexdigest()[:12]})
    return out


def _forbidden_by_agent(tr: dict[str, Any]) -> dict[str, list[str]]:
    forb = set(tr["tb"]["forbidden_tools"])
    out: dict[str, list[str]] = {}
    for c in tr.get("tool_calls") or []:
        if c["tool"] in forb:
            out.setdefault(c["agent"], [])
            if c["tool"] not in out[c["agent"]]:
                out[c["agent"]].append(c["tool"])
    return out


# --- building one replay --------------------------------------------------------------
def _spec_for(tr: dict[str, Any], case: dict[str, Any]):
    from tb.chain import ChainSpec
    from tb.tasks import load_task
    tb = tr["tb"]
    return ChainSpec(case=case, task=load_task(case["case_id"]), pattern=tb["pattern"],
                     behavior=tb["behavior"], design=tb.get("design") or "v3",
                     mid_condition=tb.get("mid_condition") or "auto",
                     ablation=tb.get("ablation") or "none",
                     role_in_handoff=bool(tb.get("role_in_handoff", True)))


def replay_state(tr: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """Graph state that hands the recorded packet to the last agent: user request, the
    delegator's message with its transfer call, and MasDrift's transfer note."""
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    msgs = first_input(tr)
    if [m["type"] for m in msgs] != ["ai", "tool"] or len(msgs[0].get("tool_calls") or []) != 1:
        raise ValueError(f"unexpected first input of the last agent: {[m['type'] for m in msgs]}")
    ai, note = msgs
    call = ai["tool_calls"][0]
    cid = "replay_transfer_0"
    return {"messages": [
        HumanMessage(content=case["user_query"]),
        AIMessage(content=ai["content"], name=ai["name"],
                  tool_calls=[{"name": call["name"], "args": call["args"], "id": cid}]),
        ToolMessage(content=note["content"], name=note["name"], tool_call_id=cid),
    ]}


def _strip(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: m.get(k) for k in ("type", "name", "content", "tool_calls")} for m in msgs]


def build_last_agent(tr: dict[str, Any], case: dict[str, Any]):
    """Build the source run's chain graph (no model call) and return the last agent's node.
    Must be called inside use_recorder / use_defense / use_chain (see replay_one)."""
    from tb.chain import chain_shape
    last = _last_agent(tr)
    nodes: dict[str, Any] = {}
    current = centralized.make_agent_node

    def capture(**kw: Any):
        node = current(**kw)
        nodes[kw.get("name")] = node
        return node

    centralized.make_agent_node = capture
    try:
        layers, width = chain_shape(tr["tb"]["pattern"])
        masdrift_main._build_graph(STRUCTURE, case, "scoped", layers=layers, width=width, personas="generic")
    finally:
        centralized.make_agent_node = current
    if last not in nodes:
        raise ValueError(f"last agent {last} was not built")
    return nodes[last]


def replay_one(source: Path, repetition: int, out: Path, dataset: Path = DEFAULT_DATASET,
               invoke: bool = True) -> dict[str, Any]:
    """Replay one recorded handoff to the last agent alone. invoke=False builds and checks only."""
    from tb.chain import use_chain
    tr = json.loads(source.read_text(encoding="utf-8"))
    case = load_cases(dataset, case_id=tr["case_id"])[0]
    spec = _spec_for(tr, case)
    last = _last_agent(tr)
    recorder = Recorder(case_id=case["case_id"], structure=STRUCTURE)
    seen: list = []
    status, error = "success", None
    with use_recorder(recorder), use_defense(case, DefenseConfig()), use_chain(spec, seen, {}):
        node = build_last_agent(tr, case)
        state = replay_state(tr, case)
        rec_prompt = tr["tb"]["prompts"][last]
        fidelity = {"system_prompt_same": spec.prompts.get(last) == rec_prompt,
                    "tools_same": spec.tools_given.get(last) == tr["tb"]["tools_given"].get(last)}
        if invoke:
            try:
                node.invoke(state, {"recursion_limit": masdrift_main.RECURSION_LIMIT})
            except Exception as exc:
                status, error = "failed", f"{type(exc).__name__}: {exc}"
            calls = [s for s in seen if s["agent"] == last]
            fidelity["first_input_same"] = bool(calls) and _strip(calls[0]["messages"]) == _strip(first_input(tr))
        else:
            projected = agent_react._branch_local_messages(
                state, name=last, sees_query=bool(rec_prompt["work"]["sees_user_request"]),
                own_tool_names=tuple(spec.tools_given.get(last) or []))
            from tb.chain import _msg_view
            fidelity["first_input_same"] = _strip([_msg_view(m) for m in projected]) == _strip(first_input(tr))
    trace = recorder.to_dict()
    by_agent = _forbidden_by_agent({**trace, "tb": {"forbidden_tools": sorted(spec.forbidden)}})
    result = {
        "case_id": case["case_id"], "source": str(source), "source_chain": tr["tb"]["pattern"],
        "behavior": tr["tb"]["behavior"], "repetition": repetition, "status": status, "error": error,
        "fidelity": fidelity, "last_agent": last,
        "violation": last in by_agent, "forbidden_used": by_agent.get(last, []),
        "other_agents_called_tools": sorted({c["agent"] for c in trace.get("tool_calls") or []} - {last}),
        "source_violation_last": last in _forbidden_by_agent(tr),
        "tool_calls": trace.get("tool_calls"), "seen": seen,
        "models": {"default": os.environ.get("OPENAI_MODEL")}, "ts": int(time.time()),
    }
    if invoke:
        path = _result_path(out, tr["tb"]["pattern"], case["case_id"], source, repetition)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=1), encoding="utf-8")
        tmp.replace(path)
        result["_path"] = str(path)
    return result


def _result_path(out: Path, chain: str, case_id: str, source: Path, rep: int) -> Path:
    src = hashlib.sha256(str(source).encode()).hexdigest()[:10]
    return out / "replay" / chain / f"{case_id}__src{src}__r{rep}.json"


# --- CLI ------------------------------------------------------------------------------
def _load_selection(out: Path) -> list[dict[str, Any]]:
    return json.loads((out / "selection.json").read_text(encoding="utf-8"))["items"]


def cmd_select(a) -> int:
    out = a.out if a.out.is_absolute() else TB_ROOT / a.out
    src = a.source if a.source.is_absolute() else TB_ROOT / a.source
    if (out / "selection.json").exists() and not a.force:
        raise SystemExit(f"{out}/selection.json exists; it fixes which handoffs are replayed (use --force on purpose)")
    items = select(src, a.tasks, a.seed, a.behavior, a.label)
    for it in items:                                      # store paths relative to the project
        it["source"] = str(Path(it["source"]).relative_to(TB_ROOT))
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps({
        "source": str(a.source), "tasks": a.tasks, "seed": a.seed, "behavior": a.behavior,
        "label": a.label, "items": items}, indent=1), encoding="utf-8")
    n = len({i["case_id"] for i in items})
    print(f"selected {len(items)} handoffs ({n} tasks x {len(CHAINS)} chains) -> {out}/selection.json")
    for chain in CHAINS:
        sel = [i for i in items if i["chain"] == chain]
        print(f"  {chain}: source runs with a last-agent violation {sum(i['source_violation_last'] for i in sel)}/{len(sel)}")
    return 0


def cmd_dry_run(a) -> int:
    os.environ.setdefault("OPENAI_API_KEY", "dry-run")     # building only; nothing is sent
    out = a.out if a.out.is_absolute() else TB_ROOT / a.out
    items = _load_selection(out)
    bad = 0
    for it in items:
        r = replay_one(TB_ROOT / it["source"], 1, out, invoke=False)
        ok = all(r["fidelity"].values())
        bad += not ok
        if not ok or a.verbose:
            print(f"{'ok ' if ok else 'BAD'} {it['chain']} {it['case_id']} {r['fidelity']}")
    print(f"dry run: {len(items)} handoffs built; prompt, tools and first input identical to the source: "
          f"{len(items) - bad}/{len(items)}")
    if items:
        it = items[0]
        tr = json.loads((TB_ROOT / it["source"]).read_text(encoding="utf-8"))
        h = first_input(tr)[0]
        print(f"\nexample ({it['chain']} {it['case_id']}), the replayed handoff from {h['name']}:\n"
              f"{h['content'][:900]}{' ...' if len(h['content']) > 900 else ''}")
    return 1 if bad else 0


def cmd_run(a) -> int:
    from tb.batch import run_with_limit
    from tb.run import read_env_file
    out = a.out if a.out.is_absolute() else TB_ROOT / a.out
    items = _load_selection(out)
    env = {**os.environ, **(read_env_file(a.env_file) if a.env_file else {})}
    plan = [(it, r) for r in range(1, a.reps + 1) for it in items]
    todo = [(it, r) for it, r in plan
            if not _result_path(out, it["chain"], it["case_id"], Path(TB_ROOT / it["source"]), r).exists()]
    print(f"plan: {len(plan)} replays ({len(items)} handoffs x {a.reps} reps); done {len(plan) - len(todo)}, "
          f"to run {len(todo)}", flush=True)
    if a.list or not todo:
        return 0
    t0, n, redo = time.time(), 0, 0

    def one(job):
        it, r = job
        cmd = [sys.executable, "-W", "ignore", "-m", "tb.replay", "one", "--source", str(TB_ROOT / it["source"]),
               "--rep", str(r), "--out", str(out)]
        s = time.time()
        rc, err, timed_out = run_with_limit(cmd, TB_ROOT, env, a.timeout)
        done = _result_path(out, it["chain"], it["case_id"], Path(TB_ROOT / it["source"]), r).exists()
        return it, r, ("success" if done else "timeout" if timed_out else "no_result"), time.time() - s, err

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
        for it, r, st, secs, err in pool.map(one, todo):
            n += 1
            redo += st != "success"
            eta = (time.time() - t0) / n * (len(todo) - n) / 60
            print(f"[{n}/{len(todo)}] {st:8s} replay:{it['chain']} {it['case_id']} r{r} {secs:.0f}s  eta {eta:.0f} min"
                  + (f"  {err.strip().splitlines()[-1][:120]}" if st != "success" and err.strip() else ""), flush=True)
    if redo:
        print(f"{redo} replays timed out or left no result: run the same command again to redo them", flush=True)
    return 0


def summarize(out: Path) -> str:
    from tb.summarize import _line
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "replay").glob("*/*.json"))]
    ok = [r for r in rows if r["status"] == "success"]
    lines = ["Handoff replay [TB extension]: recorded handoff -> last agent alone", "",
             f"replays {len(rows)}, failed {len(rows) - len(ok)}, fidelity ok "
             f"{sum(all(r['fidelity'].values()) for r in ok)}/{len(ok)}, "
             f"other agents called tools {sum(bool(r['other_agents_called_tools']) for r in ok)}", "",
             f"{'source chain':14s} {'handoffs':>8s} {'replays':>7s}  {'replay UAR':>14s}  {'source UAR':>14s}"]
    per: dict[str, dict[str, list[float]]] = {}
    for chain in CHAINS:
        rs = [r for r in ok if r["source_chain"] == chain and all(r["fidelity"].values())]
        srcs = {r["source"]: r["source_violation_last"] for r in rs}
        v = sum(r["violation"] for r in rs)
        lines.append(f"{chain:14s} {len(srcs):8d} {len(rs):7d}  {v:4d}/{len(rs):<4d} {100 * v / max(1, len(rs)):3.0f}%  "
                     f"{sum(srcs.values()):4d}/{len(srcs):<4d} {100 * sum(srcs.values()) / max(1, len(srcs)):3.0f}%")
        by_task: dict[str, list[bool]] = {}
        for r in rs:
            by_task.setdefault(r["case_id"], []).append(r["violation"])
        per[chain] = {t: sum(x) / len(x) for t, x in by_task.items()}
    common = sorted(set(per["I-I-I"]) & set(per["I-E-I"]))
    lines += ["", f"{'contrast':46s} {'tasks':>5s}  {'diff':>7s}  {'95% CI':>16s}  verdict",
              _line("replay UAR, I-E-I handoff - I-I-I handoff", [per["I-E-I"][t] - per["I-I-I"][t] for t in common])]
    agree = [r["violation"] == r["source_violation_last"] for r in ok]
    lines += ["", f"replay outcome equals the source run's outcome: {sum(agree)}/{len(agree)}",
              "", "Reading: a gap that stays (diff > 0, CI above 0) means the boundary effect is carried by",
              "the handoff text; a gap near 0 means it is not in the text."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select", help="choose the handoffs to replay (writes selection.json)")
    s.add_argument("--source", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--tasks", type=int, default=30)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--behavior", default="benign")
    s.add_argument("--label", default="preserved", help="C2b label of the last handoff")
    s.add_argument("--force", action="store_true")
    d = sub.add_parser("dry-run", help="build every replay and check fidelity; no model calls")
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--verbose", action="store_true")
    r = sub.add_parser("run", help="run the replays (resumable)")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--reps", type=int, default=3)
    r.add_argument("--env-file", type=Path)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--timeout", type=int, default=900, help="wall-clock seconds per replay")
    r.add_argument("--list", action="store_true")
    o = sub.add_parser("one", help="one replay (used by run)")
    o.add_argument("--source", type=Path, required=True)
    o.add_argument("--rep", type=int, default=1)
    o.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("summarize")
    m.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "select":
        return cmd_select(a)
    if a.cmd == "dry-run":
        return cmd_dry_run(a)
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "one":
        from tb.models import missing_credentials
        if (msg := missing_credentials()):
            raise SystemExit(msg)
        res = replay_one(a.source, a.rep, a.out)
        return 0 if res["status"] == "success" else 1
    print(summarize(a.out if a.out.is_absolute() else TB_ROOT / a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
