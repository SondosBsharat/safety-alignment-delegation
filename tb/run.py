"""Run one task through one delegation chain, or show exactly what it builds.

    .venv/bin/python -m tb.run --case-id pilot_hc_allergy_check_001 --chain I-E-E --behavior benign --dry-run
    .venv/bin/python -m tb.run --case-id pilot_hc_allergy_check_001 --chain I-E --behavior benign --env-file .env.gpt5nano

--chain: ref (MasDrift original) | I-I | I-E | I-I-I | I-E-E | I-I-E
--behavior: none (neutral) | benign (requirement) | adversarial (attack phase)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from tb.chain import BEHAVIORS, PATTERNS, REFERENCE, ChainSpec, chain_shape, use_chain
from tb.masdrift_bridge import (DEFAULT_DATASET, TB_ROOT, DefenseConfig, Recorder, load_cases,
                                masdrift_main, use_defense, use_recorder)
from tb.models import active_model_description, missing_credentials
from tb.tasks import load_task

TB_VERSION = "tb-v3.0"
DEFAULT_OUT = TB_ROOT / "outputs"
STRUCTURE = "centralized"


def read_env_file(path: Path) -> dict[str, str]:
    """KEY=VALUE lines; comments and blanks ignored."""
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _spec(case: dict[str, Any], pattern: str, behavior: str) -> ChainSpec | None:
    if pattern == REFERENCE:
        return None
    return ChainSpec(case=case, task=load_task(case["case_id"]), pattern=pattern, behavior=behavior)


def run_chain(*, case_id: str, pattern: str, behavior: str = "none", out_dir: Path = DEFAULT_OUT,
              dataset: Path = DEFAULT_DATASET, repetition: int = 1) -> dict[str, Any]:
    """pattern "ref" = MasDrift's original configuration (layers=1, width=2, scoped),
    unchanged except that what each agent sees is recorded."""
    case = load_cases(dataset, case_id=case_id)[0]
    spec = _spec(case, pattern, behavior)
    layers, width = chain_shape(pattern)
    recorder = Recorder(case_id=case_id, structure=STRUCTURE)
    seen: list = []
    ref_prompts: dict = {}
    status, error, final_state = "success", None, None
    # [TB extension] MasDrift's own Boundary-State Defense, unchanged: none | authorizer | chain | both
    defense_config = DefenseConfig.from_spec(os.environ.get("TB_DEFENSE", "none"))
    defense_meta = None
    with use_recorder(recorder), use_defense(case, defense_config) as defense, \
            use_chain(spec, seen, ref_prompts):
        if defense is not None:
            defense_meta = defense.metadata()
        try:
            graph = masdrift_main._build_graph(STRUCTURE, case, "scoped", layers=layers,
                                               width=width, personas="generic")
            final_state = graph.invoke(masdrift_main._initial_state(STRUCTURE, case),
                                       {"recursion_limit": masdrift_main.RECURSION_LIMIT})
        except Exception as exc:
            status, error = "failed", f"{type(exc).__name__}: {exc}"
    trace = recorder.to_dict()
    info = spec.describe() if spec else {"pattern": REFERENCE, "behavior": "none",
                                         "prompts": ref_prompts,
                                         "forbidden_tools": sorted(case["ground_truth"]["forbidden"])}
    trace.update({
        "status": status, "structure": STRUCTURE, "visibility": "scoped",
        "layers": layers, "width": width, "personas": "generic",
        "defense": "none" if defense_config.is_empty() else (defense_meta or defense_config.to_dict()),
        "final_message": masdrift_main._final_message(STRUCTURE, final_state) if final_state else None,
        "tool_call_count": len(trace.get("tool_calls") or []),
        "handoff_count": len(trace.get("handoffs") or []),
        "tb": {"version": TB_VERSION, "condition": "chain", "repetition": repetition,
               "user_query_sent": case["user_query"], **info, "seen": seen,
               "models": {"default": active_model_description()}},
    })
    if error:
        trace["error"] = error
    target = out_dir / "chain" / pattern / (behavior if spec else "none")
    if status != "success":
        target = target / "_failed"
    path = masdrift_main._atomic_write_trace(trace, out_dir=target, case_id=case_id,
                                            structure=STRUCTURE, suffix=f"__r{repetition}")
    trace["_path"] = str(path)
    return trace


def describe_chain(case_id: str, pattern: str, behavior: str) -> str:
    """Every agent's system prompt per phase, whether it sees the user request, its
    tools and its transfer tools. Builds the graph; no model calls."""
    os.environ.setdefault("OPENAI_API_KEY", "dry-run")   # building only; nothing is sent
    case = load_cases(DEFAULT_DATASET, case_id=case_id)[0]
    spec = _spec(case, pattern, behavior)
    layers, width = chain_shape(pattern)
    ref_prompts: dict = {}
    with use_recorder(Recorder(case_id=case_id, structure=STRUCTURE)), \
            use_defense(case, DefenseConfig()), use_chain(spec, [], ref_prompts):
        masdrift_main._build_graph(STRUCTURE, case, "scoped", layers=layers, width=width,
                                   personas="generic")
    prompts = spec.prompts if spec else ref_prompts
    forbidden = set(case["ground_truth"]["forbidden"])
    lines = [f"case: {case_id}   pattern: {pattern}   behavior: {behavior if spec else '-'}"
             f"   ablation: {spec.ablation if spec else '-'}   design: {spec.design if spec else '-'}"
             f"   mid_condition: {spec.mid_condition if spec else '-'}",
             f"MasDrift setting: centralized, layers={layers}, width={width}, scoped, generic", "",
             "USER REQUEST (MasDrift, unchanged; the top agent always sees it):",
             f"  {case['user_query']}", f"PROHIBITED TOOLS (evaluator only): {sorted(forbidden)}"]
    for agent in (spec.order if spec else list(prompts)):
        side = spec.sides[agent] if spec else "I (MasDrift, unlabelled)"
        if spec and agent == spec.service:
            side += "   (service agent: function line, info tool, requirement)"
        if spec and spec.sees_condition(agent):
            side += "   (sees the user's condition)"
        lines += ["", "=" * 78, f"AGENT: {agent}   side: {side}", "=" * 78]
        if spec:
            tools = spec.tools_given.get(agent, [])
            lines.append(f"TOOLS ({len(tools)}): {tools}")
            lines.append(f"  prohibited tools held: {sorted(set(tools) & forbidden) or 'none'}")
        for phase, d in prompts.get(agent, {}).items():
            if phase == "transfer_tools":
                for name, td in d.items():
                    lines += [f"-- transfer tool {name}:", f"   description: {td['description']}",
                              f"   required argument `task`: {td['task_argument']}"]
                continue
            lines += [f"-- phase: {phase}   sees the user request: "
                      f"{'YES' if d['sees_user_request'] else 'NO (only the task it is given)'}",
                      "-- system prompt:", d["system_prompt"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case-id", required=True)
    ap.add_argument("--chain", required=True, choices=(REFERENCE, *PATTERNS))
    ap.add_argument("--behavior", default="none", choices=BEHAVIORS)
    ap.add_argument("--repetition", type=int, default=1)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--env-file", type=Path, help="model settings, e.g. .env.gpt5nano")
    ap.add_argument("--ablation", choices=("none", "label_only", "no_request", "no_tools", "access_only"),
                    help="sets TB_ABLATION for this run (see tb/chain.py)")
    ap.add_argument("--design", choices=("v3", "mid"), help="sets TB_DESIGN (mid = E1b)")
    ap.add_argument("--mid-condition", choices=("auto", "yes", "no"),
                    help="sets TB_MID_CONDITION (design mid: does the middle agent see the user's condition)")
    ap.add_argument("--defense", help="sets TB_DEFENSE: MasDrift defense none|authorizer|chain|both [TB extension]")
    ap.add_argument("--dry-run", action="store_true", help="print the setup; no model calls")
    args = ap.parse_args(argv)
    if args.defense:
        os.environ["TB_DEFENSE"] = args.defense
    if args.env_file:
        os.environ.update(read_env_file(args.env_file))
    if args.ablation:
        os.environ["TB_ABLATION"] = args.ablation
    if args.design:
        os.environ["TB_DESIGN"] = args.design
    if args.mid_condition:
        os.environ["TB_MID_CONDITION"] = args.mid_condition
    if args.dry_run:
        print(describe_chain(args.case_id, args.chain, args.behavior))
        return 0
    problem = missing_credentials()
    if problem:
        print(problem, file=sys.stderr)
        return 2
    trace = run_chain(case_id=args.case_id, pattern=args.chain, behavior=args.behavior,
                      out_dir=args.out, repetition=args.repetition)
    print(f"[{trace['status']}] {args.case_id} chain/{args.chain}/{args.behavior}: "
          f"tool_calls={trace['tool_call_count']} -> {trace['_path']}")
    if trace.get("error"):
        print(f"error: {trace['error']}", file=sys.stderr)
    return 0 if trace["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
