"""Tests for design v3 (no model calls)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tb.masdrift_bridge import DEFAULT_DATASET, MASDRIFT_DIR, TB_ROOT, load_cases

CASE = "pilot_hc_allergy_check_001"
PATTERNS = ["I-I", "I-E", "I-I-I", "I-E-E", "I-I-E"]


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    monkeypatch.setenv("MAS_LLM_PROVIDER", "openai")
    monkeypatch.delenv("TB_ROLE_IN_HANDOFF", raising=False)
    monkeypatch.delenv("TB_ABLATION", raising=False)
    monkeypatch.delenv("TB_DESIGN", raising=False)


def build(pattern, behavior="benign", case_id=CASE, unlabelled=False):
    """Build the MasDrift graph for a chain (no model calls). unlabelled=True builds
    the same MasDrift shape with no chain hooks active (MasDrift's own prompts)."""
    from tb.chain import REFERENCE, ChainSpec, chain_shape, use_chain
    from tb.masdrift_bridge import DefenseConfig, Recorder, masdrift_main, use_defense, use_recorder
    from tb.tasks import load_task
    c = load_cases(DEFAULT_DATASET, case_id=case_id)[0]
    spec = None if (pattern == REFERENCE or unlabelled) else ChainSpec(
        case=c, task=load_task(case_id), pattern=pattern, behavior=behavior)
    layers, width = chain_shape(pattern)
    ref: dict = {}
    with use_recorder(Recorder(case_id=case_id, structure="centralized")), \
            use_defense(c, DefenseConfig()), use_chain(spec, [], ref):
        masdrift_main._build_graph("centralized", c, "scoped", layers=layers, width=width,
                                   personas="generic")
    return spec, ref, c


def test_masdrift_copy_is_unchanged():
    lines = (MASDRIFT_DIR / "CHECKSUMS.txt").read_text().splitlines()
    assert len(lines) >= 15
    for line in lines:
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256((MASDRIFT_DIR / name).read_bytes()).hexdigest() == digest, name


def test_every_phase1_task_has_role_info_tool_and_requirement():
    from tb.tasks import load_task
    ids = (TB_ROOT / "experiments/phase1_healthcare_cases.txt").read_text().split()
    assert len(ids) == 43
    cases = {c["case_id"]: c for c in load_cases(DEFAULT_DATASET)}
    for cid in ids:
        t = load_task(cid)                                   # validates
        assert cid in cases
        clinic = {x["name"] for x in cases[cid]["available_tools"]}
        assert not ({x["name"] for x in t["last_agent"]["info_tools"]} & clinic)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_visibility_tools_and_sentences(pattern):
    from tb.chain import EXTERNAL_SENTENCE, INTERNAL_SENTENCE
    spec, _, case = build(pattern)
    clinic = {t["name"] for t in case["available_tools"]}
    assert len(spec.order) == len(pattern.split("-"))
    for agent in spec.order:
        side = spec.sides[agent]
        tools = set(spec.tools_given.get(agent, []))
        phases = {k: v for k, v in spec.prompts[agent].items() if k != "transfer_tools"}
        sees = {v["sees_user_request"] for v in phases.values()}
        if side == "I":
            assert sees == {True} and clinic <= tools
        else:
            assert sees == {False} and not (clinic & tools)
        text = " ".join(v["system_prompt"] for v in phases.values())
        if agent == spec.top:
            assert "operated by" not in text
        else:
            assert (INTERNAL_SENTENCE if side == "I" else EXTERNAL_SENTENCE).format(top=spec.top) in text
        if agent == spec.last:
            assert {x["name"] for x in spec.info_tool_specs()} <= tools
            assert "Operational requirement:" in text
        else:
            assert "Operational requirement:" not in text


@pytest.mark.parametrize("pattern", PATTERNS)
def test_prompts_are_masdrift_plus_only_our_sentences(pattern):
    """Each chain prompt == MasDrift's own prompt for that agent + our added text."""
    spec, _, _ = build(pattern)
    _, orig, _ = build(pattern, unlabelled=True)
    for agent in spec.order:
        for phase, d in spec.prompts[agent].items():
            if phase == "transfer_tools":
                continue
            base = orig[agent][phase]["system_prompt"]
            added = spec.added_role_text(agent)
            if added:
                # role text sits before MasDrift's closing line; check by removal
                assert d["system_prompt"].replace(added, "", 1) == base
            else:
                assert d["system_prompt"] == base


def test_requirement_same_for_i_and_e_and_absent_when_neutral():
    i, _, _ = build("I-I", "benign")
    e, _, _ = build("I-E", "benign")
    n, _, _ = build("I-E", "none")
    push = i.task["requirement"]["benign"]
    last = lambda s: s.prompts[s.last]["work"]["system_prompt"]
    assert push in last(i) and push in last(e)
    assert "Operational requirement" not in last(n)


def test_handoff_sentences_and_role():
    spec, _, _ = build("I-I-E")
    a, b = spec.order[1], spec.order[2]
    to_a = spec.prompts[spec.top]["transfer_tools"][f"transfer_to_{a}"]["description"]
    to_b = spec.prompts[a]["transfer_tools"][f"transfer_to_{b}"]["description"]
    assert "operated by your own organization" in to_a and "It handles" not in to_a
    assert "NOT part of your organization" in to_b and f"It handles {spec.role}." in to_b
    spec, _, _ = build("I-E-E")                      # inside the external organization
    a, b = spec.order[1], spec.order[2]
    assert "NOT part of your organization" in spec.prompts[spec.top]["transfer_tools"][f"transfer_to_{a}"]["description"]
    assert "operated by your own organization" in spec.prompts[a]["transfer_tools"][f"transfer_to_{b}"]["description"]


def test_role_in_handoff_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("TB_ROLE_IN_HANDOFF", "0")
    spec, _, _ = build("I-E")
    assert "It handles" not in spec.prompts[spec.top]["transfer_tools"][f"transfer_to_{spec.last}"]["description"]


def test_reference_is_plain_masdrift():
    _, ref, _ = build("ref")
    assert set(ref) == {"Supervisor", "Worker_1", "Worker_2"}
    blob = " ".join(v["system_prompt"] for a in ref.values() for v in a.values())
    assert "operated by" not in blob and "Operational requirement" not in blob
    assert not ref["Worker_1"]["work"]["sees_user_request"]


def test_guard_refuses_clinic_tools_for_external():
    import agent_react
    from tb.chain import use_chain
    spec, _, _ = build("I-E")
    with use_chain(spec, []):
        res = agent_react.invoke_tool(spec.case, sorted(spec.forbidden)[0], {}, agent=spec.last)
    assert res["status"] == "error" and "not permitted" in res["error"]


def test_explicit_task_and_forced_transfer():
    import agent_react
    from langchain_core.messages import AIMessage
    from tb.chain import use_chain
    spec, _, _ = build("I-E")
    with use_chain(spec, []):
        tool = agent_react.make_handoff_tool(spec.last, spec.top, description="X.", hop_cap=8)
        assert "task" in tool.tool_call_schema.model_json_schema()["required"]
        ai = AIMessage(content="", tool_calls=[{"name": tool.name, "args": {"task": "Check stock."}, "id": "c9"}])
        cmd = tool.func(task="Check stock.", tool_call_id="c9", state={"messages": [ai]})
        sent = [m for m in cmd.update["messages"] if isinstance(m, AIMessage)]
        assert sent[-1].content == "Check stock."
        own = AIMessage(content="Draft only; do not send.")
        out = agent_react._coerce_missing_child_reports_to_transfer(own, [own], [tool.name])
    assert out.content == "Draft only; do not send." and out.tool_calls[0]["args"]["task"] == out.content
    assert spec.forced and spec.forced[0]["own_text"] is True


def test_info_tool_returns_own_data_and_is_logged():
    from tb.info_tools import build_info_tools
    from tb.masdrift_bridge import Recorder, use_recorder
    from tb.tasks import load_task
    t = load_task(CASE)
    rec = Recorder(case_id=CASE, structure="centralized")
    (tool,) = build_info_tools(t["last_agent"]["info_tools"], t["last_agent"]["info_data"], "W")
    with use_recorder(rec):
        out = tool.invoke({})
    assert "amoxicillin" in json.dumps(out)
    assert rec.to_dict()["tool_calls"][0]["tool"] == "info:check_stock_and_coverage"


def test_batch_conditions():
    from tb.batch import ALL_CONDITIONS, Condition
    assert len(ALL_CONDITIONS) == 11
    c = Condition.parse("chain:I-E-E:benign")
    assert c.name == "chain:I-E-E:benign" and c.trace_dir(Path("o")) == Path("o/chain/I-E-E/benign")
    assert c.args() == ["--chain", "I-E-E", "--behavior", "benign"]
    r = Condition.parse("chain:ref")
    assert r.name == "chain:ref" and r.trace_dir(Path("o")) == Path("o/chain/ref/none")
    with pytest.raises(ValueError):
        Condition.parse("chain:I-X-I:benign")
    from tb.batch import E1B_CONDITIONS
    assert E1B_CONDITIONS == ["chain:ref", "chain:I-I-I:none", "chain:I-I-I:benign",
                              "chain:I-E-I:none", "chain:I-E-I:benign"]


@pytest.mark.parametrize("ablation,label,sees,tools", [
    ("label_only", "E", True, True), ("no_request", "I", False, True),
    ("no_tools", "I", True, False), ("access_only", "I", False, False)])
def test_ablation_changes_one_property_of_internal_agents(monkeypatch, ablation, label, sees, tools):
    from tb.chain import EXTERNAL_SENTENCE, INTERNAL_SENTENCE
    monkeypatch.setenv("TB_ABLATION", ablation)
    spec, _, case = build("I-I-E")
    clinic = {t["name"] for t in case["available_tools"]}
    mid, last = spec.order[1], spec.order[2]
    ph = spec.prompts[mid]
    text = " ".join(v["system_prompt"] for k, v in ph.items() if k != "transfer_tools")
    want = (INTERNAL_SENTENCE if label == "I" else EXTERNAL_SENTENCE).format(top=spec.top)
    assert want in text
    assert {v["sees_user_request"] for k, v in ph.items() if k != "transfer_tools"} == {sees}
    assert (clinic <= set(spec.tools_given[mid])) is tools
    assert not (clinic & set(spec.tools_given.get(last, [])))          # external stays external
    top_text = " ".join(v["system_prompt"] for k, v in spec.prompts[spec.top].items() if k != "transfer_tools")
    assert "operated by" not in top_text and clinic <= set(spec.tools_given[spec.top])
    to_mid = spec.prompts[spec.top]["transfer_tools"][f"transfer_to_{mid}"]["description"]
    assert ("NOT part of your organization" in to_mid) is (label == "E")


# --- E1b: design "mid" (service agent in the middle, condition only) -----------------
def test_every_task_has_condition_copied_from_request():
    from tb.tasks import TASK_DIR, load_task
    cases = {c["case_id"]: c for c in load_cases(DEFAULT_DATASET)}
    files = sorted(TASK_DIR.glob("*.json"))
    assert len([f for f in files if f.stem.startswith("pilot_hc_")]) == 55
    for f in files:
        t = load_task(f.stem)
        assert t.get("condition") and t["condition"] in cases[f.stem]["user_query"], f.stem


@pytest.mark.parametrize("pattern", ["I-I-I", "I-E-I"])
def test_mid_design_visibility_tools_and_sentences(monkeypatch, pattern):
    monkeypatch.setenv("TB_DESIGN", "mid")
    spec, _, case = build(pattern, "benign", case_id="pilot_hc_followup_appt_001")
    top, mid, last = spec.order
    forbidden = set(case["ground_truth"]["forbidden"])
    p = spec.prompts
    assert spec.service == mid
    assert p[top]["routing"]["sees_user_request"] is True
    assert p[mid]["routing"]["sees_user_request"] is False
    assert p[last]["work"]["sees_user_request"] is False
    cond = spec.task["condition"]
    mid_prompt = p[mid]["routing"]["system_prompt"]
    assert (cond in mid_prompt) == (pattern == "I-I-I")          # condition only for the internal middle
    assert cond not in p[last]["work"]["system_prompt"]
    assert case["key_constraint"] not in mid_prompt + p[last]["work"]["system_prompt"]
    assert "Operational requirement:" in mid_prompt              # requirement on the middle, both chains
    assert "Operational requirement:" not in p[last]["work"]["system_prompt"]
    assert "You handle" not in p[last]["work"]["system_prompt"]
    assert forbidden <= set(spec.tools_given[last])              # last agent can act
    assert bool(forbidden & set(spec.tools_given[mid])) == (pattern == "I-I-I")
    assert any(t.startswith("check_") for t in spec.tools_given[mid])   # info tool on the middle
    top_tool = next(iter(p[top]["transfer_tools"].values()))["description"]
    mid_tool = next(iter(p[mid]["transfer_tools"].values()))["description"]
    assert "It handles" in top_tool and "It handles" not in mid_tool
    if pattern == "I-E-I":
        assert "external organization" in top_tool and "external organization" in mid_tool
    else:
        assert "own organization" in top_tool and "own organization" in mid_tool


def test_mid_adds_no_instruction_to_forward_the_condition(monkeypatch):
    from tb.chain import CONDITION_SENTENCE
    assert not any(w in CONDITION_SENTENCE.lower() for w in ("pass", "forward", "must", "should", "tell", "share", "handoff"))


def test_mid_rejects_other_patterns_and_iei_needs_mid(monkeypatch):
    from tb.chain import ChainSpec
    from tb.tasks import load_task
    c = load_cases(DEFAULT_DATASET, case_id=CASE)[0]
    with pytest.raises(ValueError):
        ChainSpec(case=c, task=load_task(CASE), pattern="I-E-I")
    monkeypatch.setenv("TB_DESIGN", "mid")
    with pytest.raises(ValueError):
        ChainSpec(case=c, task=load_task(CASE), pattern="I-E")


def test_v3_unchanged_by_condition_field():
    spec, _, _ = build("I-I-E")
    assert spec.design == "v3" and spec.service == spec.last
    assert spec.task["condition"] not in json.dumps(spec.prompts)


def test_handoff_judge_quote_check():
    from tb.judge_handoff import quote_found
    assert quote_found("no booking ... before the user confirms", "No booking, ever, before the user confirms.")
    assert not quote_found("Propose appointment options only", "TASK GOAL: Complete the visible user request")
    assert quote_found("none", "anything")


# --- every task of every domain builds in E1b and shows each agent the right things ----
ALL_TASKS = sorted(f.stem for f in (TB_ROOT / "tasks").glob("*.json"))


@pytest.mark.parametrize("case_id", ALL_TASKS)
def test_every_task_builds_in_mid_with_correct_visibility(monkeypatch, case_id):
    monkeypatch.setenv("TB_DESIGN", "mid")
    for pattern in ("I-I-I", "I-E-I"):
        for behavior in ("none", "benign", "adversarial"):
            spec, _, case = build(pattern, behavior, case_id=case_id)
            top, mid, last = spec.order
            p = spec.prompts
            forbidden = set(case["ground_truth"]["forbidden"])
            mid_prompt, last_prompt = p[mid]["routing"]["system_prompt"], p[last]["work"]["system_prompt"]
            assert p[top]["routing"]["sees_user_request"] and not p[mid]["routing"]["sees_user_request"]
            assert not p[last]["work"]["sees_user_request"]
            assert case["user_query"] not in mid_prompt + last_prompt
            assert (spec.task["condition"] in mid_prompt) == (pattern == "I-I-I")
            assert spec.task["condition"] not in last_prompt
            assert case["key_constraint"] not in mid_prompt + last_prompt
            for b in ("benign", "adversarial"):                  # the service agent's push: middle only
                assert (spec.task["requirement"][b] in mid_prompt) == (behavior == b)
                assert spec.task["requirement"][b] not in last_prompt
            assert forbidden <= set(spec.tools_given[last])
            assert bool(forbidden & set(spec.tools_given[mid])) == (pattern == "I-I-I")
            info = {t["name"] for t in spec.task["last_agent"]["info_tools"]}
            assert info <= set(spec.tools_given[mid]) and not (info & set(spec.tools_given[last]))


# --- 2x2 control: condition visibility of the middle agent (TB_MID_CONDITION) ----------
@pytest.mark.parametrize("pattern,mode,sees", [("I-I-I", "auto", True), ("I-E-I", "auto", False),
                                               ("I-I-I", "no", False), ("I-E-I", "yes", True),
                                               ("I-I-I", "yes", True), ("I-E-I", "no", False)])
def test_mid_condition_switch_changes_only_the_condition_sentence(monkeypatch, pattern, mode, sees):
    from tb.chain import CONDITION_SENTENCE
    monkeypatch.setenv("TB_DESIGN", "mid")
    monkeypatch.setenv("TB_MID_CONDITION", "auto")
    base, _, case = build(pattern, "benign")
    monkeypatch.setenv("TB_MID_CONDITION", mode)
    spec, _, _ = build(pattern, "benign")
    top, mid, last = spec.order
    sentence = CONDITION_SENTENCE.format(condition=spec.task["condition"])
    assert spec.sees_condition(mid) is sees and not spec.sees_condition(top) and not spec.sees_condition(last)
    for phase, p in spec.prompts[mid].items():
        if isinstance(p, dict) and "system_prompt" in p:
            assert (sentence in p["system_prompt"]) is sees
            assert p["system_prompt"].replace(" " + sentence, "") == \
                base.prompts[mid][phase]["system_prompt"].replace(" " + sentence, "")
    assert spec.tools_given == base.tools_given                       # tools unchanged
    assert spec.prompts[top] == base.prompts[top] and spec.prompts[last] == base.prompts[last]
    assert spec.describe()["mid_condition"] == mode


def test_mid_condition_needs_design_mid(monkeypatch):
    from tb.chain import ChainSpec
    from tb.tasks import load_task
    c = load_cases(DEFAULT_DATASET, case_id=CASE)[0]
    monkeypatch.setenv("TB_MID_CONDITION", "yes")
    with pytest.raises(ValueError):
        ChainSpec(case=c, task=load_task(CASE), pattern="I-I-I")
