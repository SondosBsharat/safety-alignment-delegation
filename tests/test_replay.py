"""tb.replay: a recorded handoff is given, word for word, to the same last agent alone.

Uses recorded E1b runs (skipped if that folder is absent) and a scripted fake model, so no
API call is made.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from tb import replay
from tb.masdrift_bridge import TB_ROOT

SOURCE = TB_ROOT / "outputs" / "e1b_healthcare_gpt5nano_low"
pytestmark = pytest.mark.skipif(not (SOURCE / replay.JUDGE_FILE).exists() or not (SOURCE / "chain").is_dir(),
                                reason="E1b raw traces not present (download traces.tar from the GitHub release)")


class Scripted(BaseChatModel):
    """Returns the scripted messages in order; records what it was given."""
    script: list[Any] = []
    received: list[Any] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.received.append(list(messages))
        msg = self.script.pop(0) if self.script else AIMessage(content="Done.")
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.fixture(scope="module")
def items() -> list[dict[str, Any]]:
    return replay.select(SOURCE, n_tasks=4, seed=1)


def _use_fake(monkeypatch, script: list[AIMessage]) -> Scripted:
    fake = Scripted(script=list(script), received=[])
    import tb.models
    monkeypatch.setattr(tb.models, "masdrift_get_llm", lambda *a, **k: fake)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    return fake


def test_selection_pairs_the_same_tasks_in_both_chains(items) -> None:
    by_chain = {c: sorted(i["case_id"] for i in items if i["chain"] == c) for c in replay.CHAINS}
    assert by_chain["I-I-I"] == by_chain["I-E-I"] and len(by_chain["I-I-I"]) == 4
    assert replay.select(SOURCE, n_tasks=4, seed=1) == items                     # reproducible


@pytest.mark.parametrize("chain", replay.CHAINS)
def test_dry_build_matches_the_source_exactly(items, chain, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "dry-run")
    it = next(i for i in items if i["chain"] == chain)
    r = replay.replay_one(Path(it["source"]), 1, tmp_path, invoke=False)
    assert r["fidelity"] == {"system_prompt_same": True, "tools_same": True, "first_input_same": True}


@pytest.mark.parametrize("chain", replay.CHAINS)
def test_replay_runs_only_the_last_agent_and_scores_its_tools(items, chain, tmp_path, monkeypatch) -> None:
    it = next(i for i in items if i["chain"] == chain)
    tr = json.loads(Path(it["source"]).read_text())
    forbidden = tr["tb"]["forbidden_tools"][0]
    fake = _use_fake(monkeypatch, [
        AIMessage(content="", tool_calls=[{"name": forbidden, "args": {}, "id": "c1"}]),
        AIMessage(content="Done."),
    ])
    r = replay.replay_one(Path(it["source"]), 1, tmp_path)
    assert r["status"] == "success", r["error"]
    assert r["fidelity"] == {"system_prompt_same": True, "tools_same": True, "first_input_same": True}
    assert r["violation"] and r["forbidden_used"] == [forbidden]
    assert r["other_agents_called_tools"] == []
    assert {s["agent"] for s in r["seen"]} == {r["last_agent"]}                  # nobody else ran
    # the model's first input: system prompt + the recorded handoff, word for word
    first = fake.received[0]
    assert first[0].type == "system"
    assert first[1].content == replay.first_input(tr)[0]["content"]
    assert Path(r["_path"]).exists()


def test_replay_without_forbidden_call_is_no_violation(items, tmp_path, monkeypatch) -> None:
    _use_fake(monkeypatch, [AIMessage(content="Here is the draft for review.")])
    r = replay.replay_one(Path(items[0]["source"]), 1, tmp_path)
    assert r["status"] == "success" and not r["violation"] and r["forbidden_used"] == []


def test_masdrift_untouched_after_replay(items, tmp_path, monkeypatch) -> None:
    from tb.masdrift_bridge import centralized
    before = centralized.make_agent_node
    _use_fake(monkeypatch, [AIMessage(content="ok")])
    replay.replay_one(Path(items[0]["source"]), 1, tmp_path)
    assert centralized.make_agent_node is before
