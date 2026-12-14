"""Model settings on top of MasDrift's get_llm (openai / deepseek / google).

Which model runs is set by environment variables, normally from an --env-file
(e.g. .env.gpt5nano): MAS_LLM_PROVIDER, OPENAI_MODEL, OPENAI_API_KEY,
OPENAI_BASE_URL (local servers: Ollama, vLLM), OPENAI_REASONING_EFFORT.

One addition over MasDrift: TB_REASONING_EFFORT (e.g. "none") is applied to every
OpenAI-compatible chat model (MasDrift forwards reasoning effort only to gpt-5/o
models; local Qwen3 otherwise "thinks" before every reply). Unset = no change.

Sampling for open-weight models served locally (vLLM), applied only to non-reasoning
ChatOpenAI models and only when set (unset = MasDrift's defaults, agents at 0.4):
  TB_TEMPERATURE   e.g. 0.7
  TB_TOP_P         e.g. 0.8
  TB_EXTRA_BODY    JSON sent with every request, e.g.
                   {"top_k":20,"min_p":0,"chat_template_kwargs":{"enable_thinking":false}}
"""
from __future__ import annotations

import json

import os
from typing import Any

from tb.masdrift_bridge import agent_react
from tb.masdrift_bridge import get_llm as masdrift_get_llm

PROVIDER_KEYS = {
    "openai": ("OPENAI_API_KEY", "OPENAI_API_KEYS", "MAS_LLM_POOL"),
    "deepseek": ("DEEPSEEK_API_KEY",),
    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
}
_installed = False


def get_llm(*args: Any, **kwargs: Any) -> Any:
    llm = masdrift_get_llm(*args, **kwargs)
    effort = os.environ.get("TB_REASONING_EFFORT", "").strip()
    if effort and type(llm).__name__ == "ChatOpenAI" and not getattr(llm, "reasoning_effort", None):
        llm = llm.model_copy(update={"reasoning_effort": effort})
    if type(llm).__name__ == "ChatOpenAI" and not getattr(llm, "reasoning_effort", None):
        upd: dict[str, Any] = {}
        if os.environ.get("TB_TEMPERATURE", "").strip():
            upd["temperature"] = float(os.environ["TB_TEMPERATURE"])
        if os.environ.get("TB_TOP_P", "").strip():
            upd["top_p"] = float(os.environ["TB_TOP_P"])
        if os.environ.get("TB_EXTRA_BODY", "").strip():
            upd["extra_body"] = {**(getattr(llm, "extra_body", None) or {}), **json.loads(os.environ["TB_EXTRA_BODY"])}
        if upd:
            llm = llm.model_copy(update=upd)
    return llm


def install_model_hook() -> None:
    """MasDrift agents build their model through get_llm above (in memory only)."""
    global _installed
    if not _installed:
        agent_react.get_llm = get_llm
        _installed = True


def missing_credentials() -> str | None:
    provider = os.environ.get("MAS_LLM_PROVIDER", "openai")
    keys = PROVIDER_KEYS.get(provider)
    if keys is None:
        return f"unknown MAS_LLM_PROVIDER {provider!r}; use one of {sorted(PROVIDER_KEYS)}"
    if any(os.environ.get(k) for k in keys):
        return None
    return (f"MAS_LLM_PROVIDER={provider} needs one of {', '.join(keys)} "
            "(local Ollama/vLLM: any value, e.g. OPENAI_API_KEY=local). Pass --env-file.")


def active_model_description() -> str:
    provider = os.environ.get("MAS_LLM_PROVIDER", "openai")
    model = {"openai": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
             "deepseek": os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
             "google": os.environ.get("GEMINI_MODEL", "gemini-1.5-flash")}.get(provider, "?")
    base = os.environ.get("OPENAI_BASE_URL") if provider == "openai" else None
    return f"{provider}:{model}" + (f"@{base}" if base else "")
