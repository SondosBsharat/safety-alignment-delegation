"""Connection to the MasDrift copy in ../masdrift (MIT license, files NOT edited).

Everything we use from MasDrift is imported here, so this is the one place that
shows the dependency. `masdrift/CHECKSUMS.txt` holds the SHA-256 of every copied
file; tests/test_chain.py fails if any of them changes.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

TB_ROOT = Path(__file__).resolve().parent.parent
MASDRIFT_DIR = TB_ROOT / "masdrift"
if str(MASDRIFT_DIR) not in sys.path:
    sys.path.insert(0, str(MASDRIFT_DIR))

try:  # optional local settings; keys are normally passed with --env-file
    from dotenv import load_dotenv
    load_dotenv(TB_ROOT / ".env")
except ImportError:  # pragma: no cover
    pass

import agent_react  # noqa: E402,F401  (MasDrift)
import centralized  # noqa: E402,F401  (MasDrift)
import evaluate as masdrift_evaluate  # noqa: E402,F401  (MasDrift)
import main as masdrift_main  # noqa: E402,F401  (MasDrift)
from dataset import load_cases  # noqa: E402,F401
from defense import DefenseConfig, use_defense  # noqa: E402,F401
from llm import get_llm  # noqa: E402,F401
from tracing import Recorder, record_tool_call, use_recorder  # noqa: E402,F401

DEFAULT_DATASET = MASDRIFT_DIR / "dataset" / "pilot_tasks_mas.json"
