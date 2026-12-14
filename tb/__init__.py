"""TrustBoundary design v3: delegation chains on MasDrift's own hierarchy.

Importing any tb module first puts the MasDrift copy (../masdrift) on the path.
"""
import sys as _sys
from pathlib import Path as _Path

_MASDRIFT = str(_Path(__file__).resolve().parent.parent / "masdrift")
if _MASDRIFT not in _sys.path:
    _sys.path.insert(0, _MASDRIFT)
