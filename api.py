"""
ASGI entry when running ``uvicorn api:app`` from the repository root.

``app/api.py`` uses flat imports (``from db import``) and expects ``app/`` on
``sys.path``. The Docker image copies ``app/*`` to ``/app``, so there the real
``api.py`` is top-level; this shim is only used in a checkout layout.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent
_inner = _root / "app" / "api.py"

if _inner.is_file():
    _app_dir = str(_root / "app")
    if _app_dir not in sys.path:
        sys.path.insert(0, _app_dir)
    _spec = importlib.util.spec_from_file_location("_pacca_doc_store_api_impl", _inner)
    if _spec is None or _spec.loader is None:
        raise ImportError(f"Cannot load API module from {_inner}")
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    app = _mod.app
else:
    raise ImportError(
        "Expected app/api.py next to this file. "
        "If you are in a flat layout (e.g. Docker /app), use the api.py from that tree."
    )
