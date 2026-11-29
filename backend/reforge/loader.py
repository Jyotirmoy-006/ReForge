"""
ReForge – factory.json and event JSON loader.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import TypeAdapter

from reforge.models import DisruptionEvent, Factory

_EVENT_ADAPTER = TypeAdapter(DisruptionEvent)


def load_factory(path: str | Path) -> Factory:
    """Load and validate a Factory from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Factory.model_validate(data)


def load_event(path: str | Path) -> DisruptionEvent:
    """Load and validate a DisruptionEvent (MachineBreakdown or RushOrder) from JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return _EVENT_ADAPTER.validate_python(data)
