"""Serializable parse results shared between flexible decoding and episode logs.

Structured status values distinguish valid tool calls (`calls`), intentional
stops (`explicit_stop`, `text_only_end`, `empty_response`), syntax failures
(`format_error`), and schema mismatches (`invalid_arguments`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Call:
    """Normalized function call with validated Python-literal keyword arguments."""
    name: str
    arguments: dict[str, Any]

    def render(self):
        """Render as a canonical Python call string for `multi_turn_utils` execution."""
        return f"{self.name}({', '.join(f'{k}={v!r}' for k, v in self.arguments.items())})"


@dataclass
class DecodeResult:
    """Structured outcome of `flexible.decode`, recording applied format normalizations."""
    status: str
    calls: list[Call] = field(default_factory=list)
    transformations: list[str] = field(default_factory=list)
    error: str | None = None
    detail: str | None = None

    def execution_calls(self):
        """Return canonical call strings ready for simulator execution and grading."""
        return [call.render() for call in self.calls]
