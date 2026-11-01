"""Serializable parse results; no environment or model dependencies."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Call:
    name: str
    arguments: dict[str, Any]

    def render(self):
        return f"{self.name}({', '.join(f'{k}={v!r}' for k, v in self.arguments.items())})"


@dataclass
class DecodeResult:
    status: str
    calls: list[Call] = field(default_factory=list)
    transformations: list[str] = field(default_factory=list)
    error: str | None = None
    detail: str | None = None

    def execution_calls(self):
        return [call.render() for call in self.calls]
