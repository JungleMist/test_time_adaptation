"""Official decoding backend delegating directly to the pinned upstream parser.

Preserves exact upstream `decode_calls` semantics (including `eval` on `BinOp`
and dropping positional args) without local format repair.
"""
from ..upstream import decode_calls
