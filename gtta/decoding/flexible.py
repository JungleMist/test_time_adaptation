"""Conservative format recovery. Never evaluates expressions or executes calls."""
import ast
import json
import re

from .types import Call, DecodeResult
from .validation import InvalidArguments, validate_calls


class FormatError(ValueError):
    pass


def _blocks(text):
    # Scan outer arrays only, respecting quoted strings and escapes inside them.
    blocks = []
    start = None
    depth = 0
    quote = None
    escaped = False
    for i, ch in enumerate(text):
        if start is None:
            if ch == '[':
                start, depth = i, 1
            continue
        if quote:
            if escaped:
                escaped = False
            elif ch == '\\':
                escaped = True
            elif ch == quote:
                quote = None
        elif ch in ('"', "'"):
            quote = ch
        elif ch == '[':
            depth += 1
        elif ch == ']':
            depth -= 1
            if depth == 0:
                blocks.append(text[start:i + 1])
                start = None
    if start is not None:
        raise FormatError('Unclosed call block')
    return blocks


def _literal(node, transformations, normalize):
    if isinstance(node, ast.Name) and normalize and node.id in ('true', 'false', 'null'):
        transformations.append('json_constant')
        return {'true': True, 'false': False, 'null': None}[node.id]
    if isinstance(node, ast.List):
        return [_literal(n, transformations, normalize) for n in node.elts]
    if isinstance(node, ast.Dict):
        if any(k is None for k in node.keys):
            raise FormatError('Dictionary unpacking is unsupported')
        return {_literal(k, transformations, normalize): _literal(v, transformations, normalize)
                for k, v in zip(node.keys, node.values)}
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError) as exc:
        raise FormatError('Arguments must be literals; quote file names and paths') from exc


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise FormatError(f'Duplicate JSON field: {key}')
        result[key] = value
    return result


def _parse(text, changes, options):
    if options['accept_json_calls']:
        try:
            value = json.loads(text, object_pairs_hook=_unique_object)
        except ValueError:
            value = None
        if isinstance(value, (dict, list)) and value:
            rows = value if isinstance(value, list) else [value]
            if all(isinstance(row, dict) for row in rows):
                calls = []
                for row in rows:
                    if set(row) - {'name', 'arguments', 'parameters'} or 'name' not in row:
                        raise FormatError('Expected JSON name and arguments/parameters')
                    if 'arguments' in row and 'parameters' in row:
                        raise FormatError('Ambiguous JSON arguments')
                    args = row.get('arguments', row.get('parameters', {}))
                    if not isinstance(row['name'], str) or not isinstance(args, dict):
                        raise FormatError('JSON name must be string and arguments must be object')
                    calls.append(Call(row['name'], args))
                changes.append('json_calls')
                return calls
    tree = ast.parse(text, mode='eval').body
    nodes = tree.elts if isinstance(tree, ast.List) else [tree]
    calls = []
    for node in nodes:
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            raise FormatError('Expected direct function calls, not strings or objects')
        if node.args or any(k.arg is None for k in node.keywords):
            raise FormatError('Use named arguments without unpacking')
        if len({k.arg for k in node.keywords}) != len(node.keywords):
            raise FormatError('Duplicate argument')
        calls.append(Call(node.func.id, {k.arg: _literal(k.value, changes,
                          options['normalize_bare_json_constants']) for k in node.keywords}))
    return calls


def decode(text, documents, options):
    text = text.strip()
    if not text:
        return DecodeResult('empty_response')
    changes = []
    fenced = re.fullmatch(r'```[\w-]*\s*\n?(.*?)\s*```', text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
        changes.append('code_fence')
    try:
        try:
            calls = _parse(text, changes, options)
        except (SyntaxError, ValueError, TypeError):
            # Never salvage an inner array from malformed explicit structured output.
            if text.startswith(('[', '{')):
                raise
            blocks = _blocks(text)
            if len(blocks) > 1:
                return DecodeResult('format_error', error='ambiguous_blocks',
                                    detail='Multiple independent call blocks; emit only the next call')
            if blocks:
                if not options['extract_unique_call_block']:
                    raise FormatError('Surrounding text is disabled')
                changes.clear()
                changes.append('unique_call_block')
                calls = _parse(blocks[0], changes, options)
            elif text == '###STOP':
                return DecodeResult('explicit_stop')
            elif not re.match(r'^\w+\s*\(', text):
                return DecodeResult('text_only_end')
            else:
                raise
        if not calls:
            return DecodeResult('explicit_stop', transformations=changes)
        validate_calls(calls, documents)
        return DecodeResult('calls', calls, list(dict.fromkeys(changes)))
    except InvalidArguments as exc:
        return DecodeResult('invalid_arguments', transformations=changes,
                            error='schema_validation', detail=str(exc))
    except (SyntaxError, ValueError, TypeError, RecursionError) as exc:
        return DecodeResult('format_error', transformations=changes,
                            error=type(exc).__name__, detail=str(exc))
