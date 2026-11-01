"""Check documented arguments without guessing or coercing supplied values."""
import math


class InvalidArguments(ValueError):
    pass


def check_value(value, schema, path):
    kind = schema.get('type')
    checks = {
        'string': lambda: isinstance(value, str),
        'boolean': lambda: type(value) is bool,
        'integer': lambda: type(value) is int,
        'number': lambda: type(value) is int or (type(value) is float and math.isfinite(value)),
        'float': lambda: type(value) is int or (type(value) is float and math.isfinite(value)),
        'dict': lambda: isinstance(value, dict),
        'object': lambda: isinstance(value, dict),
        'array': lambda: isinstance(value, list),
        'null': lambda: value is None,
    }
    if kind in checks and not checks[kind]():
        raise InvalidArguments(f'{path}: expected {kind}')
    if isinstance(value, float) and not math.isfinite(value):
        raise InvalidArguments(f'{path}: non-finite number')
    if 'enum' in schema and value not in schema['enum']:
        raise InvalidArguments(f'{path}: value outside enum')
    if isinstance(value, list):
        for i, item in enumerate(value):
            check_value(item, schema.get('items', {}), f'{path}[{i}]')
    if isinstance(value, dict):
        for key in schema.get('required', []):
            if key not in value:
                raise InvalidArguments(f'{path}: missing {key}')
        for key, item in value.items():
            props = schema.get('properties', {})
            if schema.get('additionalProperties') is False and key not in props:
                raise InvalidArguments(f'{path}: unknown field {key}')
            check_value(item, props.get(key, {}), f'{path}.{key}')


def validate_calls(calls, documents):
    docs = {doc['name']: doc for doc in documents}
    for call in calls:
        if call.name not in docs:
            raise InvalidArguments(f'Unknown function: {call.name}')
        schema = docs[call.name].get('parameters', {})
        for key in call.arguments:
            if key not in schema.get('properties', {}):
                raise InvalidArguments(f'{call.name}: unknown parameter {key}')
        check_value(call.arguments, {**schema, 'type': 'object'}, call.name)
