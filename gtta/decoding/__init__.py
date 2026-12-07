"""Decoding backend configuration separating official and flexible modes.

`official` preserves the pinned upstream AST/eval decoding behavior with zero
retries, whereas `flexible` enables conservative format recovery, JSON
tool-call parsing, strict schema validation, and bounded repair attempts.
"""
DEFAULTS = {'mode': 'official', 'extract_unique_call_block': True,
            'accept_json_calls': True, 'normalize_bare_json_constants': True,
            'repair_attempts': 0}


def settings(config=None):
    """Validate and normalize decoding options against mode-specific invariants."""
    if config is not None and not isinstance(config, dict):
        raise ValueError('decoding must be an object')
    config = config or {}
    if set(config) - set(DEFAULTS):
        raise ValueError('Unknown decoding options')
    result = {**DEFAULTS, **config}
    if result['mode'] not in ('official', 'flexible'):
        raise ValueError('decoding.mode must be official or flexible')
    for key in ('extract_unique_call_block', 'accept_json_calls', 'normalize_bare_json_constants'):
        if type(result[key]) is not bool:
            raise ValueError(f'decoding.{key} must be boolean')
    if type(result['repair_attempts']) is not int or not 0 <= result['repair_attempts'] <= 2:
        raise ValueError('decoding.repair_attempts must be 0, 1 or 2')
    if result['mode'] == 'official' and result['repair_attempts']:
        raise ValueError('Official mode does not permit repair retries')
    return result
