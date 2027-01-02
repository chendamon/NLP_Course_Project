"""Single-step tool_single_v3 reward adapter. Derived from the existing xLAM scorer. Default partial_v1; no execution."""
import json
import math
import re
from functools import lru_cache

from jsonschema import Draft202012Validator


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError('duplicate JSON key')
        result[key] = value
    return result


def _constant(value):
    raise ValueError('non-finite JSON constant')


def _loads(text):
    value = json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant)
    def finite(x):
        if isinstance(x, float) and not math.isfinite(x):
            raise ValueError('non-finite numeric value')
        if isinstance(x, dict):
            for v in x.values():
                finite(v)
        if isinstance(x, list):
            for v in x:
                finite(v)
    finite(value)
    return value


def equal_value(a, b):
    """JSON structural equality: bool is not a number; strings are not coerced."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_value(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(equal_value(x, y) for x, y in zip(a, b))
    return a == b


@lru_cache(maxsize=16384)
def _reference(ground_truth, tools_json):
    target, tools = _loads(ground_truth), _loads(tools_json)
    if target.get('version') != 1 or target.get('action') not in ('call', 'no_call'):
        raise ValueError('Unsupported reward target')
    if target.get('argument_policy') != 'strict_reference_with_valid_optional_defaults':
        raise ValueError('Unsupported argument policy')
    names = {t['name']: t for t in tools}
    if len(names) != len(tools):
        raise ValueError('Duplicate reference tools')
    if target['action'] == 'no_call':
        if target['calls'] != []:
            raise ValueError('Invalid no-call reference')
        return target, names, None
    if len(target['calls']) != 1:
        raise ValueError('Only single-call targets are supported')
    expected = target['calls'][0]
    schema = names[expected['name']]['parameters']
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    validator.validate(expected['arguments'])
    return target, names, validator


def parse_final(text):
    """Return ('call', object), ('text', string), or ('invalid', None).

    Single initial think block is ignored. Calls must occupy the final output,
    with newlines around JSON as required by the current BFCL QwenFC decoder.
    """
    if not isinstance(text, str) or not text.strip():
        return 'invalid', None
    final = text.strip()
    if final.startswith('<think>'):
        end = final.find('</think>')
        if end < 0 or '<think>' in final[len('<think>'):end]:
            return 'invalid', None
        final = final[end + len('</think>'):].strip()
    if not final or any(s in final for s in ('<think>', '</think>', '<|im_start|>', '<|im_end|>')):
        return 'invalid', None
    if 'tool_call' in final.casefold() or '```' in final:
        match = re.fullmatch(r'<tool_call>\n(.*?)\n</tool_call>', final, flags=re.S)
        if match is None:
            return 'invalid', None
        try:
            call = _loads(match.group(1))
        except (ValueError, RecursionError):
            return 'invalid', None
        if not isinstance(call, dict) or set(call) != {'name', 'arguments'}:
            return 'invalid', None
        if not isinstance(call['name'], str) or not isinstance(call['arguments'], dict):
            return 'invalid', None
        return 'call', call
    # Never reward an unwrapped JSON call as a refusal.
    if final.startswith(('{', '[')) or re.match(r'^[A-Za-z_][\w.]*\s*\(', final):
        return 'invalid', None
    return 'text', final


def _arguments_match(actual, expected, schema):
    props, required = schema.get('properties', {}), set(schema.get('required', []))
    for key in actual.keys() | expected.keys():
        if key in actual and key in expected:
            if not equal_value(actual[key], expected[key]):
                return False
        else:
            spec = props.get(key, {})
            if key in required or 'default' not in spec:
                return False
            supplied = actual[key] if key in actual else expected[key]
            if not equal_value(supplied, spec['default']):
                return False
    return True


def difference_count(a, b):
    """Count differing scalar leaves. Missing subtrees count all their leaves."""
    def leaves(x):
        if isinstance(x, dict): return max(1, sum(leaves(v) for v in x.values()))
        if isinstance(x, list): return max(1, sum(leaves(v) for v in x))
        return 1
    if equal_value(a, b): return 0
    if isinstance(a, dict) and isinstance(b, dict):
        return sum(difference_count(a[k], b[k]) if k in a and k in b else leaves(a[k] if k in a else b[k]) for k in a.keys() | b.keys())
    if isinstance(a, list) and isinstance(b, list):
        return sum(difference_count(x, y) for x, y in zip(a, b)) + sum(leaves(v) for v in a[len(b):]) + sum(leaves(v) for v in b[len(a):])
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)): return max(leaves(a), leaves(b))
    return 1


def compute_score(data_source, solution_str, ground_truth, extra_info=None, reward_mode='partial_v1'):
    """verl custom reward entrypoint. Bad labels fail fast; bad outputs get zero.

    Returns only numeric metrics, compatible with verl reward aggregation.
    No-call success evaluates nonempty final text without a tool call, not truthfulness.
    """
    if data_source != 'tool_single_v3':
        raise ValueError(f'Unexpected data_source: {data_source}')
    if reward_mode not in ('partial_v1', 'binary'):
        raise ValueError('reward_mode must be partial_v1 or binary')
    if not isinstance(extra_info, dict) or not isinstance(extra_info.get('tools_json'), str):
        raise ValueError('Missing extra_info.tools_json')
    target, tools, validator = _reference(ground_truth, extra_info['tools_json'])
    result = dict(score=0.0, exact_match=0.0, parse_ok=0.0, tool_correct=0.0,
                  schema_valid=0.0, no_call_correct=0.0, partial_match=0.0)
    kind, payload = parse_final(solution_str)
    if kind == 'invalid':
        return result
    result['parse_ok'] = 1.0
    if target['action'] == 'no_call':
        if kind == 'text':
            result.update(score=1.0, exact_match=1.0, no_call_correct=1.0)
        return result
    if kind != 'call' or payload['name'] != target['calls'][0]['name']:
        return result
    result['tool_correct'] = 1.0
    actual = payload['arguments']
    try:
        valid = validator.is_valid(actual)
    except (RecursionError, ValueError):
        valid = False
    if not valid:
        result['score'] = 0.0
        return result
    result['schema_valid'] = 1.0
    expected = target['calls'][0]['arguments']
    if _arguments_match(actual, expected, tools[payload['name']]['parameters']):
        result.update(score=1.0, exact_match=1.0)
    elif reward_mode == 'partial_v1':
        left, right = dict(actual), dict(expected)
        schema = tools[payload['name']]['parameters']
        for key, spec in schema.get('properties', {}).items():
            if key not in schema.get('required', []) and 'default' in spec:
                left.setdefault(key, spec['default'])
                right.setdefault(key, spec['default'])
        if difference_count(left, right) == 1:
            result['score'] = .3
            result['partial_match'] = 1.0
    return result
