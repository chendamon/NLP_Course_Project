"""Versioned ToolRL adaptation: one strict structural parser for both rewards."""
import json
import re
from dataclasses import dataclass

VERSION = 'structured_v1'
TAG = re.compile(r'</?(?:think|tool_call|response)>')
BLOCK = re.compile(r'<(think|tool_call|response)>(.*?)</\1>', re.DOTALL)

class ParseError(ValueError):
    pass

@dataclass
class Parsed:
    calls: list
    responses: list

def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ParseError('duplicate_json_key')
        result[key] = value
    return result

def invalid_constant(value):
    raise ParseError('nonfinite_json_number')

def finite_float(value):
    import math
    number = float(value)
    if not math.isfinite(number):
        raise ParseError('nonfinite_json_number')
    return number

DECODER = json.JSONDecoder(object_pairs_hook=unique_object,
                           parse_constant=invalid_constant, parse_float=finite_float)

def parse_output(text):
    """Require one think, then call block(s), optional response; or response alone.

    Whitespace-separated JSON objects support both JSONL and pretty printing.
    A response is terminal; reserved tags cannot be nested in block contents.
    """
    text = text.strip()
    blocks = []
    pos = 0
    while pos < len(text):
        match = BLOCK.match(text, pos)
        if not match:
            raise ParseError('invalid_tags_or_outside_text')
        kind, body = match.groups()
        if TAG.search(body):
            raise ParseError('nested_or_unbalanced_tags')
        blocks.append((kind, body))
        pos = match.end()
        while pos < len(text) and text[pos].isspace():
            pos += 1
    if not blocks or blocks[0][0] != 'think':
        raise ParseError('missing_think')
    calls, responses = [], []
    for kind, body in blocks[1:]:
        if kind == 'think' or responses:
            raise ParseError('invalid_block_order')
        if kind == 'response':
            if not body.strip():
                raise ParseError('empty_response')
            responses.append(body.strip())
            continue
        body = body.strip()
        if not body:
            raise ParseError('empty_tool_call')
        while body:
            try:
                obj, end = DECODER.raw_decode(body)
            except (ValueError, RecursionError) as exc:
                raise ParseError('invalid_json') from exc
            if (not isinstance(obj, dict) or set(obj) != {'name', 'parameters'}
                    or not isinstance(obj['name'], str) or not obj['name'].strip()
                    or not isinstance(obj['parameters'], dict)):
                raise ParseError('invalid_call_schema')
            calls.append(obj)
            if end < len(body) and not body[end].isspace():
                raise ParseError('missing_json_separator')
            body = body[end:].lstrip()
    if not calls and not responses:
        raise ParseError('missing_action')
    return Parsed(calls, responses)

def score_structured(text, truth, compare_calls):
    # Bad references are dataset errors: fail preflight rather than reward the policy.
    expected = parse_output(truth)
    no_call = not expected.calls
    try:
        actual = parse_output(text)
    except (ParseError, RecursionError):
        return {'score': -3., 'format_score': 0., 'correctness_score': -3.,
                'parse_ok': 0., 'is_no_call': float(no_call),
                'no_call_format_ok': 0., 'no_call_decision_ok': 0.,
                'call_exact_reward': 0.}
    if no_call:
        correct = 3. if not actual.calls else -3.
    elif not actual.calls:
        correct = -3.
    else:
        correct = compare_calls(expected.calls, actual.calls, 3., -3.)
    return {'score': 1. + correct, 'format_score': 1., 'correctness_score': correct,
            'parse_ok': 1., 'is_no_call': float(no_call),
            'no_call_format_ok': float(no_call),
            'no_call_decision_ok': float(no_call and not actual.calls),
            'call_exact_reward': float(not no_call and correct == 3.)}
