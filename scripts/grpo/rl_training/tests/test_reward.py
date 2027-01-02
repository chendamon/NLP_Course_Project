import copy
import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tool_reward import compute_score, equal_value


def call(name='lookup', **arguments):
    return '<tool_call>\n' + json.dumps({'name': name, 'arguments': arguments}) + '\n</tool_call>'


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.target = {'version': 1, 'action': 'call', 'calls': [{'name': 'lookup', 'arguments': {'item_id': 7}}], 'argument_policy': 'strict_reference_with_valid_optional_defaults'}
        self.tools = [{'name': 'lookup', 'parameters': {'type': 'object', 'properties': {'item_id': {'type': 'integer'}, 'lang': {'type': 'string', 'default': 'en'}, 'note': {'type': 'string'}}, 'required': ['item_id'], 'additionalProperties': False}}]

    def score(self, text, mode='shaped'):
        return compute_score('xlam_tool_call_v1', text, json.dumps(self.target), {'tools_json': json.dumps(self.tools)}, reward_mode=mode)

    def test_correct(self):
        self.assertEqual(self.score(call(item_id=7))['score'], 1)

    def test_wrong_tool(self):
        self.assertEqual(self.score(call('other', item_id=7))['score'], 0)

    def test_missing_argument(self):
        self.assertEqual(self.score(call())['score'], .1)

    def test_unknown_argument(self):
        self.assertEqual(self.score(call(item_id=7, bogus=3))['score'], .1)

    def test_wrong_type(self):
        for value in ['7', True, None]:
            self.assertEqual(self.score(call(item_id=value))['score'], .1)

    def test_wrong_value(self):
        self.assertEqual(self.score(call(item_id=8))['score'], .3)

    def test_optional_default(self):
        self.assertEqual(self.score(call(item_id=7, lang='en'))['score'], 1)
        self.assertEqual(self.score(call(item_id=7, lang='fr'))['score'], .3)
        self.target['calls'][0]['arguments']['lang'] = 'en'
        self.assertEqual(self.score(call(item_id=7))['score'], 1)

    def test_unverified_optional_extra(self):
        self.assertEqual(self.score(call(item_id=7, note='anything'))['score'], .3)

    def test_binary_mode(self):
        for text in [call(), call(item_id=8), call('other', item_id=7)]:
            self.assertEqual(self.score(text, 'binary')['score'], 0)
        self.assertEqual(self.score(call(item_id=7), 'binary')['score'], 1)

    def test_thinking_ignored(self):
        text = '<think>Maybe ' + call('other', item_id=3) + '</think>\n' + call(item_id=7)
        self.assertEqual(self.score(text)['score'], 1)

    def test_unfinished_or_empty_thinking(self):
        for text in ['<think>still thinking', '<think>done</think>', '</think>' + call(item_id=7)]:
            self.assertEqual(self.score(text)['score'], 0)

    def test_multiple_calls_zero(self):
        self.assertEqual(self.score(call(item_id=7) + '\n' + call(item_id=7))['score'], 0)

    def test_reject_duplicate_json_keys(self):
        text = '<tool_call>\n{"name":"other","name":"lookup","arguments":{"item_id":7}}\n</tool_call>'
        self.assertEqual(self.score(text)['score'], 0)

    def test_nonfinite(self):
        for value in ['NaN', 'Infinity', '1e999']:
            text = '<tool_call>\n{"name":"lookup","arguments":{"item_id":' + value + '}}\n</tool_call>'
            self.assertEqual(self.score(text)['score'], 0)

    def test_bad_shapes(self):
        for obj in [[], {'name': 'lookup', 'arguments': []}, {'name': 'lookup', 'arguments': {'item_id': 7}, 'extra': True}]:
            self.assertEqual(self.score('<tool_call>\n' + json.dumps(obj) + '\n</tool_call>')['score'], 0)

    def test_no_call(self):
        self.target.update(action='no_call', calls=[])
        self.assertEqual(self.score('No suitable tool is available.')['score'], 1)
        self.assertEqual(self.score('<think>Check tools.</think>\nNo suitable tool.')['score'], 1)
        for text in ['', ' ', '<think>unfinished', call(item_id=7), 'lookup(item_id=7)', '{"name":"lookup","arguments":{"item_id":7}}', '<tool_call>broken', '```python\nlookup(7)\n```']:
            self.assertEqual(self.score(text)['score'], 0, repr(text))

    def test_final_prose_not_call(self):
        self.assertEqual(self.score('The answer is 7.')['score'], 0)

    def test_strict_bfcl_newlines(self):
        text = call(item_id=7).replace('\n', '')
        self.assertEqual(self.score(text)['score'], 0)

    def test_non_json_python_not_executed(self):
        self.assertEqual(self.score("<tool_call>\n__import__('os').system('echo unsafe')\n</tool_call>")['score'], 0)

    def test_reference_error_fails_fast(self):
        self.target['calls'][0]['arguments']['item_id'] = 'wrong-type'
        with self.assertRaises(Exception):
            self.score(call(item_id=7))

    def test_nested_equality(self):
        self.assertTrue(equal_value({'x': [1, {'a': 2}]}, {'x': [1.0, {'a': 2}]}))
        self.assertFalse(equal_value({'x': [True]}, {'x': [1]}))
        self.assertFalse(equal_value([1, 2], [2, 1]))

    def test_metrics_numeric(self):
        self.assertTrue(all(isinstance(v, float) for v in self.score(call(item_id=7)).values()))


if __name__ == '__main__':
    unittest.main()
