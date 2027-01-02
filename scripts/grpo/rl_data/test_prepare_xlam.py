import copy
import unittest

from prepare_xlam import TextIndex, annotation_schema, normalize_tool, validate_record


class PreparationTests(unittest.TestCase):
    def tool(self):
        return {'name': 'lookup', 'description': 'Look up the requested item by identifier.',
                'parameters': {'item_id': {'type': 'int', 'default': 7},
                               'locale': {'type': 'str, optional', 'default': 'en'}}}

    def test_example_default_does_not_make_required_optional(self):
        p = normalize_tool(self.tool())['parameters']
        self.assertEqual(p['required'], ['item_id'])
        self.assertNotIn('default', p['properties']['item_id'])
        self.assertEqual(p['properties']['locale']['default'], 'en')

    def test_nested_lists_and_union(self):
        s = annotation_schema('List[Union[int, float]]')
        self.assertEqual(s['items']['anyOf'], [{'type': 'integer'}, {'type': 'number'}])

    def test_unsupported_callable(self):
        with self.assertRaises(ValueError):
            annotation_schema('Callable[[float], float]')

    def test_missing_required_and_extra_argument(self):
        row = {'id': 1, 'query': 'Look up item 8.', 'tools': [self.tool()],
               'answers': [{'name': 'lookup', 'arguments': {}}]}
        with self.assertRaisesRegex(ValueError, 'reference_schema_mismatch'):
            validate_record(row)
        row['answers'][0]['arguments'] = {'item_id': 8, 'unexpected': 1}
        with self.assertRaisesRegex(ValueError, 'reference_schema_mismatch'):
            validate_record(row)
        row['answers'][0]['arguments'] = {'item_id': 8}
        self.assertEqual(validate_record(row)['calls'], row['answers'])

    def test_boolean_is_not_integer(self):
        row = {'id': 1, 'query': 'Look up item 8.', 'tools': [self.tool()],
               'answers': [{'name': 'lookup', 'arguments': {'item_id': True}}]}
        with self.assertRaisesRegex(ValueError, 'reference_schema_mismatch'):
            validate_record(row)

    def test_duplicate_names(self):
        row = {'id': 1, 'query': 'Look up item 8.', 'tools': [self.tool(), self.tool()],
               'answers': [{'name': 'lookup', 'arguments': {'item_id': 8}}]}
        with self.assertRaisesRegex(ValueError, 'duplicate_tool_name'):
            validate_record(row)

    def test_number_only_rewrites_excluded(self):
        i = TextIndex()
        i.add('Calculate the factorial of 15.')
        self.assertTrue(i.contains('calculate the factorial of 30!'))
        self.assertFalse(i.contains('Fetch the rainfall forecast for Rome.'))

    def test_near_duplicate_exclusion(self):
        i = TextIndex()
        q = 'Please retrieve the full daily forecast for the next seven days for the city of Madrid including all available measurements and weather conditions'
        i.add(q)
        self.assertTrue(i.contains(q + ' today'))


if __name__ == '__main__':
    unittest.main()
