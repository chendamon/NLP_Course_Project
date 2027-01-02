"""Boundary checks for graded signals, strict formatting, and no-call behavior."""
import copy
import json
import unittest
from reward import compute_score, difference_count
from augment import semantic_args


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.schema={'type':'object','properties':{'a':{'type':'integer'},'b':{'type':'string'},
            'options':{'type':'object','properties':{'x':{'type':'integer'},'y':{'type':'integer'}},'required':['x','y'],'additionalProperties':False},
            'limit':{'type':'integer','default':10}},'required':['a','b','options'],'additionalProperties':False}
        self.call={'name':'run','arguments':{'a':1,'b':'hello','options':{'x':2,'y':3}}}
        self.target={'version':1,'action':'call','calls':[self.call],'argument_policy':'strict_reference_with_valid_optional_defaults'}

    def score(self,call=None,text=None,no_call=False,mode='partial_v1'):
        if text is None:text='<tool_call>\n'+json.dumps(call or self.call)+'\n</tool_call>'
        target=copy.deepcopy(self.target)
        if no_call:target.update(action='no_call',calls=[])
        return compute_score('tool_single_v3',text,json.dumps(target),
            {'tools_json':json.dumps([{'name':'run','parameters':self.schema}])},reward_mode=mode)['score']

    def test_exact_and_optional_defaults(self):
        self.assertEqual(self.score(),1)
        c=copy.deepcopy(self.call);c['arguments']['limit']=10
        self.assertEqual(self.score(c),1)

    def test_one_leaf_error_and_two_errors(self):
        c=copy.deepcopy(self.call);c['arguments']['options']['x']=9
        self.assertEqual(self.score(c),.3)
        self.assertEqual(self.score(c,mode='binary'),0)
        c['arguments']['options']['y']=10
        self.assertEqual(self.score(c),0)

    def test_schema_invalid_or_wrong_tool(self):
        c=copy.deepcopy(self.call);c['arguments']['a']='1'
        self.assertEqual(self.score(c),0)
        c=copy.deepcopy(self.call);c['arguments']['extra']=True
        self.assertEqual(self.score(c),0)
        c=copy.deepcopy(self.call);del c['arguments']['a']
        self.assertEqual(self.score(c),0)
        c=copy.deepcopy(self.call);c['name']='other'
        self.assertEqual(self.score(c),0)

    def test_no_call_and_format(self):
        self.assertEqual(self.score(text='Please provide the missing identifier.',no_call=True),1)
        self.assertEqual(self.score(no_call=True),0)
        self.assertEqual(self.score(text='Please provide the missing identifier.'),0)
        for text in ['', '<think>unfinished', '<tool_call>{}</tool_call>',
                     '<tool_call>\n{"name":"run","parameters":{}}\n</tool_call>',
                     '```json\n{}\n```']:
            self.assertEqual(self.score(text=text),0)
            self.assertEqual(self.score(text=text,no_call=True),0)

    def test_difference_count_does_not_hide_subtree_errors(self):
        self.assertEqual(difference_count({'x':{'a':1,'b':2}},{}),2)
        self.assertEqual(difference_count([1,2,3],[1,9,3]),1)
        self.assertEqual(difference_count(True,1),1)

    def test_transform_known_answers(self):
        self.assertEqual(semantic_args('date_resolution',{'id':'a','anchor':'2028-02-28','offset':2})['scheduled_date'],'2028-03-01')
        self.assertEqual(semantic_args('unit_conversion',{'id':'a','minutes':3,'kib':2}),{'session_id':'a','duration_seconds':180,'payload_bytes':2048})
        self.assertEqual(semantic_args('nested_list',{'id':'a','channels':['b','a','b'],'minimum':2})['filter']['channels'],['b','a'])


if __name__=='__main__':unittest.main()
