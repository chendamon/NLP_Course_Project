import os
import copy
import unittest
from transformers import AutoTokenizer
from context import Archive, ContextManager, ContextBudgetError, dumps
from environment import Environment, DOMAINS
from scenarios import make_group
from runtime import Episode, oracle, run_model
from protocol import format_call


class InteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t=AutoTokenizer.from_pretrained(os.environ.get("GRPO_BASE_MODEL", "Qwen/Qwen3-1.7B"),local_files_only=True)
        cls.scenarios={s['mode']:s for s in make_group('train',2)}

    def test_gold_rollout_all_modes(self):
        for s in self.scenarios.values():
            with self.subTest(mode=s['mode']):
                e=oracle(s,self.t);self.assertEqual(e.completed,3);self.assertTrue(e.success);self.assertEqual(e.reward,1)

    def test_premature_end_has_no_reward(self):
        e=Episode(self.scenarios['lookup'],self.t);e.respond('Done.');self.assertFalse(e.success);self.assertEqual(e.reward,0)

    def test_pause_does_not_advance_on_unrelated_text(self):
        for mode in ['clarify','tool_restore']:
            e=Episode(self.scenarios[mode],self.t);e.respond('Done.');self.assertEqual(e.failure,'incorrect_pause');self.assertEqual(e.reward,0)

    def test_no_guessing_through_missing_information(self):
        s=self.scenarios['clarify'];e=Episode(s,self.t);r=s['initial_state']['records'][s['target_id']];d=DOMAINS[s['domain']]
        e.respond(format_call({'name':s['namespace']+'_'+d['update'],'arguments':{'id':r['id'],'expected_version':r['version'],'value':s['goals'][0]['value'],'confirmation_code':r['confirmation_code']}}))
        self.assertEqual(e.env.records,s['initial_state']['records']);self.assertEqual(e.violations,1)
        e.respond('Which profile should I use?');self.assertEqual(e.reward,0)

    def test_missing_tool_and_bad_schema_do_not_mutate(self):
        s=self.scenarios['tool_restore'];e=Environment(s,Archive());before=copy.deepcopy(e.records)
        self.assertEqual(e.execute('imaginary_tool',{})['error'],'tool_unavailable')
        self.assertEqual(e.execute(s['namespace']+'_inspect',{'id':s['target_id'],'extra':'bad'})['error'],'invalid_arguments')
        self.assertEqual(e.records,before)

    def test_wrong_version_and_skipped_precondition(self):
        s=self.scenarios['lookup'];e=Environment(s,Archive());r=e.records[s['target_id']];d=DOMAINS[s['domain']]
        self.assertEqual(e.execute(s['namespace']+'_'+d['finish'],{'id':r['id'],'expected_version':r['version']})['error'],'not_prepared')
        self.assertEqual(e.execute(s['namespace']+'_'+d['update'],{'id':r['id'],'expected_version':r['version']+1,'value':s['goals'][0]['value'],'confirmation_code':r['confirmation_code']})['error'],'version_conflict')
        self.assertEqual(e.records,s['initial_state']['records'])

    def test_mutating_another_record_invalidates_goal(self):
        s=self.scenarios['lookup'];ep=oracle(s,self.t)
        other=next(r for r in ep.env.records if r!=s['target_id']);ep.env.records[other]['value']='wrong'
        self.assertFalse(ep.env.check_goal(s['goals'][-1]['value'],s['goals'][-1]['status'])['success'])
        ep.success=False;self.assertEqual(ep.reward,0)

    def test_lossless_large_observation(self):
        a=Archive();cm=ContextManager(self.t,a);value={'audit':[{'n':i,'text':'routine information '*20} for i in range(2500)]+[{'confirmation_code':'last-secret-code'}]}
        self.assertGreater(len(self.t.encode(dumps(value),add_special_tokens=False)),40960)
        public=cm.observation(value);p=__import__('json').loads(public)
        self.assertTrue(p['archived']);self.assertLess(len(self.t.encode(public)),1800)
        page=a.read(p['ref'],'audit',-1,1);self.assertEqual(page['items'],[{'confirmation_code':'last-secret-code'}])
        self.assertEqual(a.data[p['ref']],value)

    def test_overflow_history_is_archived_by_whole_turn(self):
        a=Archive();cm=ContextManager(self.t,a,input_budget=4096)
        old=[{'role':'user','content':'Earlier request: preserve record Q17.'},{'role':'assistant','content':'<tool_call>{"name":"read","arguments":{}}</tool_call>'},{'role':'tool','content':'historical record observation '*20000},{'role':'assistant','content':'Verified.'}]
        messages=[{'role':'system','content':'Use context_read to recover earlier messages.'}]+old+[{'role':'user','content':'Continue with the same record.'}]
        self.assertGreater(cm.count(messages),40960)
        fitted=cm.fit(messages);self.assertLessEqual(cm.count(fitted),4096)
        ref=__import__('json').loads(fitted[1]['content'])['conversation_archive'];self.assertEqual(a.data[ref],old)
        self.assertEqual(a.read(ref,'0.content',0,16,char_limit=16)['items'],'Earlier request:')
        self.assertEqual(fitted[-1],messages[-1])

    def test_uncompressible_request_never_reaches_model(self):
        s=copy.deepcopy(self.scenarios['lookup']);s['initial_user']='word '*50000;calls=[]
        e=run_model(s,self.t,lambda req:calls.append(req) or 'Done')
        self.assertEqual(calls,[]);self.assertEqual(e.failure,'context_budget_guard')

    def test_non_string_call_name_is_controlled_failure(self):
        e=Episode(self.scenarios['lookup'],self.t)
        e.respond('<tool_call>{"name":{},"arguments":{}}</tool_call>')
        self.assertEqual(e.failure,'invalid_call_format');self.assertEqual(e.reward,0)

    def test_tool_restoration_visible_at_correct_time(self):
        s=self.scenarios['tool_restore'];e=oracle(s,self.t)
        self.assertEqual(e.full_messages[0]['content'],e.decisions[0]['prompt_messages'][0]['content'])
        updates=[m for m in e.full_messages[1:] if m['role']=='system']
        self.assertEqual(len(updates),1)
        self.assertTrue(updates[0]['content'].startswith('Tool availability update.'))

    def test_archived_string_has_useful_pagination(self):
        a=Archive();s='x'*5000+'ENDING';ref=a.put({'text':s})
        page=a.read(ref,'text',-1030,char_limit=1030)
        self.assertEqual(page['items'],s[-1030:]);self.assertIsNone(page['next_offset'])

    def test_active_turn_compaction_preserves_request_and_latest_exchange(self):
        a=Archive();cm=ContextManager(self.t,a,input_budget=2048)
        messages=[{'role':'system','content':'Use archived observations when needed.'},{'role':'user','content':'Update object O17 and verify the result.'}]
        for i in range(24):
            messages += [{'role':'assistant','content':'<tool_call>{"name":"read","arguments":{}}</tool_call>'},{'role':'tool','content':('old observation '*2500 if i<23 else 'latest observation O17 '*20)}]
        self.assertGreater(cm.count(messages),40960)
        fitted=cm.fit(messages)
        self.assertEqual(fitted[1],messages[1]);self.assertEqual(fitted[-2:],messages[-2:])
        ref=__import__('json').loads(fitted[2]['content'])['active_turn_archive']
        self.assertEqual(a.data[ref],messages[2:-2]);self.assertEqual(cm.fit(fitted),fitted)

    def test_missing_newlines_cannot_execute_or_earn_reward(self):
        e=Episode(self.scenarios['lookup'],self.t);before=copy.deepcopy(e.env.records)
        e.completed=1
        e.respond('<tool_call>{"name":"anything","arguments":{}}</tool_call>')
        self.assertEqual(e.failure,'invalid_call_format');self.assertEqual(e.reward,0)
        self.assertEqual(e.env.records,before);self.assertEqual(e.trace,[])

    def test_mixed_format_calls_are_rejected_before_any_execution(self):
        s=self.scenarios['lookup'];e=Episode(s,self.t)
        good=format_call({'name':s['namespace']+'_inspect','arguments':{'id':s['target_id']}})
        e.respond(good+'\n<tool_call>{"name":"bad","arguments":{}}</tool_call>')
        self.assertEqual(e.failure,'invalid_call_format');self.assertEqual(e.trace,[])

    def test_invalid_budget(self):
        with self.assertRaises(ContextBudgetError):ContextManager(self.t,Archive(),input_budget=40000,output_budget=2048)


if __name__=='__main__':unittest.main()
