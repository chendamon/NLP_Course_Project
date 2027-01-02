import io,json,unittest
from unittest.mock import patch
from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
from protocol_canary import assess,run
from run_compare import allocate,evaluation_work

class AutomaticEvaluationTests(unittest.TestCase):
    def test_bad_old_format_is_blocked(self):
        text='<tool_call>{"name":"read","arguments":{}}</tool_call>'
        self.assertTrue(assess(text,QwenFCHandler._extract_tool_calls)['malformed'])
    def test_valid_format_and_mixed_invalid_calls(self):
        text='<tool_call>\n{"name":"read","arguments":{}}\n</tool_call>'
        self.assertEqual(assess(text,QwenFCHandler._extract_tool_calls),{'valid_calls':1,'malformed':False})
        self.assertTrue(assess(text+'<tool_call>{}</tool_call>',QwenFCHandler._extract_tool_calls)['malformed'])
    def test_official_prompt_canary_with_mock_transport(self):
        text='<tool_call>\n{"name":"read","arguments":{}}\n</tool_call>'
        with patch('protocol_canary.urllib.request.build_opener') as build:
            build.return_value.open.side_effect=lambda *a,**k:io.BytesIO(json.dumps({'choices':[{'text':text}]}).encode())
            self.assertEqual(run('/model',1234)['status'],'passed')
        with patch('protocol_canary.urllib.request.build_opener') as build:
            build.return_value.open.side_effect=lambda *a,**k:io.BytesIO(json.dumps({'choices':[{'text':'<tool_call>{}</tool_call>'}]}).encode())
            self.assertEqual(run('/model',1234)['status'],'blocked')
    def test_identical_checkpoint_uses_all_gpus_once(self):
        jobs=[{'category':str(i),'weight':i+1} for i in range(16)]
        for ids in [list(range(8)), list(range(2,8))]:
            with self.subTest(ids=ids):
                split=len(ids)//2
                g={'base':ids[:split],'rl':ids[split:]}
                work=evaluation_work('/same','/same',g,allocate(jobs,len(ids)),True)
                self.assertEqual([x[3] for x in work],ids)
                self.assertTrue(all(x[0]=='base' for x in work))
                self.assertCountEqual([j['category'] for *_,batch in work for j in batch],[j['category'] for j in jobs])
    def test_distinct_checkpoints_each_get_full_suite(self):
        jobs=[{'category':str(i),'weight':i+1} for i in range(16)];g={'base':[0,1,2,3],'rl':[4,5,6,7]}
        work=evaluation_work('/a','/b',g,allocate(jobs,4),False)
        self.assertEqual(len(work),8)
        for label in ['base','rl']:self.assertEqual(sum(len(b) for l,m,i,gpu,b in work if l==label),16)
if __name__=='__main__':unittest.main()
