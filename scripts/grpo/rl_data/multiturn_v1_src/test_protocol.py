import json,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / "gorilla/berkeley-function-call-leaderboard"))
from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
from protocol import format_call,parse_output,validate_target

class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.call={'name':'service.find','arguments':{'label':'item'}}
        self.handler=object.__new__(QwenFCHandler)
    def test_canonical_call_reaches_official_ast_and_execution(self):
        s=format_call(self.call)
        self.assertEqual(self.handler._extract_tool_calls(s),[self.call])
        self.assertEqual(self.handler.decode_ast(s,'Python',True),[{'service.find':{'label':'item'}}])
        self.assertEqual(len(self.handler.decode_execute(s,True)),1)
    def test_multiple_calls_and_unicode(self):
        calls=[self.call,{'name':'other','arguments':{'value':'中文'}}]
        s='\n'.join(map(format_call,calls))
        self.assertEqual(parse_output(s),('call',calls));self.assertEqual(self.handler._extract_tool_calls(s),calls)
    def test_previous_bad_target_is_rejected(self):
        s='<tool_call>'+json.dumps(self.call)+'</tool_call>'
        self.assertEqual(self.handler._extract_tool_calls(s),[])
        self.assertEqual(parse_output(s)[0],'invalid')
        with self.assertRaises(ValueError):validate_target(s)
    def test_mixed_valid_and_invalid_calls_cannot_partially_execute(self):
        s=format_call(self.call)+'\n<tool_call>{"name":"bad","arguments":{}}</tool_call>'
        self.assertEqual(parse_output(s)[0],'invalid')
    def test_duplicate_keys_nonfinite_unclosed_thinking_rejected(self):
        for s in ['<tool_call>\n{"name":"a","name":"b","arguments":{}}\n</tool_call>',
                  '<tool_call>\n{"name":"a","arguments":{"x":1e999}}\n</tool_call>',
                  '<think>\n'+format_call(self.call),'{"name":"a","arguments":{}}']:
            self.assertEqual(parse_output(s)[0],'invalid')
    def test_text_and_closed_thinking(self):
        self.assertEqual(parse_output('Please provide an ID.')[0],'text')
        self.assertEqual(parse_output('<think>\n\n</think>\n\n'+format_call(self.call)),('call',[self.call]))

if __name__=='__main__':unittest.main()
