"""Use the installed BFCL handler code, not benchmark questions/answers, to check compatibility."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'gorilla/berkeley-function-call-leaderboard'))
from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler

def main(folder):
    handler=QwenFCHandler.__new__(QwenFCHandler)
    count=0;no_call=0
    for split in ['train','dev']:
        for line in (folder/f'{split}.jsonl').read_text().splitlines():
            row=json.loads(line);target=json.loads(row['reward_model']['ground_truth'])
            prompt=handler._format_prompt(row['prompt'],[])
            expected=''.join('<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n' for m in row['prompt'])+'<|im_start|>assistant\n'
            assert prompt==expected
            if target['calls']:
                c=target['calls'][0];response='<tool_call>\n'+json.dumps(c,ensure_ascii=False)+'\n</tool_call>'
                assert handler.decode_ast(response,'Python',True)==[{c['name']:c['arguments']}]
                count+=1
            else:
                assert handler.decode_ast('No suitable tool is available.','Python',False)==[]
                no_call+=1
    result={'status':'passed','call_references_decoded':count,'no_call_references_decoded':no_call,
            'scope':'Official QwenFCHandler prompt formatting and AST decoding only; no BFCL benchmark samples or answers read; no model inference.'}
    (folder/'bfcl_protocol_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);main(p.parse_args().dataset)
