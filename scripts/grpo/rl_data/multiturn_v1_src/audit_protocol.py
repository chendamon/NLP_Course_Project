"""Full corpus audit against the installed, unmodified official BFCL Qwen handler.
Run with the bfcl environment; consumes handler code, not benchmark task content.
"""
import os
import argparse,hashlib,json,sys
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer
from protocol import VERSION,parse_output
ROOT=Path(__file__).resolve().parents[2];SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'gorilla/berkeley-function-call-leaderboard'))
from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler

def read(p):return [json.loads(line) for line in p.open() if line.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);a=p.parse_args();data=a.data.resolve()
    validation=json.loads((data/'validation.json').read_text())
    assert validation['status']=='passed', 'Run validate.py before the protocol audit'
    handler=object.__new__(QwenFCHandler)
    tok=AutoTokenizer.from_pretrained(os.environ.get("GRPO_BASE_MODEL", "Qwen/Qwen3-1.7B"),local_files_only=True)
    from importlib.util import spec_from_file_location,module_from_spec
    spec=spec_from_file_location('single_reward',ROOT/'rl_data/rebuild_v3/reward.py');reward=module_from_spec(spec);spec.loader.exec_module(reward)
    counts=Counter();files=[data/'validation.json',data/'report.json']
    for split in ['train','dev','test']:
        single={}
        f=data/'retention'/f'{split}.jsonl'
        if f.exists():single={r['extra_info']['index']:r for r in read(f)}
        for row in read(data/'sft'/f'{split}.jsonl'):
            kind,calls=parse_output(row['response']);assert kind!='invalid',row['id']
            official=handler._extract_tool_calls(row['response'])
            expected=calls if kind=='call' else []
            assert official==expected,(row['id'],official,expected)
            if kind=='call':
                ast=handler.decode_ast(row['response'],'Python',True)
                assert ast==[{c['name']:c['arguments']} for c in calls],row['id']
                execution=handler.decode_execute(row['response'],True)
                assert len(execution)==len(calls),row['id']
            counts[f'{split}_{kind}_targets']+=1
            # Every previous assistant turn must also obey the same protocol.
            for message in row['prompt_messages']:
                if message['role']=='assistant':
                    pk,pv=parse_output(message['content']);assert pk!='invalid',row['id']
                    assert handler._extract_tool_calls(message['content'])==(pv if pk=='call' else []),row['id']
            if row['kind']=='retention':
                r=single[row['scenario_id'].removeprefix('retention-')]
                scored=reward.compute_score(r['data_source'],row['response'],r['reward_model']['ground_truth'],r['extra_info'])
                assert scored['score']==1 and scored['exact_match']==1,(row['id'],scored)
                counts['retention_gold_reward_one']+=1
        files += [data/f'sft/{split}.parquet',data/f'sft/{split}.jsonl',data/f'sft/{split}_conversations.jsonl',data/f'scenarios/{split}.jsonl',data/f'rl/{split}.parquet',data/f'rl/{split}.jsonl']
        if single:files += [data/f'retention/{split}.parquet',data/f'retention/{split}.jsonl']
    prompt=tok.apply_chat_template([{'role':'user','content':'Test'}],tokenize=False,add_generation_prompt=True,enable_thinking=True)
    assert prompt.endswith('<|im_start|>assistant\n')
    handler_path=ROOT/'gorilla/berkeley-function-call-leaderboard/bfcl_eval/model_handler/local_inference/qwen_fc.py'
    code=[handler_path,SRC/'audit_protocol.py',SRC/'validate.py',SRC/'protocol.py',SRC/'runtime.py',SRC/'context.py',SRC/'sft_dataset.py',ROOT/'rl_training/multiturn_v1/core.py',ROOT/'rl_data/rebuild_v3/reward.py']
    report={'status':'passed','protocol':VERSION,'official_handler':str(handler_path),'counts':dict(counts),'assistant_generation_prefix':'<|im_start|>assistant\\n','all_targets_and_assistant_history_checked':True,
            'data_sha256':{str(f.relative_to(data)):sha(f) for f in files},'code_sha256':{str(f):sha(f) for f in code}}
    (data/'protocol_validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'status':'passed','counts':dict(counts)},indent=2))
if __name__=='__main__':main()
