"""Run under the BFCL environment. Read handler code only, never benchmark entries."""
import os
import sys,hashlib,json
from pathlib import Path
from collections import Counter
from tasks import system,msg,show,single_score,Session
from protocol import VERSION,parse_output
from transformers import AutoTokenizer
from workflows import workflow
from generate import ROOT
import subprocess
SRC=Path(__file__).resolve().parent
DATA=ROOT/'rl_data/tool_multiturn_v2'
REPO=ROOT/'gorilla/berkeley-function-call-leaderboard'
sys.path.insert(0,str(REPO))
from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    handler=object.__new__(QwenFCHandler)
    tok=AutoTokenizer.from_pretrained(os.environ.get("GRPO_BASE_MODEL", "Qwen/Qwen3-1.7B"),local_files_only=True)
    totals=Counter()
    def check(text):
        k,value=parse_output(text)
        assert k!='invalid'
        calls=value if k=='call' else []
        assert handler._extract_tool_calls(text)==calls
        if calls:
            assert handler.decode_ast(text,'Python',True)==[{u['name']:u['arguments']} for u in calls]
            assert len(handler.decode_execute(text,True))==len(calls)
    def check_prompt(messages,tools):
        actual=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=True)
        assert actual==handler._format_prompt(messages[1:],tools)
    report=json.loads((DATA/'report.json').read_text())
    files=['sft/train.parquet','sft/train.jsonl','report.json']
    subprocess.run([os.environ.get("TOOLRL_PYTHON", sys.executable),'-c',
        "import pyarrow.parquet as pq,json,sys; assert pq.read_table(sys.argv[1]).to_pylist()==[json.loads(l) for l in open(sys.argv[2])]",
        DATA/'sft/train.parquet',DATA/'sft/train.jsonl'],check=True)
    saved=[json.loads(l) for l in (DATA/'sft/train.jsonl').open()]
    assert len(saved)==report['windows']
    target={(json.dumps(w['prompt_messages'],sort_keys=True),w['response']) for w in saved}
    for split,stats in report['splits'].items():
        files.append(split+'/tasks.jsonl')
        rows=[json.loads(l) for l in (DATA/files[-1]).open()]
        assert len(rows)==stats['tasks']
        refs=dict()
        for i in range(stats['multi']):
            t,trace=workflow(split,i);refs[t['id']]=(t,trace)
        for t in rows:
            def one(messages,tools,text):
                check(text);check_prompt(messages,tools)
                totals[split+'_decisions']+=1
                if split=='sft':
                    target.discard((json.dumps(messages,sort_keys=True),text))
            if t['kind']=='multi':
                gold,trace=refs[t['id']]
                assert gold==t
                ep=Session(t,tok)
                for turn in trace:
                    for text in turn:
                        one(ep.prompt(),ep.tools(),text);ep.respond(text)
                assert ep.success and ep.score()==1.
            else:
                text=show(t['calls']) or t['answer']
                one([system(t['tools']),msg('user',t['user'])],t['tools'],text)
                assert single_score(t,text)[1]
                if len(t['calls'])>1:
                    totals[split+'_parallel']+=1
                    assert not single_score(t,show(t['calls'][:1]))[1]
                    assert single_score(t,show(reversed(t['calls'])))[1]
    assert not target,len(target)
    paths=[*SRC.glob('*.py'),REPO/'bfcl_eval/model_handler/local_inference/qwen_fc.py']
    audit=dict(status='passed',protocol=VERSION,counts=totals,data_sha256={p:digest(DATA/p) for p in files},
               code_sha256={str(p):digest(p) for p in paths})
    (DATA/'protocol_validation.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(totals)
if __name__=='__main__':main()
