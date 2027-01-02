"""Build deterministic release. Split before expanding decision windows or pairing."""
import os
from pathlib import Path
from collections import Counter,defaultdict
import itertools,sys,json,random,hashlib
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from generate import ROOT,legacy,parallel,semantic,contrast,single,schema,S,BRANDS
from workflows import workflow
from supplement import combos,routing,challenge
from tasks import Session,system,msg,show,single_score,key,parse_output
import jsonschema
DATA=ROOT/'rl_data/tool_multiturn_v2'
CFG={'sft':(420,360,360,300,120,120),'rl':(600,180,180,140,60,60),'dev':(100,32,42,36,16,18)}
def emit(path,items):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w') as f:
        for item in items:f.write(json.dumps(item,ensure_ascii=False)+'\n')
def build(data):
    tok=AutoTokenizer.from_pretrained(os.environ.get("GRPO_BASE_MODEL", "Qwen/Qwen3-1.7B"),local_files_only=True)
    natural=defaultdict(list)
    for r in legacy():natural[r['split']].append(r)
    report={'version':'multiturn_v2','benchmark_tasks_used':False,'source':'independent synthesis and single_v3 screened natural rows','splits':{}}
    used=defaultdict(dict)
    for split,(nm,np,ns,nc,nb,nr) in CFG.items():
        tasks=[];windows=[];counts=Counter();tokens=Counter()
        def window(t,prompt,text):
            p=tok.apply_chat_template(prompt,tokenize=False,add_generation_prompt=True,enable_thinking=True)
            a=len(tok.encode(p,add_special_tokens=False))
            b=len(tok.encode(text+tok.eos_token,add_special_tokens=False))
            assert a<=12288 and b<=1024 and a+b<=14336,(t['id'],a,b)
            k,c=parse_output(text);assert k!='invalid'
            num=len(c) if k=='call' else 0
            if split=='sft':
                counts[str(num)]+=1;tokens['multi' if t['kind']=='multi' else t['mode']]+=b
                windows.append(dict(id=t['id']+'-'+str(len(windows)),scenario_id=t['id'],group_id=t['group_id'],kind=t['kind'],
                         split='train',mode=t['mode'],prompt_messages=[dict(role=m['role'],content=m['content']) for m in prompt],
                         response=text,prompt_tokens=a,total_tokens=a+b))
        for i in range(nm):
            t,answers=workflow(split,i)
            s=Session(t,tok)
            for turn in answers:
                for text in turn:
                    assert not s.done,(t['id'],s.failure)
                    window(t,s.prompt(),text)
                    s.respond(text)
            assert s.success and s.score()==1.,(t['id'],s.failure,s.score())
            tasks.append(t)
        singles=natural[split]+list(combos(split,natural[split],nb))
        # Natural requests with a capability that cannot satisfy the request.
        # Keep the callable counterpart together within the split.
        for i,r in enumerate(natural[split][:dict(sft=160,rl=80,dev=60)[split]]):
            brand=BRANDS[split][i%4]
            # Same working tools also appear in positive tasks. No negative-only system prompt.
            other=parallel(split,i%np,bool((i%np)%2))
            alt=single(split,'no_call','alt'+str(i),r['user'],other['tools'],[],
                       f"The available {other['tools'][0]['name'].replace('_',' ')} service cannot perform this request.",r['group_id'])
            alt['parents']=[r['id'],other['id']]
            singles.append(alt)
        singles.extend(parallel(split,i,bool(i%2)) for i in range(np))
        singles.extend(semantic(split,i) for i in range(ns))
        singles.extend(routing(split,i) for i in range(nr))
        for i in range(nc):singles.extend(contrast(split,i))
        if split=='dev':singles.extend(challenge())
        for t in singles:
            text=show(t['calls']) if t['calls'] else t['answer']
            assert single_score(t,text)==(1.,True,None),t['id']
            fns={tool['name']:tool for tool in t['tools']}
            assert len(fns)==len(t['tools'])
            for c in t['calls']:
                assert c['name'] in fns
                jsonschema.Draft7Validator(fns[c['name']]['parameters']).validate(c['arguments'])
            window(t,[system(t['tools']),msg('user',t['user'])],text)
            tasks.append(t)
        assert len(tasks)==len(set(t['id'] for t in tasks))
        ids={t['id'] for t in tasks}
        prompts=set()
        for t in tasks:
            assert set(t.get('parents',[]))<=ids
            query=t['user'] if t['kind']=='single' else t['turns'][0]['user']
            family=t['group_id']
            fields={'id':[t['id']],'group':[family],'query':[' '.join(query.lower().split())],
                    'tools':[u['name'].lower() for u in t['tools']],'source':[t['source_id']] if 'source_id' in t else []}
            for k,values in fields.items():
                for value in values:
                    assert used[k].setdefault(value,split)==split,(split,k,value)
            if t['kind']=='single':
                fingerprint=key([query,t['tools']])
                assert fingerprint not in prompts,(t['id'],query)
                prompts.add(fingerprint)
        rng=random.Random('shuffle_v2_'+split);rng.shuffle(tasks)
        emit(data/split/'tasks.jsonl',tasks)
        if split=='sft':
            # Identical prefixes shared by counterfactual scenarios contribute once.
            distinct={}
            for w in windows:
                k=key(w['prompt_messages'])
                if k in distinct:
                    assert distinct[k]['response']==w['response'],w['id']
                distinct[k]=w
            windows=list(distinct.values());rng.shuffle(windows)
            counts=Counter(str(w['response'].count('<tool_call>')) for w in windows)
            tokens=Counter()
            for w in windows:tokens['multi' if w['kind']=='multi' else w['mode']]+=w['total_tokens']-w['prompt_tokens']
            emit(data/'sft/train.jsonl',windows)
            pq.write_table(pa.Table.from_pylist(windows),data/'sft/train.parquet',compression='zstd')
            assert pq.read_table(data/'sft/train.parquet').to_pylist()==windows
            report.update(windows=len(windows),call_counts=counts,target_tokens=tokens,max_length=max(w['total_tokens'] for w in windows))
        stats=dict(tasks=len(tasks),multi=nm,single=len(singles),modes=Counter(t['mode'] for t in tasks),
                   semantic=Counter(t['skill'] for t in tasks if 'skill' in t),parallel=sum(len(t.get('calls',[]))>1 for t in tasks))
        report['splits'][split]=stats
        print(split,stats,flush=True)
    report['isolation_checks']=list(used)
    (data/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Verified all references and split isolation',flush=True)
if __name__=='__main__':build(DATA)
