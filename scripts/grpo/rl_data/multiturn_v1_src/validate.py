"""Release audits; BFCL is read ONLY here for exact overlap detection."""
import os
import argparse
import collections
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import re
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from runtime import Episode
from environment import tools_for, DOMAINS
from sft_dataset import DecisionSFTDataset


def without_null_fields(value):
    if isinstance(value,dict):return {k:without_null_fields(v) for k,v in value.items() if v is not None}
    if isinstance(value,list):return [without_null_fields(v) for v in value]
    return value

def read(p):return [json.loads(l) for l in p.open() if l.strip()]
def normalize(s):return re.sub(r'\s+',' ',s).strip().casefold()
def user_texts(x):
    if isinstance(x,list):return [s for v in x for s in user_texts(v)]
    if isinstance(x,dict):
        if x.get('role')=='user' and isinstance(x.get('content'),str):return [x['content']]
        return [s for k,v in x.items() if k in ['question','messages'] for s in user_texts(v)]
    return []


def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();out=a.output
    tokenizer=AutoTokenizer.from_pretrained(os.environ.get("GRPO_BASE_MODEL", "Qwen/Qwen3-1.7B"),local_files_only=True)
    scenarios={s:read(out/'scenarios'/f'{s}.jsonl') for s in ['train','dev','test']}
    audit={'scenario_counts':{s:len(rs) for s,rs in scenarios.items()},'split_isolation':{},'replayed_scenarios':0,'sft_masks_checked':0}
    for key in ['group_id','namespace','surface_template_id','target_id']:
        sets={s:{r[key] for r in rows} for s,rows in scenarios.items()}
        assert not sets['train']&sets['dev'] and not sets['train']&sets['test'] and not sets['dev']&sets['test'],key
        audit['split_isolation'][key]=True
    all_questions=set();group_checks=0;retention_counts={}
    for split,rows in scenarios.items():
        groups=collections.defaultdict(dict)
        for s in rows:
            groups[s['group_id']][s['mode']]=s
            all_questions.update(normalize(x) for x in [s['initial_user'],s['resume_user'],*s['followups']])
        for g,modes in groups.items():
            assert len(modes)==6
            assert modes['lookup']['initial_user']==modes['tool_restore']['initial_user']
            assert len({json.dumps(s['initial_state'],sort_keys=True) for s in modes.values()})==1
            assert len({json.dumps(s['goals'],sort_keys=True) for s in modes.values()})==1
            finish=modes['lookup']['namespace']+'_'+DOMAINS[modes['lookup']['domain']]['finish']
            assert finish in {t['name'] for t in tools_for(modes['lookup'])}
            assert finish not in {t['name'] for t in tools_for(modes['tool_restore'])}
            group_checks+=1
        rl=read(out/'rl'/f'{split}.jsonl')
        assert {r['extra_info']['scenario_id'] for r in rl}=={r['id'] for r in rows}
        assert all(not r['reward_model']['ground_truth'] for r in rl)
        assert all(not ({'goals','initial_state','reference','target_id'}&set(r['extra_info'])) for r in rl)
        decisions=read(out/'sft'/f'{split}.jsonl');by_id=collections.defaultdict(list)
        assert without_null_fields(pq.read_table(out/'sft'/f'{split}.parquet').to_pylist())==without_null_fields(decisions), 'SFT JSONL/parquet mismatch'
        for r in decisions:by_id[r['scenario_id']].append(r)
        assert len({r['id'] for r in decisions})==len(decisions)
        conversations=read(out/'sft'/f'{split}_conversations.jsonl')
        assert len(conversations)==len(rows)+(600 if split=='train' else 120 if split=='dev' else 0)
        for c in conversations:
            if c['kind']=='simulated':
                assert c['reward']==1
                assert len([x for x in c['trace'] if x['kind']=='turn_end' and x['check']['success']])==3
            all_questions.update(normalize(x) for x in user_texts(c))
        # Replay independent of oracle planner, using exported assistant targets.
        selected=[]
        for domain in ['stock','case','run']:
            for mode in ['lookup','supplied','clarify','tool_restore','repair','long_context']:
                selected.append(next(s for s in rows if s['domain']==domain and s['mode']==mode))
        for s in selected:
            ep=Episode(s,tokenizer)
            ds=sorted(by_id[s['id']],key=lambda r:int(r['id'].rsplit('-',1)[1]))
            for d in ds:
                req=ep.request();assert req['messages']==d['prompt_messages'],s['id']
                assert req['prompt_tokens']==d['prompt_tokens']
                ep.respond(d['response'])
            assert ep.success and ep.reward==1,(s['id'],ep.failure)
            audit['replayed_scenarios']+=1
        dataset=DecisionSFTDataset(str(out/'sft'/f'{split}.parquet'),tokenizer,{'max_length':14336,'retention_repeat':12})
        # Sample all capability types and shortest/longest contexts; all labels masked except final assistant.
        indices={0,len(dataset)-1}
        for mode in ['lookup','supplied','clarify','tool_restore','repair','long_context']:
            indices.add(next(i for i,j in enumerate(dataset.indices) if dataset.rows[j]['mode']==mode))
        indices.add(max(range(len(dataset)),key=lambda i:dataset.rows[dataset.indices[i]]['total_tokens']))
        for i in indices:
            row=dataset.rows[dataset.indices[i]];item=dataset[i];n=row['prompt_tokens']
            assert not item['loss_mask'][:n].any()
            target=tokenizer.encode(row['response']+tokenizer.eos_token,add_special_tokens=False)
            assert item['input_ids'][item['loss_mask'].bool()].tolist()==target
            assert int(item['attention_mask'].sum())==row['total_tokens']
            audit['sft_masks_checked']+=1
        audit.setdefault('effective_sft_windows',{})[split]=len(dataset)
        f=out/'retention'/f'{split}.jsonl'
        if f.exists():
            rs=read(f);old={r['extra_info']['index']:r for r in pq.read_table(out.parent/'tool_single_v3'/f'{split}.parquet').to_pylist()}
            assert all(r==old[r['extra_info']['index']] for r in rs)
            retention_counts[split]={'rows':len(rs),'original_rl_records_unchanged':True}
    audit['contrast_groups_checked']=group_checks;audit['retention']=retention_counts
    # Only the exact 16 evaluated files; none of these enter the generator.
    from_catalog=__import__('sys');from_catalog.path.insert(0,str(out.parents[1]/'bfcl_full'))
    # Avoid importing BFCL in this environment; explicit pinned evaluation scope.
    cats=['simple_python','simple_java','simple_javascript','multiple','parallel','parallel_multiple','live_simple','live_multiple','live_parallel','live_parallel_multiple','irrelevance','live_irrelevance','multi_turn_base','multi_turn_miss_func','multi_turn_miss_param','multi_turn_long_context']
    base=out.parents[1]/'gorilla/berkeley-function-call-leaderboard/bfcl_eval/data'
    benchmark=set()
    for c in cats:
        for r in read(base/f'BFCL_v4_{c}.json'):benchmark.update(normalize(x) for x in user_texts(r))
    overlap=all_questions&benchmark
    assert not overlap,sorted(overlap)[:3]
    audit['bfcl_exact_user_text_overlap']=len(overlap)
    audit['overlap_audit_limit']='Exact normalized text only; not proof against semantic overlap. Generator does not consume benchmark content.'
    audit['status']='passed'
    (out/'validation.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(audit,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
