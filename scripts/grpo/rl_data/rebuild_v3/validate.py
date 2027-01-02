"""Audit generated files and run CPU verl integration; never generate from BFCL."""
import os
import argparse
import collections
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys

import jsonschema
import numpy as np
import pyarrow.parquet as pq
import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'rl_data'))
from prepare_xlam import TextIndex, normal, TOOLS_HEADER, TOOLS_FOOTER
def canonical_name(name):return normal(name.replace('_',' '))
def check_schema(spec,root=False):
    jsonschema.Draft202012Validator.check_schema(spec)

from reward import compute_score
import importlib.util
old_spec=importlib.util.spec_from_file_location('v2_synthetic', ROOT/'rl_data/rebuild_v2/synthetic.py')
old_module=importlib.util.module_from_spec(old_spec);old_spec.loader.exec_module(old_module)
oracle=old_module.oracle
from augment import verify_added

def wrap(call):return '<tool_call>\n'+json.dumps(call,ensure_ascii=False)+'\n</tool_call>'
def read_lines(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]

def validate(folder):
    rows={k:pq.read_table(folder/f'{k}.parquet').to_pylist() for k in ['train','dev']}
    manifest={r['index']:r for r in read_lines(folder/'manifest.jsonl')}
    tokenizer=AutoTokenizer.from_pretrained(os.environ.get("GRPO_BASE_MODEL", "Qwen/Qwen3-1.7B"),local_files_only=True)
    names={};queries={};ids=set();checks=collections.Counter();samples=[];allrows=[]
    for split,rr in rows.items():
        assert rr==read_lines(folder/f'{split}.jsonl')
        names[split]=set();queries[split]=set()
        for r in rr:
            e=r['extra_info'];uid=e['index'];assert uid not in ids;ids.add(uid)
            assert e['split']==split and r['data_source']=='tool_single_v3'
            assert [m['role'] for m in r['prompt']]==['system','user']
            tools=json.loads(e['tools_json']);target=json.loads(r['reward_model']['ground_truth'])
            original=manifest[uid]
            assert original['tools']==tools and original['query']==r['prompt'][1]['content'] and original['calls']==target['calls'] and original['output_split']==split
            names[split].update(canonical_name(t['name']) for t in tools)
            queries[split].add(normal(r['prompt'][1]['content'],True))
            if tools:
                text=r['prompt'][0]['content'];assert text.startswith(TOOLS_HEADER) and text.endswith(TOOLS_FOOTER)
                body=text[len(TOOLS_HEADER):-len(TOOLS_FOOTER)]
                assert [json.loads(s) for s in body.splitlines() if s.strip()]==tools
            else:assert r['prompt'][0]['content']=='You are a helpful assistant.'
            assert len({t['name'] for t in tools})==len(tools)
            for t in tools:check_schema(t['parameters'],True)
            if target['action']=='call':
                assert len(target['calls'])==1
                c=target['calls'][0];schema=next(t['parameters'] for t in tools if t['name']==c['name'])
                jsonschema.Draft202012Validator(schema).validate(c['arguments']);response=wrap(c)
            else:assert target['action']=='no_call' and target['calls']==[];response='I cannot complete this request with the currently available information and tools.'
            kwargs={'data_source':r['data_source'],'ground_truth':r['reward_model']['ground_truth'],'extra_info':e}
            assert compute_score(solution_str=response,**kwargs)['score']==1,(split,e['source'],e['source_id']);checks['reference_reward_pass']+=1
            for bad in ['', '<think>unfinished',wrap({'name':'__wrong_tool__','arguments':{}}),'<tool_call>{bad}</tool_call>']:
                assert compute_score(solution_str=bad,**kwargs)['score']==0;checks['negative_reward_checks']+=1
            if target['action']=='call':
                wrong=copy.deepcopy(c);wrong['arguments']['__undefined_parameter__']=True
                assert compute_score(solution_str=wrap(wrong),**kwargs)['score']==0;checks['schema_mutation_rejected']+=1
                alias={'name':c['name'],'parameters':c['arguments']}
                assert compute_score(solution_str=wrap(alias),**kwargs)['score']==0;checks['legacy_protocol_rejected']+=1
            if e['synthetic']:
                if e['subtype'].startswith(('semantic_', 'paired_callable_')):
                    verify_added(manifest[uid], manifest);checks['new_positive_oracle_checks']+=1
                else:
                    assert oracle(manifest[uid])==target['calls'];checks['synthetic_oracle_agreement']+=1
            encoded=tokenizer.apply_chat_template(r['prompt'],tokenize=True,add_generation_prompt=True,enable_thinking=True)
            assert len(encoded)==e['prompt_tokens']<=4096
            allrows.append(r)
    assert not names['train']&names['dev'];assert not queries['train']&queries['dev']
    assert len(ids)==len(manifest)
    # Positive and negative matched pairs stay in the same partition; shared question is deliberate.
    pair_groups=collections.defaultdict(list)
    for m in manifest.values():
        if m['synthetic'] and (m['subtype'] in ['scope_mismatch','nearby_capability'] or m['subtype'].startswith('paired_supported_')):
            pair_groups[(m['output_split'],m['source_id'].removesuffix(':supported'))].append(m)
    for key,pair in pair_groups.items():
        assert len(pair)==2 and pair[0]['query']==pair[1]['query']
        assert sorted(bool(x['calls']) for x in pair)==[False,True]
    parents={(m['source'],m['source_id'],m['output_split']):m for m in manifest.values() if not m['synthetic']}
    inherited_pairs=0
    for m in manifest.values():
        if m['subtype']=='legacy_scope_counterfactual':
            evidence=m['evidence'];parent=parents[(evidence['parent_source'],evidence['parent_source_id'],m['output_split'])]
            assert m['query']==parent['query'] and evidence['original_call']==parent['calls'][0]
            assert not m['calls'] and len(m['tools'])==1
            inherited_pairs+=1
    # Existing samples preserved exactly except dataset version metadata.
    for split in ['train','dev']:
        current={r['extra_info']['index']:r for r in rows[split]}
        for old in pq.read_table(ROOT/f'rl_data/tool_single_v2/{split}.parquet').to_pylist():
            new=current[old['extra_info']['index']]
            assert new['prompt']==old['prompt'] and new['reward_model']==old['reward_model']
            checks['retained_v2_unchanged']+=1
    # Independent, question-only contamination screen. Tool definitions and possible_answer are NOT read.
    blocked=TextIndex();benchmark_hashes={};question_count=0
    categories=['simple_python','multiple','irrelevance','live_simple','live_multiple','live_irrelevance']
    for category in categories:
        p=ROOT/f'gorilla/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_{category}.json'
        benchmark_hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
        for row in read_lines(p):
            for turn in row['question']:
                for message in turn:
                    if message['role']=='user':blocked.add(message['content']);question_count+=1
    overlaps=[{'id':r['extra_info']['index'],'split':r['extra_info']['split'],'source':r['extra_info']['source'],'source_id':r['extra_info']['source_id']}
              for r in allrows if blocked.contains(r['prompt'][1]['content'])]
    audit={'scope':'Only user question strings from the six already-selected BFCL categories. No tool definitions or answer files used.',
           'method':'NFKC/casefold/numeric masking plus 5-word shingle Jaccard >= 0.8; not semantic decontamination.',
           'question_messages':question_count,'question_file_sha256':benchmark_hashes,'overlaps':overlaps}
    (folder/'contamination_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    assert not overlaps, f'Benchmark question overlap: {len(overlaps)}. Exclude flagged source IDs and rebuild.'
    # Exercise the installed verl dataset and reward manager on real records, CPU only.
    from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn
    from verl.workers.reward_manager.naive import NaiveRewardManager
    from verl import DataProto
    loader_summary={}
    for split,rr in rows.items():
        cfg=OmegaConf.create({'prompt_key':'prompt','max_prompt_length':4096,'truncation':'error',
            'filter_overlong_prompts':False,'return_raw_chat':True,'cache_dir':str(folder/'loader_cache'),
            'apply_chat_template_kwargs':{'enable_thinking':True}})
        ds=RLHFDataset(str(folder/f'{split}.parquet'),tokenizer=tokenizer,config=cfg);assert len(ds)==len(rr)
        selected=[next(i for i,r in enumerate(rr) if r['extra_info']['task_type']==kind) for kind in ['single','multiple','no_call']]
        batch=collate_fn([ds[i] for i in selected])
        for j,i in enumerate(selected):
            assert batch['extra_info'][j]['index']==rr[i]['extra_info']['index']
            expected=tokenizer.apply_chat_template(rr[i]['prompt'],tokenize=False,add_generation_prompt=True,enable_thinking=True)
            tokens=batch['input_ids'][j][batch['attention_mask'][j].bool()]
            assert tokenizer.decode(tokens,skip_special_tokens=False)==expected
        loader_summary[split]={'rows':len(ds),'batch_shape':list(batch['input_ids'].shape)}
    positive=next(r for r in allrows if r['extra_info']['subtype']=='semantic_unit_conversion')
    negative=next(r for r in allrows if r['extra_info']['task_type']=='no_call')
    call=json.loads(positive['reward_model']['ground_truth'])['calls'][0]
    partial=copy.deepcopy(call);partial['arguments']['duration_seconds']+=1
    examples=[positive,positive,negative,negative,positive]
    texts=[wrap(call),wrap({'name':'__wrong__','arguments':{}}),'No supported action is available.',wrap(call),wrap(partial)]
    pp=[tokenizer.apply_chat_template(r['prompt'],tokenize=True,add_generation_prompt=True,enable_thinking=True) for r in examples]
    rr=[tokenizer.encode(t,add_special_tokens=False)+[tokenizer.eos_token_id] for t in texts]
    plen=max(map(len,pp));rlen=max(map(len,rr));prompts=torch.full((5,plen),tokenizer.pad_token_id,dtype=torch.long)
    responses=torch.full((5,rlen),tokenizer.pad_token_id,dtype=torch.long);mask=torch.zeros((5,plen+rlen),dtype=torch.long)
    for i,(p,r) in enumerate(zip(pp,rr)):prompts[i,-len(p):]=torch.tensor(p);responses[i,:len(r)]=torch.tensor(r);mask[i,plen-len(p):plen+len(r)]=1
    nt={k:np.array([copy.deepcopy(r[k]) for r in examples],dtype=object) for k in ['data_source','reward_model','extra_info']}
    proto=DataProto.from_dict(tensors={'prompts':prompts,'responses':responses,'attention_mask':mask},non_tensors=nt)
    result=NaiveRewardManager(tokenizer,0,compute_score=compute_score)(proto,return_dict=True)
    values=result['reward_tensor'].sum(-1).tolist();assert np.allclose(values,[1.,0.,1.,0.,.3])
    for i,r in enumerate(rr):assert result['reward_tensor'][i,len(r)-1].item()==values[i]
    report={'status':'passed','checks':dict(checks),'matched_pair_groups':len(pair_groups),'inherited_request_counterfactual_pairs':inherited_pairs,'cross_split_tool_names':0,'cross_split_normalized_questions':0,
            'bfcl_question_overlaps':0,'loader':loader_summary,'reward_manager_scores':values,
            'not_model_accuracy':'All scores use reference/constructed outputs. No model rollout or training was performed.'}
    (folder/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);validate(p.parse_args().dataset)
