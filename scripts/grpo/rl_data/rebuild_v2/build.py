"""Build compact single-turn RL data. This module never reads BFCL source data."""
import os
import argparse
import collections
import copy
import hashlib
import json
from pathlib import Path
import random
import re
import sys

import jsonschema
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
sys.path.append(str(ROOT/'rl_data'))
sys.path.append(str(ROOT/'toolRL'))
from prepare_xlam import normalize_tool, normal, TOOLS_HEADER, TOOLS_FOOTER, TextIndex
from structured_reward import parse_output
from synthetic import generate, oracle, legacy_counterfactuals

VERSION='tool_single_v2'
SOURCE_RUN=Path(os.environ.get("RLLA_RUN", ROOT / "toolRL/runs/structured_v1"))
SOURCES={('xlam','train'):ROOT/'rl_data/xlam_v1/train.parquet',('xlam','dev'):ROOT/'rl_data/xlam_v1/dev.parquet',
         ('rlla','train'):SOURCE_RUN/'train.parquet',('rlla','dev'):SOURCE_RUN/'test.parquet'}

def dump(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def sha(x):return hashlib.sha256(x.encode()).hexdigest()
def write_jsonl(path,rows):path.write_text(''.join(dump(r)+'\n' for r in rows))
def save(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')

def canonical_name(name):return normal(name.replace('_',' '))

def check_schema(spec,root=False):
    if not isinstance(spec,dict) or spec.get('type') not in ['object','array','string','integer','number','boolean','null']:
        raise ValueError('unsupported_or_underspecified_schema')
    if spec['type']=='object':
        if not isinstance(spec.get('properties'),dict):raise ValueError('underspecified_object')
        if not isinstance(spec.get('required',[]),list) or not set(spec.get('required',[]))<=set(spec['properties']):raise ValueError('invalid_required_fields')
        for sub in spec['properties'].values():check_schema(sub)
    if spec['type']=='array':
        if not spec.get('items'):raise ValueError('underspecified_array')
        check_schema(spec['items'])
    if 'default' in spec and not jsonschema.Draft202012Validator(spec).is_valid(spec['default']):raise ValueError('invalid_default')
    jsonschema.Draft202012Validator.check_schema(spec)

def grounded(value,query):
    q=normal(query)
    if isinstance(value,bool):return ('true' if value else 'false') in q.split()
    if value is None:return any(w in q.split() for w in ['null','none'])
    if isinstance(value,(int,float)):
        numbers=[float(x.replace(',','')) for x in re.findall(r'(?<!\w)[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?',query)]
        return any(abs(value-n)<1e-9 for n in numbers) or any(abs(value-float(x)/100)<1e-9 for x in re.findall(r'(\d+(?:\.\d+)?)\s*%',query))
    if isinstance(value,str):
        if not value.strip():return False
        return (' '+normal(value)+' ') in (' '+q+' ')
    if isinstance(value,list):return bool(value) and all(grounded(v,query) for v in value)
    if isinstance(value,dict):return bool(value) and all(grounded(v,query) for v in value.values())
    return False

def parse_source(row,source,split):
    e=row['extra_info'];uid=str(e['index']);truth=row['reward_model']['ground_truth']
    text=row['prompt'][-1]['content']
    if source=='xlam':
        if e.get('synthetic'):raise ValueError('replace_legacy_easy_negative')
        target=json.loads(truth);calls=target['calls'];query=text;tools=json.loads(e['tools_json'])
    else:
        if any(tag in text for tag in ['<obs>','<tool_call>','<response>','<think>']):raise ValueError('history_or_tool_feedback')
        users=re.findall(r'<user>(.*?)</user>',text,re.S)
        if len(users)!=1:raise ValueError('not_independent_single_turn')
        query=users[0].strip();parsed=parse_output(truth)
        if len(parsed.calls)!=1:raise ValueError('not_single_call_or_legacy_no_call')
        if parsed.responses:raise ValueError('call_plus_unverifiable_response')
        calls=[{'name':parsed.calls[0]['name'],'arguments':parsed.calls[0]['parameters']}]
        raw=[]
        for m in re.finditer(r'^\d+\. Name: (.*?)\nDescription: (.*?)\nParameters: ',row['prompt'][0]['content'],re.M|re.S):
            params,_=json.JSONDecoder().raw_decode(row['prompt'][0]['content'][m.end():])
            raw.append({'name':m[1].strip(),'description':m[2].strip(),'parameters':params})
        tools=[normalize_tool(t) for t in raw]
    if len(calls)!=1:raise ValueError('not_single_call')
    if re.search(r'role definition|historical dialog|inquirer:|response assistant:|conversation history|(?:^|\n)(?:user|assistant):',query,re.I):raise ValueError('plain_text_embedded_dialogue')
    if not 1<=len(tools)<=10:raise ValueError('candidate_count')
    if any(re.search(r'(?=.*[a-z])(?=.*[A-Z])(?=.*\d)^[A-Za-z0-9]{4,}$',t['name']) for t in tools):raise ValueError('opaque_masked_identifier')
    if any(not re.fullmatch(r'[A-Za-z_][\w.-]*',t['name']) for t in tools):raise ValueError('noncanonical_tool_name')
    if len({t['name'].casefold() for t in tools})!=len(tools):raise ValueError('duplicate_tool_names')
    if re.search(r'\b(?:then|afterwards|also|first.*next|and subsequently|and additionally)\b',query,re.I):raise ValueError('potential_multi_intent')
    if any(x in query for x in ['<|','<tool_call>','<tools>','</user>']):raise ValueError('reserved_markup')
    names={t['name']:t for t in tools};call=calls[0]
    if call['name'] not in names:raise ValueError('unknown_reference_tool')
    for t in tools:check_schema(t['parameters'],True)
    schema=names[call['name']]['parameters']
    if not jsonschema.Draft202012Validator(schema).is_valid(call['arguments']):raise ValueError('reference_schema_mismatch')
    for k,value in call['arguments'].items():
        spec=schema['properties'].get(k,{})
        optional_default=k not in schema.get('required',[]) and 'default' in spec and type(value)==type(spec['default']) and value==spec['default']
        if not optional_default and not grounded(value,query):raise ValueError('ungrounded_reference_argument')
    return {'source':source,'source_id':uid,'original_split':split,'query':query,'tools':tools,'calls':calls,
            'task_type':'single' if len(tools)==1 else 'multiple','subtype':'legacy_schema_grounded_single_call',
            'synthetic':False,'family':'','language':'zh' if re.search('[\u3400-\u9fff]',query) else 'en',
            'evidence':{'source_path':str(SOURCES[(source,split)]),'source_index':uid,'filters':'independent_single_call;schema_valid;literal_or_default_grounded'},
            'quality_tier':'mechanically_screened_inherited_label'}

def build(args):
    out=args.output
    if out.exists() and any(out.iterdir()):raise RuntimeError('Choose a new, empty output directory')
    out.mkdir(parents=True,exist_ok=True)
    rejected=[];candidates={'train':[],'dev':[]};counts={}
    for (source,split),path in SOURCES.items():
        rows=pq.read_table(path).to_pylist();ok=0;reasons=collections.Counter()
        for row in rows:
            try:r=parse_source(row,source,split)
            except (ValueError,KeyError,TypeError,jsonschema.SchemaError) as exc:
                reason=str(exc).split('\n')[0][:140];reasons[reason]+=1
                rejected.append({'source':source,'source_split':split,'source_id':str(row['extra_info']['index']),'reason':reason});continue
            candidates[split].append(r);ok+=1
        counts[source+'_'+split]={'input':len(rows),'filter_pass':ok,'rejections':dict(reasons)}
    rng=random.Random(args.seed)
    for rows in candidates.values():rng.shuffle(rows)
    # Deduplication is source-independent and checks approximately repeated questions.
    selected={'train':[],'dev':[]};index=TextIndex();accepted_names=set();train_ids=set()
    train_counts=collections.Counter();caps={'xlam':900,'rlla':300}
    for r in sorted(candidates['train'],key=lambda r:(r['source']!='rlla')):
        source=r['source']
        if train_counts[source]>=caps[source]:continue
        if index.contains(r['query']):
            rejected.append({'source':source,'source_split':'train','source_id':r['source_id'],'reason':'source_question_duplicate_or_near_duplicate'});continue
        selected['train'].append(r);train_counts[source]+=1;index.add(r['query'])
        accepted_names.update(canonical_name(t['name']) for t in r['tools']);train_ids.add((source,r['source_id']))
    # Use additional xLAM only when conservative RLLA filtering leaves a shortfall.
    selected_ids={(r['source'],r['source_id']) for r in selected['train']}
    for r in candidates['train']:
        if len(selected['train'])>=1200:break
        if (r['source'],r['source_id']) in selected_ids or index.contains(r['query']):continue
        selected['train'].append(r);index.add(r['query']);selected_ids.add((r['source'],r['source_id']))
        accepted_names.update(canonical_name(t['name']) for t in r['tools'])
    dev_names=set()
    for r in sorted(candidates['dev'],key=lambda r:(r['source']!='rlla')):
        if len(selected['dev'])>=160:break
        names={canonical_name(t['name']) for t in r['tools']}
        if names&accepted_names:
            rejected.append({'source':r['source'],'source_split':'dev','source_id':r['source_id'],'reason':'dev_tool_name_overlap_with_train'});continue
        if index.contains(r['query']):
            rejected.append({'source':r['source'],'source_split':'dev','source_id':r['source_id'],'reason':'dev_question_duplicate_or_near_duplicate'});continue
        selected['dev'].append(r);index.add(r['query']);dev_names.update(names)
    for split,n in [('train',100),('dev',50)]:
        counterfactuals=legacy_counterfactuals(selected[split],240 if split=='train' else 40)
        synth=generate(split,n,args.seed)
        for r in synth:
            assert oracle(r)==r['calls'],r['source_id']
            assert not {canonical_name(t['name']) for t in r['tools']} & (accepted_names | dev_names)
        selected[split].extend(synth)
        selected[split].extend(counterfactuals)
    tokenizer=AutoTokenizer.from_pretrained(os.environ.get("GRPO_BASE_MODEL", "Qwen/Qwen3-1.7B"),local_files_only=True)
    manifest=[];stats={};preview=[]
    for split,rows in selected.items():
        records=[];seen=set()
        for r in rows:
            tools_json=dump(r['tools'])
            system=TOOLS_HEADER+''.join('\n'+json.dumps(t,ensure_ascii=False) for t in r['tools'])+TOOLS_FOOTER if r['tools'] else 'You are a helpful assistant.'
            prompt=[{'role':'system','content':system},{'role':'user','content':r['query']}]
            rendered=tokenizer.apply_chat_template(prompt,tokenize=False,add_generation_prompt=True,enable_thinking=True)
            expected='<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n'+r['query']+'<|im_end|>\n<|im_start|>assistant\n'
            assert rendered==expected
            tokens=len(tokenizer.encode(rendered,add_special_tokens=False))
            if tokens>4096:
                rejected.append({'source':r['source'],'source_split':split,'source_id':r['source_id'],'reason':'prompt_over_4096'});continue
            uid=sha(dump([r['query'],r['tools'],r['calls']]))[:24]
            if uid in seen:raise ValueError('Duplicate exact sample')
            seen.add(uid)
            target={'version':1,'action':'call' if r['calls'] else 'no_call','calls':r['calls'],'call_order':'single',
                    'argument_policy':'strict_reference_with_valid_optional_defaults'}
            extra={'index':uid,'source':r['source'],'source_id':r['source_id'],'split':split,'task_type':r['task_type'],
                'subtype':r['subtype'],'synthetic':r['synthetic'],'synthetic_family':r['family'],'language':r['language'],
                'tools_json':tools_json,'prompt_tokens':tokens,'enable_thinking':True,'builder_version':VERSION,
                'quality_tier':r['quality_tier'],'evidence_json':dump(r['evidence'])}
            records.append({'data_source':VERSION,'prompt':prompt,'ability':'tool_call',
                'reward_model':{'style':'rule','ground_truth':dump(target)},'extra_info':extra})
            manifest.append({'index':uid,**r,'output_split':split,'prompt_tokens':tokens})
        rng.shuffle(records)
        write_jsonl(out/f'{split}.jsonl',records);pq.write_table(pa.Table.from_pylist(records),out/f'{split}.parquet')
        stats[split]={'rows':len(records),'sources':dict(collections.Counter(r['extra_info']['source'] for r in records)),
            'tasks':dict(collections.Counter(r['extra_info']['task_type'] for r in records)),
            'subtypes':dict(collections.Counter(r['extra_info']['subtype'] for r in records)),
            'max_prompt_tokens':max(r['extra_info']['prompt_tokens'] for r in records)}
    chosen={(r['source'],r['original_split'],r['source_id']) for rows in selected.values() for r in rows if not r['synthetic']}
    excluded_ids={(r['source'],r['source_split'],r['source_id']) for r in rejected}
    for split,rows in candidates.items():
        for r in rows:
            key=(r['source'],split,r['source_id'])
            if key not in chosen and key not in excluded_ids:rejected.append({'source':r['source'],'source_split':split,'source_id':r['source_id'],'reason':'compact_size_cap'})
    write_jsonl(out/'manifest.jsonl',manifest);write_jsonl(out/'excluded.jsonl',rejected)
    save(out/'report.json',{'version':VERSION,'seed':args.seed,'source_filters':counts,'splits':stats,
        'source_hashes':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES.values()},
        'builder_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'build.py',HERE/'synthetic.py']},
        'bfcl_source_usage':'None in builder or synthetic generator; benchmark-question-only exclusion audit is separate.',
        'limitations':['Inherited labels pass mechanical schema/grounding filters, not a proof of semantic correctness.',
            'Synthetic examples use 14 manually specified domains and finite templates, not independent natural user requests.',
            'Source train/dev uses old split plus candidate-tool-name and near-question isolation; semantic family separation is not guaranteed.',
            'Synthetic dev uses disjoint domains/tool names and distinct wording templates, while abstract task forms intentionally match train.',
            'No model training or benchmark evaluation was performed.']})
    print(json.dumps({'filters':counts,'splits':stats},ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'rl_data/tool_single_v2');p.add_argument('--seed',type=int,default=20261216)
    build(p.parse_args())
