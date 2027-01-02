"""Append 360 targeted positives to v2. Does not read BFCL or model predictions."""
import os
import collections
import hashlib
import json
from pathlib import Path
import random
import sys
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from augment import semantic_rows, paired_rows, verify_added

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
OLD=ROOT/'rl_data/tool_single_v2';OUT=ROOT/'rl_data/tool_single_v3'
sys.path.append(str(ROOT/'rl_data'))
from prepare_xlam import TOOLS_HEADER, TOOLS_FOOTER


def dump(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def write(path,rows):path.write_text(''.join(dump(r)+'\n' for r in rows))


def main():
    OUT.mkdir(exist_ok=True)
    if any(OUT.iterdir()):raise ValueError('Refusing to overwrite a nonempty dataset')
    original=[json.loads(l) for l in (OLD/'manifest.jsonl').read_text().splitlines()]
    old_index={r['index']:r for r in original};manifest=[];stats={}
    tokenizer=AutoTokenizer.from_pretrained(os.environ.get("GRPO_BASE_MODEL", "Qwen/Qwen3-1.7B"),local_files_only=True)
    for split in ['train','dev']:
        old_records={r['extra_info']['index']:r for r in pq.read_table(OLD/f'{split}.parquet').to_pylist()}
        retained=[r for r in original if r['output_split']==split]
        additions=semantic_rows(split)+paired_rows(original,split)
        for r in additions:verify_added(r,old_index)
        records=[]
        for r in retained+additions:
            system=TOOLS_HEADER+''.join('\n'+json.dumps(t,ensure_ascii=False) for t in r['tools'])+TOOLS_FOOTER if r['tools'] else 'You are a helpful assistant.'
            prompt=[{'role':'system','content':system},{'role':'user','content':r['query']}]
            if r.get('index') in old_records:
                prompt=old_records[r['index']]['prompt']
            tokens=len(tokenizer.apply_chat_template(prompt,add_generation_prompt=True,enable_thinking=True))
            assert tokens<=4096
            uid=hashlib.sha256(dump([r['query'],r['tools'],r['calls']]).encode()).hexdigest()[:24]
            assert 'index' not in r or r['index']==uid
            target={'version':1,'action':'call' if r['calls'] else 'no_call','calls':r['calls'],'call_order':'single','argument_policy':'strict_reference_with_valid_optional_defaults'}
            extra={'index':uid,'source':r['source'],'source_id':r['source_id'],'split':split,'task_type':r['task_type'],
                'subtype':r['subtype'],'synthetic':r['synthetic'],'synthetic_family':r['family'],'language':r['language'],
                'tools_json':dump(r['tools']),'prompt_tokens':tokens,'enable_thinking':True,'builder_version':'tool_single_v3',
                'quality_tier':r['quality_tier'],'evidence_json':dump(r['evidence'])}
            records.append({'data_source':'tool_single_v3','prompt':prompt,'ability':'tool_call',
                            'reward_model':{'style':'rule','ground_truth':dump(target)},'extra_info':extra})
            manifest.append({**r,'index':uid,'output_split':split,'prompt_tokens':tokens})
        assert len({r['extra_info']['index'] for r in records})==len(records)
        random.Random(20261217).shuffle(records)
        write(OUT/f'{split}.jsonl',records);pq.write_table(pa.Table.from_pylist(records),OUT/f'{split}.parquet')
        stats[split]={'rows':len(records),'retained':len(retained),'added':len(additions),
            'sources':dict(collections.Counter(r['extra_info']['source'] for r in records)),
            'tasks':dict(collections.Counter(r['extra_info']['task_type'] for r in records)),
            'subtypes':dict(collections.Counter(r['extra_info']['subtype'] for r in records)),
            'max_prompt_tokens':max(r['extra_info']['prompt_tokens'] for r in records)}
    write(OUT/'manifest.jsonl',manifest)
    report={'version':'tool_single_v3','splits':stats,'parent':str(OLD),
            'parent_manifest_sha256':hashlib.sha256((OLD/'manifest.jsonl').read_bytes()).hexdigest(),
            'builder_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'build.py',HERE/'augment.py']},
            'benchmark_content_used_for_generation':False,
            'limitations':['Finite rule-generated templates, not independently authored natural requests.',
                'New semantic tools and wording are split-specific, but domains and transformation rules are shared.',
                'Adds targeted coverage; does not establish downstream performance improvement.']}
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(stats,indent=2))


if __name__=='__main__':main()
