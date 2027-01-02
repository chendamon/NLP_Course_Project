"""Native Qwen formatting. No manually forced think prefix or authored thinking targets."""
import argparse, collections, hashlib, json, pathlib, statistics
from core import action_text,clean_message,digest
from build_dataset import validate

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=pathlib.Path,required=True);ap.add_argument('--tokenizer',required=True);ap.add_argument('--max-length',type=int,default=16384);a=ap.parse_args()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True)
    status=json.loads((a.data/'build_report.json').read_text());assert status['retention_train_reused']==600
    plans={'train':['train.jsonl','retention_train.jsonl'],'validation':['validation_id.jsonl','validation_ood.jsonl','retention_validation.jsonl'],'test':['test_id.jsonl','test_ood.jsonl','retention_test.jsonl']}
    report={'template_sha256':hashlib.sha256(tok.chat_template.encode()).hexdigest(),'forced_think_prefix':False,'core_reasoning':'no program-authored rationale; reference actions/responses only','retention_reasoning':'verified original base model raw response, including thinking when emitted','max_length':a.max_length,'truncation':False,'train_target_mixture':{'core':.75,'retention':.25},'splits':{}}
    groups={};message_hashes=set()
    for split,files in plans.items():
        rows=[json.loads(l) for f in files for l in (a.data/f).open()];groups[split]={x['group_id'] for x in rows}
        assert len({x['id'] for x in rows})==len(rows)
        bybucket=collections.Counter('retention' if x['capability_bucket']=='retention' else x['kind'] for x in rows)
        sizes=[];supervised=0;count=0;masked=0;parallel=0;reasoned=0
        with (a.data/(split+'.steps.jsonl')).open('w') as f:
            for row in rows:
                validate(row);h=digest([row['tools'],row['messages']]);assert h not in message_hashes;message_hashes.add(h)
                targets=[m for m in row['messages'] if m['role']=='assistant' and m.get('trainable')]
                bucket='retention' if row['capability_bucket']=='retention' else row['kind']
                for i,m in enumerate(row['messages']):
                    if m['role']!='assistant':continue
                    if not m.get('trainable'):masked+=1;continue
                    prompt=tok.apply_chat_template([clean_message(x) for x in row['messages'][:i]],tools=row['tools'],tokenize=False,add_generation_prompt=True,enable_thinking=True)
                    completion=m.get('teacher_raw',action_text(m)).rstrip()+'<|im_end|>\n'
                    ids=tok.encode(prompt+completion,add_special_tokens=False);prefix=tok.encode(prompt,add_special_tokens=False)
                    assert ids[:len(prefix)]==prefix
                    if len(ids)>a.max_length:raise ValueError((row['id'],len(ids),'No silent truncation allowed'))
                    weight=(.25 if bucket=='retention' else .75/15)/bybucket[bucket]/len(targets) if split=='train' else 1/len(targets)
                    out={'id':row['id']+f'-step{i}','trajectory_id':row['id'],'group_id':row['group_id'],'kind':row['kind'],'capability_bucket':bucket,'decision_label':m['decision_label'],'parallel_required':m.get('parallel_required',False),'prompt':prompt,'completion':completion,'prompt_tokens':len(prefix),'total_tokens':len(ids),'sampling_weight':weight,'teacher_generated':row['source']=='original_base_teacher_verified_v2'}
                    f.write(json.dumps(out,ensure_ascii=False)+'\n');count+=1;sizes.append(len(ids));supervised+=len(ids)-len(prefix);parallel+=m.get('parallel_required',False);reasoned+='</think>' in completion
        report['splits'][split]={'trajectories':len(rows),'steps':count,'masked_incorrect_decisions':masked,'parallel_decisions':parallel,'reasoned_decisions':reasoned,'supervised_tokens':supervised,'input_tokens':sum(sizes),'max_tokens':max(sizes),'median_tokens':statistics.median(sizes)}
    assert not groups['train']&groups['validation'] and not groups['train']&groups['test'] and not groups['validation']&groups['test']
    report['group_disjoint']=True;report['validation_selection']='execution + parallel + format, with retention/OOD gates';report['test_for_selection']=False
    (a.data/'training_input_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()

