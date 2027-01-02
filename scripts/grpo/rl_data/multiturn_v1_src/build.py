"""Build immutable SFT trajectories/decision windows and executable RL tasks."""
import os
import argparse
import concurrent.futures
import multiprocessing
from types import SimpleNamespace
import collections
import hashlib
import json
from pathlib import Path
import random
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from context import dumps
from scenarios import make_group
from runtime import oracle, Episode
from protocol import VERSION, format_call, validate_target

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent

def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(dumps(r)+'\n' for r in rows))


def negative_response(r):
    st=r['subtype'];ev=r.get('evidence',{})
    if st=='missing_required':
        key=ev['request']['id_key']
        return f'Please provide the actual {key}; the message reference is not the record identifier.'
    if st=='scope_mismatch':return 'The available tools do not support the requested site. I cannot substitute another site.'
    if st=='unsupported_detail':return 'The required detail format is not supported by these tools. I cannot substitute a different format.'
    if st=='operation_mismatch':return 'The available tools cannot perform the requested modification; they only support read operations.'
    if st=='nearby_capability':return 'These tools return identifiers only and cannot retrieve the requested record details.'
    if st=='no_tools':return 'No tool is available to retrieve that record.'
    raise ValueError(st)


def retention(split,count,tokenizer):
    old=ROOT/'rl_data/tool_single_v3'
    manifests=[json.loads(l) for l in (old/'manifest.jsonl').open() if l.strip()]
    candidates=[r for r in manifests if r['output_split']==split]
    source={r['extra_info']['index']:r for r in pq.read_table(old/f'{split}.parquet').to_pylist()}
    rng=random.Random('retention-mt1-'+split)
    positive=[r for r in candidates if r['calls']];rng.shuffle(positive)
    negatives=[r for r in candidates if not r['calls'] and r['subtype'] in ['missing_required','no_tools','scope_mismatch','unsupported_detail','operation_mismatch','nearby_capability']]
    rng.shuffle(negatives)
    selected=positive[:int(count*.7)]+negatives[:count-int(count*.7)]
    assert len(selected)==count
    conversations=[];decisions=[];rl=[]
    for r in selected:
        original=source[r['index']];prompt=original['prompt'];response='\n'.join(format_call(call) for call in r['calls']) if r['calls'] else negative_response(r)
        sid='retention-'+r['index']
        prompt_text=tokenizer.apply_chat_template(prompt,tokenize=False,add_generation_prompt=True,enable_thinking=True)
        n=len(tokenizer.encode(prompt_text,add_special_tokens=False))
        conversations.append({'id':sid,'group_id':sid,'kind':'retention','mode':r['subtype'],'messages':prompt+[{'role':'assistant','content':response}],'source_index':r['index']})
        decisions.append({'id':sid+'-0','scenario_id':sid,'group_id':sid,'split':split,'kind':'retention','mode':r['subtype'],
                          'prompt_messages':prompt,'response':response,'prompt_tokens':n,'phase':0,'blocked':not bool(r['calls'])})
        rl.append(original) # Byte-equivalent values; still uses the original single_v3 reward.
    return conversations,decisions,rl


WORKER_TOKENIZER=None
def init_worker():
    global WORKER_TOKENIZER
    WORKER_TOKENIZER=AutoTokenizer.from_pretrained(os.environ.get("GRPO_BASE_MODEL", "Qwen/Qwen3-1.7B"),local_files_only=True)

def build_group(item):
    split,index=item;bundle=[]
    for s in make_group(split,index):
        ep=oracle(s,WORKER_TOKENIZER)
        bundle.append((s,{'messages':ep.full_messages,'trace':ep.trace,'decisions':ep.decisions,'reward':ep.reward,
                           'compactions':ep.context.compactions,'archive_data':ep.archive.data,
                           'initial':Episode(s,WORKER_TOKENIZER).request()}))
    return bundle


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'rl_data/tool_multiturn_v1_bfcl_v2');p.add_argument('--groups-train',type=int,default=320);p.add_argument('--groups-dev',type=int,default=40);p.add_argument('--groups-test',type=int,default=40);p.add_argument('--no-retention',action='store_true');p.add_argument('--workers',type=int,default=8);args=p.parse_args()
    out=args.output
    if out.exists() and any(out.iterdir()):raise ValueError('Use a fresh output directory; releases are immutable')
    out.mkdir(parents=True,exist_ok=True)
    tokenizer=AutoTokenizer.from_pretrained(os.environ.get("GRPO_BASE_MODEL", "Qwen/Qwen3-1.7B"),local_files_only=True)
    report={'version':'tool_multiturn_v1','output_protocol':VERSION,'seed':'multi_v1:<split>:<group_index>','benchmark_content_used_for_generation':False,
            'sft_rl_train_scenario_reuse':'intentional; same train tasks, distinct stage representations',
            'splits':{},'context':{'model_limit':40960,'max_input_tokens':12288,'max_output_tokens':2048,'long_observation_archive':True},
            'limitations':['Finite controlled templates and three related versioned state machines; not natural-user data.',
                          'Split-specific tool namespaces, entities, wording templates and scenario groups; abstract capability patterns and simulator mechanics are intentionally shared.',
                          'User clarification/capability-restoration follows a deterministic script with a lexical gate, not a general user simulator.',
                          'Retention references are inherited single-turn labels; only new simulated trajectories are execution-verified.',
                          'RL episodes require the supplied interaction runner/custom agent loop; the old single_v3 synchronous single-response trainer cannot use them directly.']}
    pool=concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn'),initializer=init_worker)
    for split,n_groups in [('train',args.groups_train),('dev',args.groups_dev),('test',args.groups_test)]:
        scenarios=[];conversations=[];decisions=[];rl=[];token_counts=[];archive_count=0
        (out/'archives'/split).mkdir(parents=True,exist_ok=True)
        for i,bundle in enumerate(pool.map(build_group,[(split,i) for i in range(n_groups)])):
            for s,payload in bundle:
                ep=SimpleNamespace(**payload,context=SimpleNamespace(compactions=payload['compactions']),archive=SimpleNamespace(data=payload['archive_data']));sid=s['id']
                assert all(x['check']['success'] for x in ep.trace if x['kind']=='turn_end')
                scenarios.append(s)
                conversations.append({'id':sid,'group_id':s['group_id'],'kind':'simulated','mode':s['mode'],'domain':s['domain'],
                                      'messages':ep.messages,'trace':ep.trace,'reward':ep.reward,'context_compactions':ep.context.compactions})
                for j,d in enumerate(ep.decisions):
                    decisions.append({'id':sid+f'-{j}','scenario_id':sid,'group_id':s['group_id'],'split':split,'kind':'simulated','mode':s['mode'],**d})
                    token_counts.append(d['prompt_tokens'])
                initial=payload['initial']
                rl.append({'data_source':'tool_multiturn_v1','prompt':initial['messages'],'ability':'stateful_tool_interaction',
                           'reward_model':{'style':'environment','ground_truth':''},
                           'extra_info':{'scenario_id':sid,'group_id':s['group_id'],'split':split,'scenario_file':str(out/'scenarios'/f'{split}.jsonl'),
                                         'mode':s['mode'],'domain':s['domain'],'max_steps':48,'max_steps_per_user_turn':12}})
                if ep.archive.data:
                    (out/'archives'/split/f'{sid}.json').write_text(dumps(ep.archive.data)+'\n');archive_count+=1
            if (i+1)%20==0:print(split,i+1,'groups verified',flush=True)
        write(out/'scenarios'/f'{split}.jsonl',scenarios)
        write(out/'rl'/f'{split}.jsonl',rl);pq.write_table(pa.Table.from_pylist(rl),out/'rl'/f'{split}.parquet')
        keep=0
        if split!='test' and not args.no_retention:
            keep=600 if split=='train' else 120
            cs,ds,rs=retention(split,keep,tokenizer);conversations+=cs;decisions+=ds
            write(out/'retention'/f'{split}.jsonl',rs);pq.write_table(pa.Table.from_pylist(rs),out/'retention'/f'{split}.parquet')
        # Each decision trains ONLY the next assistant response. This preserves the
        # actual bounded prompt used online and avoids teacher labels on tool/user text.
        max_total=0
        for d in decisions:
            validate_target(d['response'])
            n=d['prompt_tokens']+len(tokenizer.encode(d['response']+tokenizer.eos_token,add_special_tokens=False))
            assert n<=14336,(d['id'],n)
            d['total_tokens']=n;max_total=max(max_total,n)
        random.Random('shuffle-'+split).shuffle(decisions)
        write(out/'sft'/f'{split}_conversations.jsonl',conversations)
        write(out/'sft'/f'{split}.jsonl',decisions)
        pq.write_table(pa.Table.from_pylist(decisions),out/'sft'/f'{split}.parquet')
        report['splits'][split]={'simulated_scenarios':len(scenarios),'contrast_groups':n_groups,'retention_scenarios':keep,
                               'logical_training_items':len(scenarios)+keep,'sft_decision_windows':len(decisions),
                               'modes':dict(collections.Counter(s['mode'] for s in scenarios)),
                               'domains':dict(collections.Counter(s['domain'] for s in scenarios)),
                               'max_prompt_tokens':max(d['prompt_tokens'] for d in decisions),'max_sft_tokens':max_total,
                               'archive_scenarios':archive_count,
                               'context_compacted_scenarios':sum(c.get('context_compactions',0)>0 for c in conversations),
                               'history_retrieval_steps':sum(e['kind']=='tool' and e['call']['name']=='context_read' and not e['call']['arguments'].get('path') for c in conversations for e in c.get('trace',[])),
                               'assistant_call_targets':sum('<tool_call>' in d['response'] for d in decisions),
                               'assistant_text_targets':sum('<tool_call>' not in d['response'] for d in decisions),
                               'blocked_text_targets':sum(d['blocked'] and '<tool_call>' not in d['response'] for d in decisions)}
        print(split,report['splits'][split],flush=True)
    pool.shutdown()
    report['builder_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')}
    report['parent_manifest_sha256']=hashlib.sha256((ROOT/'rl_data/tool_single_v3/manifest.jsonl').read_bytes()).hexdigest()
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('Built',out,flush=True)


if __name__=='__main__':main()
