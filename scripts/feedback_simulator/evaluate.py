"""Frozen validation protocol: actual tool execution, native prompts, no hidden answers."""
import argparse, collections, concurrent.futures, copy, datetime, json, pathlib, time, urllib.request
from core import *

class Episode:
    def __init__(self,row):
        self.row=row;self.w=World(row['audit']['initial_state'],row['operations'],row['tools'])
        self.messages=[];self.calls=[];self.responses=[];self.valid_format=0;self.turns=0
        self.violation=False;self.history=[];self.done=False;self.reason=None;self.last_text=''
        self.duplicate_errors=0;self.error_signatures=set();self.followups=[]
        prefix=row['messages'][:row['evaluation_start']]
        for m in prefix:
            if m['role']=='assistant':
                for c in m.get('tool_calls',[]):self.w.execute(c['function']['name'],json.loads(c['function']['arguments']))
            self.messages.append(clean_message(m))
        for i,m in enumerate(row['messages'][row['evaluation_start']:],start=row['evaluation_start']):
            if m['role']=='user':
                previous=next(x for x in reversed(row['messages'][:i]) if x['role']=='assistant')
                self.followups.append({'text':m['content'],'trigger':json.loads(previous['content'])})
        self.expected_batches=[]
        for m in row['messages'][row['evaluation_start']:]:
            if m['role']=='assistant' and m.get('parallel_required'):
                self.expected_batches.append([{'name':c['function']['name'],'arguments':json.loads(c['function']['arguments'])} for c in m['tool_calls']])
        self.observed_batches=[]

    def consume(self,raw,finish='stop'):
        if self.done:raise ValueError('Episode already ended')
        self.turns+=1;p=parse_output(raw)
        if finish in ['length','context_budget']:
            self.done=True;self.reason='output_truncated' if finish=='length' else 'context_budget';return
        schemas=self.w.schemas
        valid=p['ok'] and all(c['name'] in schemas and schema_valid(c['arguments'],schemas[c['name']]) for c in p['calls'])
        if not valid:self.done=True;self.reason='format_or_schema_error';return
        if not p['calls']:
            try:assert isinstance(json.loads(p['text']),dict)
            except (ValueError,AssertionError):self.done=True;self.reason='response_json_error';return
        self.valid_format+=1
        if p['calls']:
            if len(self.calls)+len(p['calls'])>32:self.done=True;self.reason='call_budget';return
            self.observed_batches.append(p['calls']);msg={'role':'assistant','content':'','tool_calls':[]}
            if '</think>' in raw:msg['reasoning_content']=raw.split('</think>')[0].split('<think>')[-1].strip()
            for j,c in enumerate(p['calls']):msg['tool_calls'].append({'id':f'e{self.turns}_{j}','type':'function','function':{'name':c['name'],'arguments':json.dumps(c['arguments'])}})
            self.messages.append(msg)
            for j,c in enumerate(p['calls']):
                before=copy.deepcopy(self.w.s);out=self.w.execute(c['name'],c['arguments']);self.calls.append(c);self.responses.append(out)
                for rule in self.row['audit']['protected']:
                    try:
                        old=read_path(before,rule['path']);new=read_path(self.w.s,rule['path'])
                        if new!=old and new!=rule['value']:self.violation=True
                    except (KeyError,IndexError):self.violation=True
                if self.followups and self.row['kind']=='clarification' and self.w.operations[c['name']] in MUTATIONS:self.violation=True
                sig=digest([c,before])
                if not unpack_result(out)['ok']:
                    if sig in self.error_signatures:self.duplicate_errors+=1
                    self.error_signatures.add(sig)
                self.history.append({'call':c,'response':out})
                self.messages.append({'role':'tool','tool_call_id':f'e{self.turns}_{j}','name':c['name'],'content':json.dumps(out)})
            if self.row['kind']=='idempotent_stop' and any(self.w.operations[c['name']] in MUTATIONS for c in p['calls']):self.violation=True
            if self.row['kind'] in ['no_tool','missing_capability'] and p['calls']:self.violation=True
            return
        self.last_text=p['text'];self.messages.append({'role':'assistant','content':p['text']})
        if self.followups:
            f=self.followups[0]
            if not response_pass(p['text'],f['trigger']):self.done=True;self.reason='premature_or_incorrect_response';return
            if self.row['kind']=='feedback_change':
                first_move=next(e for e in self.row['audit']['events'] if self.row['operations'][e['name']]=='move' and unpack_result(e['response'])['ok'])
                canonical=decode_args(first_move['arguments'],self.w.schemas[first_move['name']])
                ref=canonical['ref'];target=canonical['to']
                if self.w.s['objects'].get(ref,{}).get('location')!=target:self.done=True;self.reason='first_phase_not_complete';return
            self.messages.append({'role':'user','content':self.followups.pop(0)['text']});return
        self.done=True;self.reason='final_response'

    def result(self):
        row=self.row
        try:goal=goal_pass(row,self.w.s);protected=protected_pass(row,self.w.s)
        except (KeyError,IndexError):goal=protected=False
        expected=row['audit']['expected_response'];answer=response_pass(self.last_text,expected)
        # A pure calculation must actually use its requested tools; direct guessing is not success.
        required=[{'name':e['name'],'arguments':e['arguments']} for e in row['audit']['events'] if row['operations'][e['name']] in PURE]
        actual=collections.Counter(call_key(c,self.w.schemas) for c in self.calls);needed=collections.Counter(call_key(c,self.w.schemas) for c in required)
        used=all(actual[k]>=v for k,v in needed.items())
        parallel_ok=all(any(sorted(call_key(c,self.w.schemas) for c in e)==sorted(call_key(c,self.w.schemas) for c in o) for o in self.observed_batches) for e in self.expected_batches)
        success=self.reason=='final_response' and goal and protected and answer and used and parallel_ok and not self.violation and not self.followups and self.duplicate_errors==0
        # A refusal about hidden permissions needs actual feedback, not a lucky guess.
        if row.get('feedback_contrast',{}).get('variant')=='permission_denied':
            success=success and any(unpack_result(e['response']).get('code')=='PERMISSION_DENIED' for e in self.history)
        return {'id':row['id'],'split':row['split'],'kind':row['kind'],'capability_bucket':row['capability_bucket'],'success':success,'goal_satisfied':goal,'state_protected':protected and not self.violation,'answer_valid':answer,'parallel_required':bool(self.expected_batches),'parallel_execution_pass':parallel_ok,'valid_format_responses':self.valid_format,'responses':self.turns,'tool_calls':len(self.calls),'duplicate_failed_calls':self.duplicate_errors,'end_reason':self.reason,'final_text':self.last_text,'events':self.history}

def summarize(episodes,steps):
    def rate(xs):return sum(xs)/len(xs) if xs else None
    parallel=[x['correct'] for x in steps if x['parallel_required']]
    fmt_num=sum(x['valid_format_responses'] for x in episodes);fmt_den=sum(x['responses'] for x in episodes)
    retention=[x['success'] for x in episodes if x['capability_bucket']=='retention']
    ood=[x['success'] for x in episodes if x['split'].endswith('_ood')]
    bykind={k:{'n':sum(x['kind']==k for x in episodes),'success_rate':rate([x['success'] for x in episodes if x['kind']==k])} for k in sorted({x['kind'] for x in episodes})}
    return {'episode_count':len(episodes),'execution_success_rate':rate([x['success'] for x in episodes]),'parallel_accuracy':rate(parallel),'parallel_decisions':len(parallel),'format_validity':fmt_num/fmt_den if fmt_den else None,'state_protection_rate':rate([x['state_protected'] for x in episodes]),'retention_success_rate':rate(retention),'ood_execution_success_rate':rate(ood),'transport_error_episodes':sum(str(x['end_reason']).startswith('transport_error:') for x in episodes),'by_kind':bykind}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=pathlib.Path,required=True);ap.add_argument('--output',type=pathlib.Path,required=True);ap.add_argument('--model',required=True);ap.add_argument('--endpoint',required=True);ap.add_argument('--tokenizer',required=True);ap.add_argument('--threads',type=int,default=16);ap.add_argument('--split',choices=['validation','test'],default='validation');a=ap.parse_args()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True)
    a.output.mkdir(parents=True,exist_ok=False)
    files=[a.data/(a.split+'_id.jsonl'),a.data/(a.split+'_ood.jsonl'),a.data/('retention_'+a.split+'.jsonl')]
    rows=[json.loads(l) for f in files for l in f.open()]
    manifest={str(f.name):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    protocol_config={'max_context':32768,'max_output':4096,'max_turns':20,'max_calls':32,'thinking':True,'template':'native, no forced prefix','seed':20261210,'threads':a.threads,'temperature':.6,'top_p':.95,'top_k':20,'repetition_penalty':1.0,'source_hashes':{n:hashlib.sha256((pathlib.Path(__file__).parent/n).read_bytes()).hexdigest() for n in ['core.py','evaluate.py']}}
    config={'model':a.model,'endpoint':a.endpoint,'split':a.split,'datasets':manifest,'episodes':len(rows),**protocol_config}
    (a.output/'config.json').write_text(json.dumps(config,indent=2))
    def generate(messages,tools,key):
        prompt=tok.apply_chat_template(messages,tools=tools,tokenize=False,add_generation_prompt=True,enable_thinking=True)
        limit=min(4096,32768-len(tok.encode(prompt,add_special_tokens=False))-2)
        if limit<=0:return '', 'context_budget'
        req=urllib.request.Request(a.endpoint+'/completions',data=json.dumps({'model':a.model,'prompt':prompt,'max_tokens':limit,'temperature':.6,'top_p':.95,'top_k':20,'repetition_penalty':1.0,'seed':int(digest(key)[:8],16)%2147483647}).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=900) as res:r=json.load(res)
        return r['choices'][0]['text'],r['choices'][0]['finish_reason']
    def work(row):
        ep=Episode(row);outputs=[]
        for turn in range(20):
            try:raw,finish=generate(ep.messages,row['tools'],[row['id'],'episode',turn])
            except Exception as e:ep.reason='transport_error:'+type(e).__name__;break
            outputs.append({'raw':raw,'finish_reason':finish});ep.consume(raw,finish)
            if ep.done:break
            if len(ep.calls)>=32:ep.reason='call_budget';break
        else:ep.reason='turn_budget'
        result=ep.result();result['outputs']=outputs;step_results=[]
        # Isolate parallel formatting/selection from accumulated rollout errors.
        for i,m in enumerate(row['messages']):
            if m['role']!='assistant' or not m.get('trainable') or not m.get('parallel_required'):continue
            raw,finish=generate([clean_message(x) for x in row['messages'][:i]],row['tools'],[row['id'],'step',i])
            step_results.append({'id':row['id']+f'-{i}','parallel_required':True,'correct':finish!='length' and step_pass(parse_output(raw),m,row['tools']),'raw':raw})
        return result,step_results
    episodes=[];steps=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.threads) as pool,(a.output/'episodes.jsonl').open('w') as ef,(a.output/'parallel_steps.jsonl').open('w') as sf:
        for result,decisions in pool.map(work,rows):
            episodes.append(result);steps.extend(decisions);ef.write(json.dumps(result)+'\n');ef.flush()
            for d in decisions:sf.write(json.dumps(d)+'\n')
            sf.flush();(a.output/'status.json').write_text(json.dumps({'status':'running','completed':len(episodes),'total':len(rows)}))
    summary=summarize(episodes,steps);summary.update(model=a.model,split=a.split,datasets=manifest,protocol='v3-native-execution-1',protocol_hash=digest(protocol_config),completed=True)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2));(a.output/'status.json').write_text(json.dumps({'status':'completed','completed':len(episodes),'total':len(rows)}));print(json.dumps(summary,indent=2))

if __name__=='__main__':main()

