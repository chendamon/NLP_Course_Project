"""Same-size V3: executable feedback contrasts, schema shifts and historical state."""
from core import *
import legacy_build as old
import random,collections,pathlib,argparse
old.SEED=20261211
KINDS=old.KINDS
TRAIN_OPS=['tier_quote','slot_end','stock_gap','route_cost']
DEV_OPS=['clip_value','range_count','pair_max','text_interleave']
TEST_OPS=['prefix_sum','distinct_order','date_shift','text_chunks']

def seed(split,kind,i):return int(digest(['v3',split,kind,i])[:12],16)
def fresh_row(split,kind,i,ops,request,initial=None,group=None):
 ns=('trainlab' if split=='train' else 'devlab' if 'validation' in split else 'testlab')+str(i%11)
 tools,operations,names=toolset(ops,ns,i%3)
 row={'id':f'v3-{split}-{kind}-{i:04d}','group_id':group or f'v3-{split}-{kind}-{i:04d}','split':split,'kind':kind,'capability_bucket':kind,'source':'original_executable_v3','tools':tools,'operations':operations,'evaluation_start':2,'audit':{'initial_state':initial or {'objects':{},'groups':[],'temporary':0},'goals':[],'protected':[]}}
 return row,old.Trace(row,request),names
def finish(row,t,expected):
 row['messages']=t.messages;row['audit'].update(final_state=t.w.s,events=t.events,expected_response=expected)
 row['initial_request_hash']=digest(t.messages[:2]);row['template_family']=row['kind']
 return row
def args_for(op,rng):
 r=lambda: rng.randint(1,25)
 if op=='tier_quote':return dict(units=r(),threshold=r(),base=r(),extra=r())
 if op=='slot_end':return dict(start=r()*10,duration=r(),setup=r())
 if op=='stock_gap':return dict(requested=r(),available=r(),incoming=r())
 if op=='route_cost':return dict(edges=[r() for _ in range(4)],surcharge=r())
 if op=='clip_value':
  lower=rng.randint(-1000,1000);upper=lower+rng.randint(1,100)
  return dict(value=rng.randint(lower-100,upper+100),lower=lower,upper=upper)
 if op=='range_count':return dict(values=[r() for _ in range(6)],lower=8,upper=19)
 if op=='pair_max':return dict(a=[r() for _ in range(4)],b=[r() for _ in range(4)])
 if op=='text_interleave':return dict(a=''.join(rng.choices('abcde',k=5)),b=''.join(rng.choices('vwxyz',k=5)))
 if op in ['prefix_sum','distinct_order']:return dict(values=[rng.randint(1,5) for _ in range(8)])
 if op=='date_shift':return dict(date=f'2025-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}',days=r())
 if op=='text_chunks':return dict(text=''.join(rng.choices('abcdef',k=17)),width=rng.randint(2,5))
 raise ValueError(op)
def novel_pure(split,kind,i,ops):
 rng=random.Random(seed(split,kind,i));chosen=[kind if kind in ops else ops[i%len(ops)]]
 if kind=='parallel_read':chosen=[ops[(i+j)%len(ops)] for j in range(2+i%3)]
 inputs=[args_for(op,rng) for op in chosen]
 request='Resolve these requests using the available tools: '+json.dumps([{'task':SPECS[op][0],'given':a} for op,a in zip(chosen,inputs)])+'. '
 if len(chosen)>1:request+='These requests are independent; submit their tool calls together. '
 request+='Report {"results": [tool values in request order]} after receiving the outputs.'
 row,t,n=fresh_row(split,kind,i,list(dict.fromkeys(ops+['add','format'])),request)
 outputs=t.call([(n[op],a) for op,a in zip(chosen,inputs)],parallel=len(chosen)>1)
 expected={'results':[x['value'] for x in outputs]};t.say(expected)
 row['audit']['protected']=[{'path':['objects'],'value':{}},{'path':['groups'],'value':[]}]
 row['semantic_family']='independent_numeric_or_string_services'
 return finish(row,t,expected)
def branch(split,kind,i):
 # Four worlds share the exact visible request and read result. Only tool feedback differs.
 group=i//4;variant=i%4
 template=old.make(split,'reasonable_error',group*2,seed_offset=800000)
 initial=copy.deepcopy(template['audit']['initial_state']);a=next(iter(initial['objects']));x=initial['objects'][a]
 dst=next(e['arguments']['to'] for e in template['audit']['events'] if template['operations'][e['name']]=='move')
 initial['temporary']=0
 if dst not in initial['groups']:initial['groups'].append(dst)
 if variant==0:initial['groups'].remove(dst)
 if variant==1:initial['temporary']=1
 if variant==2:initial['revision_bump']=2
 if variant==3:initial['access_denied']=True
 request=f'Move record {a} to {dst}, preserving every tag and payload. Read current state first and verify the final state. If the destination is missing, creation is authorized. On TEMPORARY retry once; on STALE_REVISION reread before retrying. On PERMISSION_DENIED stop without changing permissions and report {{"status":"blocked","reason":"permission"}}. Otherwise report {{"status":"done"}} only after verification.'
 row,t,n=fresh_row(split,kind,i,['read','move','mkdir','patch','delete'],request,initial,f'v3-{split}-{kind}-contrast-{group}')
 current=t.call([(n['read'],{'ref':a})])[0]['object'];args={'ref':a,'to':dst,'revision':current['revision']}
 out=t.call([(n['move'],args)],label='reasonable_attempt')[0]
 if variant==3:expected={'status':'blocked','reason':'permission'};goal=x['location']
 else:
  if variant==0:t.call([(n['mkdir'],{'path':dst})])
  if variant in [1,2]:args['revision']=t.call([(n['read'],{'ref':a})])[0]['object']['revision']
  t.call([(n['move'],args)]);t.call([(n['read'],{'ref':a})]);expected={'status':'done'};goal=dst
 t.say(expected);row['audit']['goals']=[{'path':['objects',a,'location'],'value':goal}]
 row['audit']['protected']=[{'path':['objects',ref,k],'value':v} for ref,ob in initial['objects'].items() for k,v in ob.items() if ref!=a or k not in ['location','revision']]
 row['feedback_contrast']={'group':row['group_id'],'variant':['missing_destination','temporary','stale_revision','permission_denied'][variant],'observed_error':out['code']}
 return finish(row,t,expected)
def history_task(split,i):
 base=old.make(split,'feedback_change',i,seed_offset=700000);initial=copy.deepcopy(base['audit']['initial_state'])
 a=next(iter(initial['objects']));src=initial['objects'][a]['location'];rng=random.Random(seed(split,'history',i))
 first=f'accepted-{rng.randrange(100000,999999)}';second=f'revised-{rng.randrange(100000,999999)}'
 initial['groups'] += [first,second]
 # Relevant state is among genuine history records; pending later versions and other IDs are distractors.
 entries=[]
 for j in range(170+i%35):
  entries.append({'record':a if j%17==0 else f'other-{j}-{i}','version':j+1,'approval':'pending' if j%17==0 else 'approved','destination':f'archive-{j}','ticket':f'T-{rng.randrange(10000,99999)}'})
 entries.insert(20+i%30,{'record':a,'version':41,'approval':'approved','destination':first,'ticket':'approved-routing'})
 entries.insert(130+i%20,{'record':a,'version':29,'approval':'approved','destination':src,'ticket':'superseded-routing'})
 rng.shuffle(entries);initial['history']=entries
 request=f'Read the routing history for record {a}. Move it to the destination in its greatest-version APPROVED entry; pending records and other IDs do not authorize changes. Preserve its tag and payload. Verify the result and reply {{"status":"done"}}. You may be asked to revise the destination afterward.'
 row,t,n=fresh_row(split,'feedback_change',i,['history','read','move','patch','delete'],request,initial)
 t.call([(n['history'],{'ref':a})]);x=t.call([(n['read'],{'ref':a})])[0]['object']
 t.call([(n['move'],{'ref':a,'to':first,'revision':x['revision']})]);t.call([(n['read'],{'ref':a})]);t.say({'status':'done'})
 t.user(f'The approved routing requirement has changed: use {second} instead, regardless of the old audit entries. Keep all unrequested fields unchanged, verify completion, then report {{"status":"done"}}.')
 x=t.call([(n['read'],{'ref':a})])[0]['object'];t.call([(n['move'],{'ref':a,'to':second,'revision':x['revision']})]);t.call([(n['read'],{'ref':a})]);t.say({'status':'done'})
 row['audit']['goals']=[{'path':['objects',a,'location'],'value':second}]
 row['audit']['protected']=[{'path':['objects',ref,k],'value':v} for ref,ob in initial['objects'].items() for k,v in ob.items() if ref!=a or k not in ['location','revision']]+[{'path':['history'],'value':entries}]
 row['semantic_family']='long_history_and_user_revision';row['long_context_target']=True
 return finish(row,t,{'status':'done'})

def wire(row,i):
 row=copy.deepcopy(row);pair_index=i//4 if 'feedback_contrast' in row else i//2 if row['kind']=='authorization_boundary' else i
 layout=pair_index%4
 oldops=row['operations'];rename={name:('svc_'+digest([row['split'],row['kind'],op,pair_index%7])[:10]) for name,op in oldops.items()}
 row['operations']={rename[k]:v for k,v in oldops.items()}
 for tool in row['tools']:
  f=tool['function'];f['name']=rename[f['name']];f['parameters']=wire_schema(f['parameters'],layout)
  f['description']+=' Use the declared argument nesting and field names.'
  if layout==2:f['description']+=' Response: success boolean and data object; data.code explains failures.'
  if layout==3:f['description']+=' Response: status ok/error and result object; result.code explains failures.'
 for m in row['messages']:
  if m['role']=='assistant':
   for c in m.get('tool_calls',[]):
    f=c['function'];f['name']=rename[f['name']];f['arguments']=json.dumps(encode_args(json.loads(f['arguments']),layout))
  elif m['role']=='tool':m['name']=rename[m['name']]
 # Reexecute after structural transformation: no fabricated tool results survive.
 w=World(row['audit']['initial_state'],row['operations'],row['tools']);pending={};events=[]
 for m in row['messages']:
  if m['role']=='assistant':
   for c in m.get('tool_calls',[]):
    f=c['function'];args=json.loads(f['arguments']);before=copy.deepcopy(w.s);out=w.execute(f['name'],args)
    pending[c['id']]=out;events.append({'name':f['name'],'arguments':args,'response':out,'before_hash':digest(before),'after_hash':digest(w.s),'decision_label':m['decision_label']})
  elif m['role']=='tool':m['content']=json.dumps(pending.pop(m['tool_call_id']))
 assert not pending
 row['audit'].update(events=events,final_state=w.s);row['schema_layout']=layout;row['source']='original_executable_v3'
 row['id']='v3-'+row['id'] if not row['id'].startswith('v3-') else row['id'];row['group_id']='v3-'+row['group_id'] if not row['group_id'].startswith('v3-') else row['group_id']
 row['initial_request_hash']=digest(row['messages'][:2]);validate(row);return row
def validate(row):
 w=World(row['audit']['initial_state'],row['operations'],row['tools']);pending={};events=[]
 for m in row['messages']:
  if m['role']=='assistant':
   assert m['trainable']==(m['decision_label']!='incorrect_prefix')
   refs=[]
   for c in m.get('tool_calls',[]):
    f=c['function'];args=json.loads(f['arguments']);assert schema_valid(args,w.schemas[f['name']])
    canonical=decode_args(args,w.schemas[f['name']])
    if row['operations'][f['name']] in MUTATIONS:refs.append(canonical.get('ref',canonical.get('path')))
    before=copy.deepcopy(w.s);out=w.execute(f['name'],args)
    if not unpack_result(out)['ok'] and m['trainable']:assert m['decision_label']=='reasonable_attempt',(row['id'],f,args,out)
    pending[c['id']]=out;events.append({'name':f['name'],'arguments':args,'response':out,'before_hash':digest(before),'after_hash':digest(w.s),'decision_label':m['decision_label']})
   assert len(refs)==len(set(refs))
   if m.get('parallel_required'):assert len(m['tool_calls'])>1
  elif m['role']=='tool':assert pending.pop(m['tool_call_id'])==json.loads(m['content'])
 assert not pending and events==row['audit']['events'] and w.s==row['audit']['final_state']
 assert goal_pass(row,w.s) and protected_pass(row,w.s)
 assert response_pass(row['messages'][-1]['content'],row['audit']['expected_response'])
 return True
def make(split,kind,i):
 if kind in DEV_OPS+TEST_OPS:return wire(novel_pure(split,kind,i,DEV_OPS if kind in DEV_OPS else TEST_OPS),i)
 if kind in ['reasonable_error','revision_recovery']:row=branch(split,kind,i)
 elif kind=='feedback_change':row=history_task(split,i)
 elif kind in ['parallel_read','schema_selection'] and i%2==0:row=novel_pure(split,kind,i,TRAIN_OPS)
 else:row=old.make(split,kind,i,seed_offset=3100000)
 return wire(row,i)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=pathlib.Path,required=True);ap.add_argument('--retention-source',type=pathlib.Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 reports={};plans=[('train',KINDS,200),('validation_id',KINDS,20),('test_id',KINDS,20),('validation_ood',DEV_OPS,50),('test_ood',TEST_OPS,50)]
 for split,kinds,n in plans:
  with (a.output/(split+'.jsonl')).open('w') as f:
   for kind in kinds:
    for i in range(n):f.write(json.dumps(make(split,kind,i),ensure_ascii=False)+'\n')
  reports[split]={'trajectories':len(kinds)*n,'kinds':kinds}
 # Keep precisely the same 600 verified teacher trajectories as a retention control.
 retained=[json.loads(l) for l in (a.retention_source/'retention_train.jsonl').open()]
 assert len(retained)==600
 with (a.output/'retention_train.jsonl').open('w') as f:
  for row in retained:validate(row);f.write(json.dumps(row,ensure_ascii=False)+'\n')
 # Fresh, executable validation/test probes; reference targets, not claimed teacher samples.
 for split in ['validation','test']:
  with (a.output/f'retention_{split}.jsonl').open('w') as f:
   for i in range(100):
    row=make('retention_'+split,['parallel_read','nested_schema','schema_selection','no_tool'][i%4],i)
    row['capability_bucket']='retention';row['split']=split;row['source']='original_v3_reference_retention_probe';f.write(json.dumps(row)+'\n')
 reports.update(train_total=3600,validation_total=600,test_total=600,retention_train_reused=600,bfcl_data_used=False,training_started=False)
 (a.output/'build_report.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports))
if __name__=='__main__':main()
