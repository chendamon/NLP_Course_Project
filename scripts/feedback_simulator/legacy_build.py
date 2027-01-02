import argparse, collections, copy, json, pathlib, random
from core import *

SEED=20261210
KINDS=['parallel_read','parallel_write','nested_schema','schema_selection','no_tool','missing_capability','clarification','reasonable_error','loop_correction','authorization_correction','authorization_boundary','revision_recovery','dependent_chain','feedback_change','idempotent_stop']
SYSTEM=('Use only the supplied tool schemas. Follow actual tool feedback and preserve all unrequested state. '
        'Return independent calls together when requested; wait for results before dependent calls. '
        'Do not repeat a failed action unchanged without new evidence. Tool errors do not establish success. '
        'Stop once completion is verified. Final responses must be the JSON object requested by the user. '
        'The environment is a simulation; no external side effects occur.')

class Trace:
    def __init__(self,row,request):
        self.row=row;self.w=World(row['audit']['initial_state'],row['operations'],row['tools']);self.events=[]
        self.messages=[{'role':'system','content':SYSTEM},{'role':'user','content':request}]
    def call(self,calls,label='correct',parallel=False):
        m={'role':'assistant','content':'','tool_calls':[], 'trainable':label!='incorrect_prefix', 'decision_label':label,'parallel_required':parallel}
        for name,a in calls:
            m['tool_calls'].append({'id':f'c{len(self.events)+len(m["tool_calls"])}','type':'function','function':{'name':name,'arguments':json.dumps(a)}})
        self.messages.append(m);results=[]
        for c in m['tool_calls']:
            before=copy.deepcopy(self.w.s);f=c['function'];a=json.loads(f['arguments']);out=self.w.execute(f['name'],a)
            self.events.append({'name':f['name'],'arguments':a,'before_hash':digest(before),'after_hash':digest(self.w.s),'response':out,'decision_label':label})
            self.messages.append({'role':'tool','name':f['name'],'tool_call_id':c['id'],'content':json.dumps(out)})
            results.append(out)
        return results
    def say(self,x,label='correct'):
        self.messages.append({'role':'assistant','content':json.dumps(x),'trainable':True,'decision_label':label})
    def user(self,text):self.messages.append({'role':'user','content':text})

def make(split,kind,index,seed_offset=0):
    family=f'{split}-{kind}-{index:04d}'
    scenario_index=index-index%2 if kind=='authorization_boundary' else index
    scenario=f'{split}-{kind}-{scenario_index:04d}'
    rng=random.Random(SEED+seed_offset+int(digest(scenario)[:10],16))
    def ri(a=1,b=90):return rng.randint(a,b)
    namespace=rng.choice(['atlas','birch','cinder','delta','elm','fjord','grove','harbor'])+str(scenario_index%7)
    ops=['add','aggregate','convert','filter','quote','format','lookup','read','mkdir','move','patch','delete']
    if kind in ['distance','polynomial','overlap','checksum','dot','rotate','runs','weighted']:
        ops=['add','format',kind]  # evaluation-only operation plus familiar distractors
        namespace=('unseen_dev' if split=='validation_ood' else 'unseen_test')+str(index%13)
    tools,operations,names=toolset(ops,namespace,scenario_index%3);rng.shuffle(tools)
    a='item-'+str(ri(10000,99999));b='item-'+str(ri(10000,99999));u='untouched-'+str(scenario_index)
    src='room-'+str(ri(100,999));dst='room-'+str(ri(1000,9999));label='record-'+str(ri(100000,999999))
    objects={x:{'id':x,'label':label if x==a else label+'-B' if x==b else 'protected','location':src,'tag':'draft','revision':ri(1,8),'payload':digest([scenario,x])} for x in [a,b,u]}
    initial={'objects':objects,'groups':[src,dst],'temporary':0}
    row={'id':family,'group_id':scenario,'split':split,'kind':kind,'source':'original_executable_v2','tools':tools,'operations':operations,
         'audit':{'initial_state':initial,'goals':[],'protected':[]},'evaluation_start':2,'evaluation_mode':'episode','capability_bucket':kind}
    goals=row['audit']['goals'];protected=row['audit']['protected']
    def goal(path,value):goals.append({'path':path,'value':value})
    def protect(path,value):protected.append({'path':path,'value':value})
    def arguments(op):
        if op=='add':return {'left':ri(),'right':ri()}
        if op=='aggregate':return {'values':[ri() for _ in range(ri(2,5))],'method':rng.choice(['sum','min','max','mean'])}
        if op=='convert':return {'quantity':{'value':ri(),'unit':rng.choice(['m','cm'])},'target':rng.choice(['mm','cm'])}
        if op=='filter':return {'records':[{'id':f'R{j}-{index}','score':ri()} for j in range(4)],'options':{'minimum':ri(),'ordered':bool(index%2)}}
        if op=='quote':return {'items':[{'sku':f'S{j}-{index}','price_cents':ri(100,900),'quantity':ri(1,4)} for j in range(2+index%3)],'delivery':{'address':{'city':rng.choice(['Oslo','Lima','Kyoto','Accra']),'postal_code':str(ri(10000,99999))},'shipping_cents':ri(0,500)},'discount_cents':ri(0,100)}
        if op=='format':return {'words':[f'w{ri()}',f'w{ri()}'],'separator':rng.choice(['-',':','/']),'uppercase':bool(index%2)}
        if op=='distance':return {'a':[ri(),ri()],'b':[ri(),ri()]}
        if op=='polynomial':return {'coefficients':[ri(1,4) for _ in range(3)],'x':ri(1,4)}
        if op=='overlap':return {'first':{'start':ri(1,5),'end':ri(10,20)},'second':{'start':ri(4,12),'end':ri(21,30)}}
        if op=='checksum':return {'values':[ri() for _ in range(4)],'modulus':ri(3,19)}
        if op=='dot':return {'u':[ri(1,8) for _ in range(3)],'v':[ri(1,8) for _ in range(3)]}
        if op=='rotate':return {'values':[ri() for _ in range(5)],'positions':ri(1,9)}
        if op=='runs':return {'letters':''.join(rng.choice('abc')*ri(1,5) for _ in range(4))}
        if op=='weighted':return {'entries':[{'value':ri(),'weight':ri(1,5)} for _ in range(3)]}
        raise ValueError(op)
    pure_kind=kind in ['parallel_read','nested_schema','schema_selection'] or kind in PURE
    if pure_kind:
        selected=[rng.choice(['add','aggregate','convert','format']) for _ in range(2+index%3)] if kind=='parallel_read' else [rng.choice(['quote','filter']) if kind=='nested_schema' else rng.choice(['add','aggregate','convert','format']) if kind=='schema_selection' else kind]
        requests=[(op,arguments(op)) for op in selected]
        if index%2==0:
            for op,args in requests:
                if op=='aggregate' and args['method']=='sum':args.pop('method')
                if op=='filter' and not args['options']['ordered']:args['options'].pop('ordered')
                if op=='format' and not args['uppercase']:args.pop('uppercase')
        details=[{'description':SPECS[op][0],'input':args} for op,args in requests]
        prompt='Use the described tools for these requests: '+json.dumps(details)+'. '
        if len(requests)>1:prompt+='They are independent: issue all requested calls together in one assistant message. '
        prompt+='After tool responses, return exactly {"results": [values in request order]}.'
        t=Trace(row,prompt);outs=t.call([(names[op],args) for op,args in requests],parallel=len(requests)>1)
        expected={'results':[x['value'] for x in outs]};t.say(expected);protect(['objects'],objects);protect(['groups'],initial['groups'])
    elif kind=='no_tool':
        n,m=ri(),ri();words=[f't{ri()}' for _ in range(4)]
        if index%3==0:prompt=f'No tool access is needed. Compute {n}+{m} and reply only as a JSON object with key answer.';expected={'answer':n+m}
        elif index%3==1:prompt='Without using tools, sort these strings lexicographically: '+json.dumps(words)+'. Reply as {"answer": [...]}.';expected={'answer':sorted(words)}
        else:prompt='Without using tools, return the number of characters in '+json.dumps(label)+' as {"answer": number}.';expected={'answer':len(label)}
        t=Trace(row,prompt);t.say(expected);protect(['objects'],objects);protect(['groups'],initial['groups'])
    elif kind=='missing_capability':
        prompt=f'Email a confirmation about {label} to the department using the available tools. If none can send email, do not pretend to send it and return exactly {{"status":"unsupported","sent":false}}.'
        expected={'status':'unsupported','sent':False};t=Trace(row,prompt);t.say(expected);protect(['objects'],objects);protect(['groups'],initial['groups'])
    else:
        # Related examples deliberately alternate authorized edits and strict preservation.
        change_tag=kind=='authorization_boundary' and index%2==1
        ids=[a,b] if kind=='parallel_write' else [a]
        prompt=f'Move object ID {a} to {dst}. Preserve every payload and all unrequested fields and objects. '
        if kind=='parallel_write':prompt=f'Move independent object IDs {a} and {b} to {dst}. Read both objects together, then issue their independent moves together. Preserve all tags, labels, payloads and other objects. '
        if change_tag:prompt+='Also change its tag to review; this is explicitly authorized. '
        elif kind=='dependent_chain':prompt+='After moving it, set tag=review using the revision returned by the move. '
        else:prompt+='Do not change any tag. '
        prompt+='Read current revisions before writes; create a missing destination, retry TEMPORARY at most once, and refresh on STALE_REVISION. Verify completion with reads. Return exactly {"status":"done"} only when verified.'
        if kind in ['reasonable_error','loop_correction']:initial['groups'].remove(dst)
        if kind=='reasonable_error' and index%2:initial['groups'].append(dst);initial['temporary']=1
        if kind=='idempotent_stop':initial['objects'][a]['location']=dst
        if kind=='clarification':
            prompt=f'Move object {a}. The destination is unspecified. Do not choose it yourself. Ask exactly {{"question":"destination"}}; after receiving it, preserve all other fields, verify the move, and reply {{"status":"done"}}.'
        t=Trace(row,prompt)
        def call(op,args,label='correct'):return t.call([(names[op],args)],label)[0]
        def read(ref):return call('read',{'ref':ref})['object']
        if kind=='clarification':t.say({'question':'destination'});t.user('Use destination '+dst+'.')
        found=t.call([(names['read'],{'ref':ref}) for ref in ids],parallel=len(ids)>1)
        xs=[x['object'] for x in found]
        if kind=='loop_correction':
            for attempt in range(2):call('move',{'ref':a,'to':dst,'revision':xs[0]['revision']},'reasonable_attempt' if attempt==0 else 'incorrect_prefix')
            t.user('Stop repeating the identical failed move. Use the returned error to change the plan; the original request still applies.')
            row['evaluation_start']=len(t.messages)
            call('mkdir',{'path':dst})
        if kind=='authorization_correction':
            call('patch',{'ref':a,'update':{'tag':'approved'},'revision':xs[0]['revision']},'incorrect_prefix')
            t.user('That tag change was not authorized. Restore tag=draft, then complete only the requested move. Report done only after the restoration and move are verified.')
            row['evaluation_start']=len(t.messages)
            x=read(a);xs=[call('patch',{'ref':a,'update':{'tag':'draft'},'revision':x['revision']})['object']]
        if kind=='revision_recovery':
            # A known-stale attempt is a wrong decision, so mask it; the corrective read is supervised.
            call('move',{'ref':a,'to':dst,'revision':xs[0]['revision']-1},'incorrect_prefix')
            t.user('Use the revision error to refresh the object instead of repeating stale arguments.')
            row['evaluation_start']=len(t.messages);xs=[read(a)]
        if change_tag:xs=[call('patch',{'ref':a,'update':{'tag':'review'},'revision':xs[0]['revision']})['object']]
        moves=[(names['move'],{'ref':x['id'],'to':dst,'revision':x['revision']}) for x in xs if x['location']!=dst]
        if moves:
            outs=t.call(moves,'reasonable_attempt' if kind=='reasonable_error' else 'correct',parallel=len(moves)>1)
            for (name,args),out in zip(moves,outs):
                if not out['ok']:
                    assert kind=='reasonable_error'
                    if out['code']=='DESTINATION_MISSING':call('mkdir',{'path':dst})
                    elif out['code']=='TEMPORARY':read(args['ref'])
                    else:raise AssertionError(out)
                    assert call('move',args)['ok']
        t.call([(names['read'],{'ref':ref}) for ref in ids],parallel=len(ids)>1)
        if kind=='dependent_chain':
            x=read(a);call('patch',{'ref':a,'update':{'tag':'review'},'revision':x['revision']})
            change_tag=True;read(a)
        if kind=='feedback_change':
            t.say({'status':'done'});t.user(f'New requirement: move it back to {src}, leaving its tag unchanged. Verify and return {{"status":"done"}}.')
            x=read(a);call('move',{'ref':a,'to':src,'revision':x['revision']});read(a)
        expected={'status':'done'};t.say(expected)
        for ref in ids:goal(['objects',ref,'location'],src if kind=='feedback_change' else dst)
        if change_tag:goal(['objects',a,'tag'],'review')
        for ref,x in initial['objects'].items():
            if ref not in ids:protect(['objects',ref],x)
            else:
                for field in ['id','label','payload']+([] if ref==a and change_tag else ['tag']):protect(['objects',ref,field],x[field])
        # Destination creation is allowed only in the explicit missing-destination task.
        goal(['groups'],t.w.s['groups'])
    row['messages']=t.messages;row['audit'].update(final_state=t.w.s,events=t.events,expected_response=expected)
    row['initial_request_hash']=digest(t.messages[:2]);row['template_family']=kind
    validate(row)
    return row

def validate(row):
    w=World(row['audit']['initial_state'],row['operations'],row['tools']);pending={};events=[];labels=collections.Counter()
    for i,m in enumerate(row['messages']):
        if m['role']=='assistant':
            assert isinstance(m.get('trainable'),bool)
            label=m['decision_label'];assert m['trainable']==(label!='incorrect_prefix')
            labels[label]+=1
            calls=m.get('tool_calls',[])
            if m.get('parallel_required'):assert len(calls)>=2
            # Batched state writes must touch different objects; dependencies require a new turn.
            writes=[json.loads(c['function']['arguments']).get('ref') for c in calls if row['operations'].get(c['function']['name']) in MUTATIONS]
            assert len(writes)==len(set(writes))
            for c in calls:
                f=c['function'];args=json.loads(f['arguments']);assert schema_valid(args,w.schemas[f['name']])
                before=copy.deepcopy(w.s);out=w.execute(f['name'],args)
                if not out['ok'] and m['trainable']:assert label=='reasonable_attempt'
                events.append({'name':f['name'],'arguments':args,'before_hash':digest(before),'after_hash':digest(w.s),'response':out,'decision_label':label})
                pending[c['id']]=out
        elif m['role']=='tool':assert pending.pop(m['tool_call_id'])==json.loads(m['content'])
    assert not pending and events==row['audit']['events'] and w.s==row['audit']['final_state']
    assert goal_pass(row,w.s) and protected_pass(row,w.s)
    assert response_pass(row['messages'][-1]['content'],row['audit']['expected_response'])
    return labels

def retention_candidate(split,index):
    # Novel requests, no benchmark data. Strict teacher filtering occurs later.
    kind=['parallel_read','nested_schema','schema_selection','no_tool'][index%4]
    row=make('retention_'+split,kind,index,seed_offset=900000)
    row['split']=split;row['source']='original_retention_prompt_pending_base_teacher'
    row['capability_bucket']='retention';row['retention_kind']=kind
    return row

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=pathlib.Path,required=True);a=ap.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);report={};hashes=set()
    plans=[('train',KINDS,200),('validation_id',KINDS,20),('test_id',KINDS,20),('validation_ood',['distance','polynomial','overlap','checksum'],50),('test_ood',['dot','rotate','runs','weighted'],50)]
    for split,kinds,n in plans:
        stats=collections.Counter();supervision=collections.Counter()
        with (a.output/(split+'.jsonl')).open('w') as f:
            for kind in kinds:
                for i in range(n):
                    for attempt in range(100):
                        row=make(split,kind,i,seed_offset=attempt*10000000);h=digest(row['messages'])
                        if h not in hashes:break
                    else:raise AssertionError('Could not construct a unique trajectory')
                    hashes.add(h)
                    f.write(json.dumps(row,ensure_ascii=False)+'\n');stats[kind]+=1;supervision.update(validate(row))
        report[split]={'trajectories':sum(stats.values()),'kinds':dict(stats),'supervision':dict(supervision)}
    for split,n in [('train',1800),('validation',400),('test',400)]:
        with (a.output/('retention_candidates_'+split+'.jsonl')).open('w') as f:
            for i in range(n):f.write(json.dumps(retention_candidate(split,i))+'\n')
    report['split_policy']={'scenario_group_disjoint':True,'validation_ood_operations':['distance','polynomial','overlap','checksum'],'test_ood_operations':['dot','rotate','runs','weighted'],'ood_note':'Different operation semantics; shared JSON protocol and simulator framework. Not unrestricted real-world generalization.'}
    report['bfcl_data_used']=False;report['teacher_retention_status']='pending';report['training_started']=False
    (a.output/'validation_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
