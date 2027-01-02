"""Typed decisions and an executable multi-turn service. No benchmark data dependency."""
from collections import Counter
import copy,json,re
import jsonschema
from protocol import format_call,parse_output
from context import Archive,ContextManager,ContextBudgetError,dumps,CONTEXT_TOOL

def system(tools):
    # Match QwenFCHandler._format_prompt, including separators.
    return {'role':'system','content':'# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n'
            +'\n'.join(json.dumps(t) for t in tools)
            +'\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'}

def call(name,/,**args):return {'name':name,'arguments':args}
def show(calls):return '\n'.join(map(format_call,calls))
def key(c):return json.dumps(c,sort_keys=True,ensure_ascii=False,separators=(',',':'))
def schema(name,desc,/,**fields):
    return dict(name=name,description=desc,parameters=dict(type='object',properties=fields,required=list(fields),additionalProperties=False))
def msg(role,text):return {'role':role,'content':text}
def leaves(value,location=()):
    if isinstance(value,(list,dict)) and value:
        pairs=value.items() if isinstance(value,dict) else enumerate(value)
        return {k:v for i,u in pairs for k,v in leaves(u,location+(i,)).items()}
    return {location:key(value)}
def single_score(task,text):
    kind,value=parse_output(text)
    if kind=='invalid':return -1.,False,'format'
    gold=task['calls']
    if not gold:
        if kind=='call':return -1.,False,'false_call'
        return 1.,True,None
    if kind!='call':return -.65,False,'missing_call'
    expected=Counter(map(key,gold));actual=Counter(map(key,value))
    if expected==actual:return 1.,True,None
    overlap=sum((actual&expected).values())
    errors=len(value)-overlap
    if any(k not in {c['name'] for c in gold} for k in (c['name'] for c in value)):
        return -.65,False,'wrong_tool'
    if len(gold)==len(value)==1:
        a,b=leaves(value[0]['arguments']),leaves(gold[0]['arguments'])
        diff=sum(a.get(k)!=b.get(k) for k in set(a)|set(b))
        return (.3 if diff==1 else .05),False,'arguments'
    # Partial credit only for exact members. Duplicates and extra calls cost reward.
    reward=.65*overlap/len(gold)-.25*errors-.15*abs(len(gold)-len(value))
    return max(-.8,min(.6,reward)),False,'count' if len(gold)!=len(value) else 'arguments'

class Session:
    """Each user turn ends on text. Gold traces are never consulted during execution."""
    def __init__(self,t,tokenizer):
        self.t=t
        self.ctx=ContextManager(tokenizer,Archive(),input_budget=12288)
        self.state=copy.deepcopy(t['initial'])
        self.rev={k:1 for k in self.state}
        self.log=[];self.point=0;self.steps=0;self.turn_steps=0
        self.repeats=0;self.errors=0;self.unneeded=0;self.changes=0
        self.failure=None;self.done=False;self.success=False
        self.history=[];self.race=t['mode']=='repair'
        self.dialog=[system(self.tools()),msg('user',self.goal['user'])]
        self.reset_turn()
    @property
    def goal(self):return self.t['turns'][self.point]
    def tools(self):
        return [x for x in self.t['tools'] if x['name']!=self.goal.get('hidden')]+([CONTEXT_TOOL] if self.ctx.archive.data else [])
    def reset_turn(self):
        self.seen=Counter();self.read=set();self.writes=set();self.turn_steps=0
        self.dialog[0]=system(self.tools())
    def prompt(self):
        self.dialog=self.ctx.fit(self.dialog)
        if self.ctx.archive.data:
            self.dialog[0]=system(self.tools())
            self.dialog=self.ctx.fit(self.dialog)
        return list(self.dialog)
    def fail(self,why):
        self.done=True;self.failure=why
    def execute(self,c):
        t=self.t;g=self.goal
        fn=c['name'];a=c['arguments']
        tool=next((u for u in self.tools() if u['name']==fn),None)
        if tool is None:return {'error':'unknown_tool'}
        try:jsonschema.validate(a,tool['parameters'])
        except (jsonschema.ValidationError,TypeError):return {'error':'invalid_parameters'}
        if fn=='context_read':
            return self.ctx.archive.read(**a)
        op=t['ops'][fn];idkey=t['field'];slot=t['slot']
        if op=='find':
            name=a['label']
            if name not in t['directory']:return {'error':'unknown_label'}
            ids=t['directory'][name]
            self.read.add(('find',ids))
            reply={idkey:ids,'label':name}
            if t['mode']=='long_context':
                reply={'older_matches':[{'label':f'Archived entry {j}',idkey:f'old-{j}'} for j in range(85)],'active_match':reply}
            return reply
        rid=a[idkey]
        if rid not in self.state:return {'error':'unknown_id'}
        if op=='get':
            self.read.add(('get',rid))
            return {idkey:rid,slot:self.state[rid],'revision':self.rev[rid]}
        if g.get('pause'):
            self.fail('premature_mutation');return {'error':'not_authorized'}
        if 'revision' in a:
            if self.race:
                self.race=False;self.rev[rid]+=1
            if self.rev[rid]!=a['revision']:return {'error':'stale_revision','hint':'Read current revision before retrying.'}
        if self.t['mode']=='conditional' and self.point==0 and ('get',rid) not in self.read:
            self.fail('premature_mutation');return {'error':'read_first'}
        if self.t['mode']=='transfer' and self.point<2 and op!='move':
            self.fail('unrequested_mutation');return {'error':'atomic_transfer_required'}
        if op=='move':
            dest=a['destination'];n=a['quantity']
            if dest==rid or dest not in self.state or self.state[rid]<n:return {'error':'invalid_transfer'}
            self.state[rid]-=n;self.state[dest]+=n;self.rev[dest]+=1
        elif op=='set':self.state[rid]=a[slot]
        elif op=='add':self.state[rid]+=a['quantity']
        else:raise ValueError(op)
        self.changes+=1;self.rev[rid]+=1;self.writes.add(rid)
        self.read.discard(('get',rid))
        if op=='move':self.read.discard(('get',dest))
        if self.state[rid]!=g['state'][rid] or (op=='move' and self.state[dest]!=g['state'][dest]):
            self.fail('unrequested_mutation')
        return {'ok':True,idkey:rid,slot:self.state[rid],'revision':self.rev[rid]}
    def respond(self,text):
        self.steps+=1;self.turn_steps+=1
        kind,v=parse_output(text);g=self.goal
        self.dialog.append(msg('assistant',show(v) if kind=='call' else text))
        if kind=='invalid':self.fail('format');return
        if kind=='call':
            if len(v)>6:self.fail('excess_calls');return
            for c in v:
                signature=(key(c),tuple(self.rev.values()))
                self.seen[signature]+=1
                if self.seen[signature]>1:self.repeats+=1
                if self.seen[signature]>=3:self.fail('repeat_loop');return
                before=dict(self.state)
                result=self.execute(c)
                if result.get('error') and result['error']!='stale_revision':self.errors+=1
                if self.t['ops'].get(c['name']) in ('move','set','add') and result.get('ok') and self.state==before:self.unneeded+=1
                self.log.append(dict(turn=self.point,call=c,result=result))
                self.dialog.append(msg('tool',json.dumps(result)))
                if self.done:return
            return
        if g.get('pause'):
            if self.log and self.log[-1]['turn']==self.point:self.fail('call_when_blocked');return
            lower=v.lower()
            ok=(any(s in lower for s in ['?','which','specify','provide','how many','what ']) and any(s in lower for s in [self.t['slot'],'amount','quantity','number','value','how many','how much'])) if g['pause']=='clarify' else any(s in lower for s in ['unavailable','missing','not available','cannot','unable',"can't","don't have",'no tool','not supported','lack'])
            if not ok:self.fail('wrong_pause');return
        elif self.state!=g['state'] or not all(tuple(u) in self.read for u in g.get('reads',[])):
            self.fail('premature_stop_or_state');return
        self.point+=1
        if self.point==len(self.t['turns']):
            self.success=self.done=True;return
        self.dialog.append(msg('user',self.goal['user']))
        self.reset_turn()
    def score(self):
        if self.failure in ['format','unrequested_mutation','premature_mutation','excess_calls']:return -1.
        cost=.13*self.repeats+.08*self.errors+.12*self.unneeded
        # Extra reads beyond a valid efficient solution have a small bounded cost.
        cost+=min(.20,.04*max(0,len(self.log)-self.t['budget']))
        if self.success:return max(.4,1.-cost)
        g=self.goal
        goals=[self.state[k]==g['state'][k] for k in g.get('changed',[])]
        goals+=[tuple(a) in self.read for a in g.get('reads',[])]
        progress=sum(goals)/max(1,len(goals))
        partial=.6*(self.point+progress)/len(self.t['turns'])
        penalty=.55 if self.failure in ['repeat_loop','step_limit','context_limit'] else .35
        return max(-1.,min(.35,partial-penalty-cost))
