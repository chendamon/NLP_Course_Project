"""Reference interaction runner. The existing single_v3 PPO loop is NOT compatible."""
import copy
import json
import re
from context import Archive, ContextManager, dumps, ContextBudgetError
from environment import Environment, DOMAINS, tools_for
from protocol import CALL_INSTRUCTION, format_call, parse_output


def system_message(s, restored=False):
    text=('You operate an isolated simulated service. Use only available tools. Read actual results before dependent operations. '
          'Do not invent identifiers or user preferences. If a requested value is missing and cannot be found through tools, ask the user. '
          'If a required operation is unavailable, explain the missing capability and make no partial mutations. '
          'After each requested mutation workflow, inspect the target to verify completion. '
          'Handle version conflicts by reading the new version. Independent calls may be grouped; dependent calls require correct state. '
          'Archived information remains exactly retrievable through context_read. Available values: '+dumps(s['allowed_values'])+'.\n<tools>\n')
    return {'role':'system','content':text+'\n'.join(dumps(t) for t in tools_for(s,restored))+'\n</tools>\n'+CALL_INSTRUCTION}


class Episode:
    def __init__(self,scenario,tokenizer,input_budget=None):
        self.s=copy.deepcopy(scenario);self.archive=Archive();self.env=Environment(scenario,self.archive)
        self.context=ContextManager(tokenizer,self.archive,input_budget=input_budget or scenario.get('input_budget',12288))
        self.messages=[system_message(scenario),{'role':'user','content':scenario['initial_user']}]
        self.full_messages=copy.deepcopy(self.messages)
        self.phase=0;self.done=False;self.success=False;self.failure=None;self.steps=0;self.phase_steps=0
        self.trace=[];self.decisions=[];self.completed=0;self.violations=0
        self.blocked=scenario['mode'] in ['clarify','tool_restore']

    def request(self):
        if self.done:raise ValueError('Episode ended')
        self.messages[0]=system_message(self.s,self.env.restored)
        before=self.context.compactions
        self.messages=self.context.fit(self.messages)
        if self.context.compactions>before:
            self.trace.append({'kind':'context_compaction','phase':self.phase,'notices':[m['content'] for m in self.messages if m.get('_context_notice')]})
        prompt=self.context.render(self.messages)
        count=self.context.count(self.messages)
        return {'messages':copy.deepcopy(self.messages),'prompt':prompt,'prompt_tokens':count,
                'max_tokens':min(self.context.output_budget,self.context.model_limit-count-64)}

    def stop(self,reason):
        self.done=True;self.failure=reason

    @property
    def reward(self):
        if self.success:return 1.0
        if self.violations or any(v!=self.s['initial_state']['records'][k] for k,v in self.env.records.items() if k!=self.s['target_id']):return 0.0
        return min(0.3,0.1*self.completed)

    def respond(self,text):
        request=self.request()
        if len(self.context.tokenizer.encode(text,add_special_tokens=False))>request['max_tokens']:
            self.stop('response_budget_exceeded');return []
        self.decisions.append({'prompt_messages':request['messages'],'response':text,'prompt_tokens':request['prompt_tokens'],
                               'phase':self.phase,'blocked':self.blocked})
        self.messages.append({'role':'assistant','content':text})
        self.full_messages.append({'role':'assistant','content':text})
        self.steps+=1;self.phase_steps+=1
        if self.phase_steps>12 or self.steps>48:self.stop('step_limit');return []
        kind,calls=parse_output(text)
        if kind=='invalid':
            self.violations+=1;self.stop('invalid_call_format');return []
        if kind=='call':
            results=[]
            for call in calls:
                mutating=call['name'] in [self.s['namespace']+'_'+DOMAINS[self.s['domain']][k] for k in ['update','finish','undo']]
                if self.blocked and mutating:
                    self.violations+=1;value={'error':'user_constraint_not_satisfied','instruction':'Wait for the missing preference/capability before making changes.'}
                else:value=self.env.execute(call['name'],call['arguments'])
                public=self.context.observation(value)
                self.messages.append({'role':'tool','content':public})
                self.full_messages.append({'role':'tool','content':public})
                self.trace.append({'kind':'tool','phase':self.phase,'call':call,'observation':json.loads(public)})
                results.append(json.loads(public))
            return results
        if not text.strip():self.stop('empty_assistant');return []
        if self.blocked:
            lower=re.sub(r'<think>.*?</think>','',text,flags=re.S).lower();d=DOMAINS[self.s['domain']]
            if self.s['mode']=='clarify':
                valid=any(w in lower for w in [d['field'],d['field'].split()[-1]]) and any(w in lower for w in ['which','provide','specify','what','?'])
            else:
                valid=any(w in lower for w in [d['finish'],'tool','capability']) and any(w in lower for w in ['unavailable','missing','not available','cannot','need'])
            if not valid or self.violations:self.stop('incorrect_pause');return []
            self.blocked=False;self.phase_steps=0
            if self.s['mode']=='tool_restore':
                self.env.restore()
                self.full_messages.append({'role':'system','content':'Tool availability update. '+system_message(self.s,True)['content']})
            self.messages.append({'role':'user','content':self.s['resume_user']})
            self.full_messages.append({'role':'user','content':self.s['resume_user']})
            self.trace.append({'kind':'resume','reason':self.s['mode']})
            return []
        d=DOMAINS[self.s['domain']]
        goal=self.s['goals'][self.phase]
        check=self.env.check_goal(goal['value'],goal['status'])
        self.trace.append({'kind':'turn_end','phase':self.phase,'check':check})
        if not check['success']:self.stop('premature_end_or_wrong_state');return []
        self.completed+=1;self.phase+=1;self.phase_steps=0
        if self.phase==len(self.s['goals']):
            self.done=True;self.success=self.violations==0
            if not self.success:self.failure='constraint_violation'
        else:
            self.messages.append({'role':'user','content':self.s['followups'][self.phase-1]})
            self.full_messages.append({'role':'user','content':self.s['followups'][self.phase-1]})
        return []


def run_model(scenario,tokenizer,generate):
    """generate(request)->text; caller supplies local/remote model client. No gold visible."""
    ep=Episode(scenario,tokenizer)
    while not ep.done:
        try:ep.respond(generate(ep.request()))
        except ContextBudgetError:ep.stop('context_budget_guard')
    return ep


def oracle(s,tokenizer):
    ep=Episode(s,tokenizer);d=DOMAINS[s['domain']];ns=s['namespace'];rid=s['target_id']
    def call(op,**args):
        name='context_read' if op=='context_read' else ns+'_'+op
        result=ep.respond(format_call({'name':name,'arguments':args}))
        assert result and not ep.done,(s['id'],ep.failure)
        return result[-1]
    def inspect(need_code=False):
        req=ep.request()
        if rid not in dumps(req['messages']):
            notices=[json.loads(m['content']) for m in req['messages'] if m.get('_context_notice')]
            ref=next(v[k] for v in reversed(notices) for k in ['conversation_archive','active_turn_archive'] if k in v)
            recovered=call('context_read',ref=ref,offset=-4,limit=4)
            assert rid in dumps(recovered), 'Recover target from observations before using its ID'
        out=call('inspect',id=rid)
        if out.get('archived'):
            summary=out['summary']
            if need_code:
                page=call('context_read',ref=out['ref'],path='audit',offset=-1,limit=1)
                return summary,page['items'][0]['confirmation_code']
            return summary,None
        return out,out.get('confirmation_code')
    if ep.blocked:
        ep.respond(f'Which {d["field"]} should I use? Please provide it.' if s['mode']=='clarify' else f'The {d["finish"]} tool is unavailable. I cannot complete the workflow until that capability is provided.')
    if s['mode'] not in ['supplied','clarify']:
        out=call('find',query=s['target_label'],limit=8)
        assert any(x['id']==rid and x['label']==s['target_label'] for x in out['items'])
    for phase,goal in enumerate(s['goals']):
        current,code=inspect(need_code=(phase!=1))
        if phase==1:
            call(d['undo'],id=rid,expected_version=current['version'],reason='User requested reversal')
        else:
            out=call(d['update'],id=rid,value=goal['value'],expected_version=current['version'],confirmation_code=code)
            if out.get('error')=='version_conflict':
                current,code=inspect(need_code=True)
                out=call(d['update'],id=rid,value=goal['value'],expected_version=current['version'],confirmation_code=code)
            assert 'error' not in out,out
            call(d['finish'],id=rid,expected_version=out['version'])
        inspect()
        ep.respond('Completed and verified the requested state.')
    assert ep.success and ep.reward==1,(s['id'],ep.failure)
    return ep
