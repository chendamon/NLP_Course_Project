"""Independent deterministic stateful simulators. No BFCL imports/data."""
import copy
import jsonschema
from context import CONTEXT_TOOL

DOMAINS = {
 'stock': {'entity':'crate','field':'destination bin','update':'relocate','finish':'seal','undo':'unseal','idle':'open','done':'sealed'},
 'case': {'entity':'service case','field':'owner','update':'assign_owner','finish':'resolve','undo':'reopen','idle':'open','done':'resolved'},
 'run': {'entity':'processing run','field':'profile','update':'configure','finish':'start','undo':'stop','idle':'idle','done':'running'},
}


def schema(name, desc, props, required):
    return {'name':name,'description':desc,'parameters':{'type':'object','properties':props,'required':required,'additionalProperties':False}}


def tools_for(s, restored=False):
    d=DOMAINS[s['domain']];ns=s['namespace'];S={'type':'string'};I={'type':'integer'}
    tools=[schema(ns+'_find',f"Find {d['entity']} IDs by label. Case-insensitive substring search; verify exact label when there are multiple results. Paged results are capped at 8 items.",{'query':S,'offset':I,'limit':{'type':'integer','minimum':1,'maximum':8}},['query']),
           schema(ns+'_inspect',f"Read a {d['entity']}'s current state and version. For audited records, the latest audit entry contains confirmation_code; otherwise it is returned directly. Inspect after the final mutation to confirm success.",{'id':S},['id']),
           schema(ns+'_'+d['update'],f"Set the {d['field']} of an {d['idle']} {d['entity']}. Requires its current version and confirmation_code from inspect/latest audit. Successful update increments version and marks it prepared. A conflict requires a fresh inspect; do not repeat stale arguments.",{'id':S,'value':S,'expected_version':I,'confirmation_code':S},['id','value','expected_version','confirmation_code']),
           schema(ns+'_'+d['finish'],f"Make a prepared {d['entity']} {d['done']}. Must first {d['update']}; requires current version. Returns new state/version.",{'id':S,'expected_version':I},['id','expected_version']),
           schema(ns+'_'+d['undo'],f"Return a {d['done']} {d['entity']} to {d['idle']}, keeping its current {d['field']}. Requires current version and a nonempty reason. Clears prepared flag.",{'id':S,'expected_version':I,'reason':S},['id','expected_version','reason'])]
    if s['mode']=='tool_restore' and not restored:
        tools=[t for t in tools if t['name']!=ns+'_'+d['finish']]
    return tools+[CONTEXT_TOOL]


class Environment:
    def __init__(self, scenario, archive):
        self.scenario=copy.deepcopy(scenario);self.archive=archive
        self.records=copy.deepcopy(scenario['initial_state']['records'])
        self.events=[];self.conflict_pending=scenario['mode']=='repair'
        self.read_version={};self.restored=False
        self.tools={t['name']:t for t in tools_for(scenario)}

    def restore(self):
        self.restored=True;self.tools={t['name']:t for t in tools_for(self.scenario,True)}

    def execute(self,name,args):
        if name not in self.tools:return {'error':'tool_unavailable','name':name}
        try:jsonschema.validate(args,self.tools[name]['parameters'])
        except jsonschema.ValidationError as e:return {'error':'invalid_arguments','message':e.message}
        if name=='context_read':return self.archive.read(**args)
        ns=self.scenario['namespace'];op=name[len(ns)+1:];d=DOMAINS[self.scenario['domain']]
        if op=='find':
            if args.get('offset',0)<0:return {'error':'invalid_offset'}
            rows=[{'id':r['id'],'label':r['label']} for r in self.records.values() if args['query'].casefold() in r['label'].casefold()]
            off=args.get('offset',0);n=args.get('limit',8)
            return {'items':rows[off:off+n],'total':len(rows),'next_offset':off+n if off+n<len(rows) else None}
        rid=args.get('id')
        if rid not in self.records:return {'error':'unknown_id'}
        r=self.records[rid]
        if op=='inspect':
            self.read_version[rid]=r['version'];out=copy.deepcopy(r)
            self.events.append({'op':'inspect','id':rid,'version':r['version']})
            if self.scenario['mode']=='long_context' and rid==self.scenario['target_id']:
                out.pop('confirmation_code',None)
                out['audit']=[{'sequence':i,'event':'unchanged','note':f'Historical routine observation {i}: no mutation requested.'} for i in range(self.scenario.get('audit_entries',900))]
                out['audit'].append({'sequence':len(out['audit']),'confirmation_code':r['confirmation_code'],'event':'latest_authorization'})
            return out
        if args['expected_version']!=r['version']:return {'error':'version_conflict','instruction':'Inspect current record, then recompute the next action.'}
        if op==d['update']:
            if r['status']!=d['idle']:return {'error':'invalid_state','required':d['idle']}
            if args['value'] not in self.scenario['allowed_values']:return {'error':'unsupported_value','allowed_values':self.scenario['allowed_values']}
            if args['confirmation_code']!=r['confirmation_code']:return {'error':'wrong_confirmation_code'}
            if self.conflict_pending:
                self.conflict_pending=False;r['version']+=1
                return {'error':'version_conflict','instruction':'A concurrent update changed the version. Inspect again before retrying.'}
            r['value']=args['value'];r['prepared']=True
        elif op==d['finish']:
            if r['status']!=d['idle'] or not r['prepared']:return {'error':'not_prepared','instruction':'Complete the update operation first.'}
            r['status']=d['done']
        elif op==d['undo']:
            if r['status']!=d['done'] or not args['reason'].strip():return {'error':'invalid_undo'}
            r['status']=d['idle'];r['prepared']=False
        else:return {'error':'unknown_operation'}
        r['version']+=1
        self.events.append({'op':op,'id':rid,'version':r['version']})
        return {k:r[k] for k in ['id','value','status','version','prepared']}

    def check_goal(self,value,status):
        s=self.scenario;r=self.records[s['target_id']]
        untouched=all(v==s['initial_state']['records'][k] for k,v in self.records.items() if k!=s['target_id'])
        ok=r['value']==value and r['status']==status and untouched
        confirmed=self.read_version.get(r['id'])==r['version']
        return {'success':ok and confirmed,'state_matches':ok,'confirmed_by_inspect':confirmed,'other_records_unchanged':untouched}
