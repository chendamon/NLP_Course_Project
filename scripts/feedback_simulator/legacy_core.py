"""Original, executable synthetic tasks. Never imports BFCL questions or answers."""
import copy
import hashlib
import json
import math
import re
import statistics

def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def obj(properties, required=None):
    return {'type': 'object', 'properties': properties,
            'required': list(properties) if required is None else required, 'additionalProperties': False}

S = {'type': 'string'}
I = {'type': 'integer'}
N = {'type': 'number'}
B = {'type': 'boolean'}
def arr(items, minimum=1):
    return {'type': 'array', 'items': items, 'minItems': minimum}

SPECS = {
 'add': ('Add two numbers.', obj({'left': N, 'right': N})),
 'aggregate': ('Compute the requested statistic over values. Optional method defaults to sum.', obj({'values': arr(N), 'method': {'type':'string','enum':['sum','min','max','mean'],'default':'sum'}},['values'])),
 'convert': ('Convert a length to the requested unit. Units: m, cm, mm.', obj({'quantity': obj({'value':N,'unit':{'type':'string','enum':['m','cm','mm']}}), 'target':{'type':'string','enum':['m','cm','mm']}})),
 'filter': ('Return records with score >= minimum, sorted by id if ordered=true. Optional ordered defaults to false.', obj({'records':arr(obj({'id':S,'score':N})), 'options':obj({'minimum':N,'ordered':{'type':'boolean','default':False}},['minimum'])})),
 'quote': ('Quote integer cents: sum(price_cents*quantity), subtract discount_cents, then add shipping_cents. Include address unchanged.', obj({'items':arr(obj({'sku':S,'price_cents':I,'quantity':I})), 'delivery':obj({'address':obj({'city':S,'postal_code':S}),'shipping_cents':I}), 'discount_cents':I})),
 'format': ('Join words with separator. Convert to uppercase only when uppercase=true. Optional uppercase defaults to false.', obj({'words':arr(S),'separator':S,'uppercase':{'type':'boolean','default':False}},['words','separator'])),
 'lookup': ('Find objects by exact label. Return IDs, locations, tags and revisions. Does not mutate.', obj({'label':S})),
 'read': ('Read current state and revision of one object by ID.', obj({'ref':S})),
 'mkdir': ('Create a destination. Existing destinations return ALREADY_EXISTS without mutation.', obj({'path':S})),
 'move': ('Move object to an existing destination; preserve tag and payload. Require current revision. Errors do not mutate objects; TEMPORARY may be retried once.', obj({'ref':S,'to':S,'revision':I})),
 'patch': ('Change only tag, when explicitly authorized. Require current revision.', obj({'ref':S,'update':obj({'tag':{'type':'string','enum':['draft','review','approved']}}),'revision':I})),
 'delete': ('Permanently remove one object. Requires explicit user authorization and current revision.', obj({'ref':S,'revision':I})),
 # Validation-only operation semantics, not just renamed training tools.
 'distance': ('Manhattan distance between two integer coordinate points.', obj({'a':arr(I,2),'b':arr(I,2)})),
 'polynomial': ('Evaluate coefficients c0,c1,... at x: sum(ci*x**i).', obj({'coefficients':arr(N),'x':N})),
 'overlap': ('Length of intersection of two half-open intervals [start,end).', obj({'first':obj({'start':I,'end':I}),'second':obj({'start':I,'end':I})})),
 'checksum': ('Weighted checksum: sum((index+1)*value) modulo modulus, indices start at zero.', obj({'values':arr(I),'modulus':I})),
 # Test-only operation semantics; no tuning on these cases.
 'dot': ('Dot product of two equal-length numeric vectors.', obj({'u':arr(N),'v':arr(N)})),
 'rotate': ('Rotate values left by positions modulo list length.', obj({'values':arr(I),'positions':I})),
 'runs': ('Run-length encode letters as an array of {letter,count} objects.', obj({'letters':S})),
 'weighted': ('Weighted mean: sum(value*weight)/sum(weight). Weights must be positive.', obj({'entries':arr(obj({'value':N,'weight':N}))})),
}
PURE = {'add','aggregate','convert','filter','quote','format','distance','polynomial','overlap','checksum','dot','rotate','runs','weighted'}
MUTATIONS = {'move','patch','mkdir','delete'}

def schema_valid(value, schema):
    t=schema.get('type')
    if t=='object':
        if not isinstance(value,dict) or not set(schema.get('required',[])) <= set(value): return False
        props=schema.get('properties',{})
        if schema.get('additionalProperties') is False and not set(value)<=set(props): return False
        return all(k not in props or schema_valid(v,props[k]) for k,v in value.items())
    if t=='array':
        return isinstance(value,list) and len(value)>=schema.get('minItems',0) and all(schema_valid(v,schema['items']) for v in value)
    if t=='string' and not isinstance(value,str): return False
    if t=='boolean' and type(value) is not bool: return False
    if t=='integer' and type(value) is not int: return False
    if t=='number' and (type(value) not in (int,float) or not math.isfinite(value)): return False
    return 'enum' not in schema or value in schema['enum']

def toolset(ops, namespace, style):
    names={op: (f'{namespace}.{op}' if style==0 else f'{op}_{namespace}' if style==1 else f'{namespace}__{op}_v2') for op in ops}
    tools=[{'type':'function','function':{'name':names[op],'description':SPECS[op][0],'parameters':copy.deepcopy(SPECS[op][1])}} for op in ops]
    return tools,{names[op]:op for op in ops},names

class World:
    def __init__(self, initial, operations, tools):
        self.s=copy.deepcopy(initial)
        self.operations=operations
        self.schemas={t['function']['name']:t['function']['parameters'] for t in tools}
    def execute(self,name,a):
        if name not in self.schemas or not schema_valid(a,self.schemas[name]):
            return {'ok':False,'code':'INVALID_SCHEMA'}
        op=self.operations[name]
        if op in PURE:
            try:
                if op=='add':v=a['left']+a['right']
                elif op=='aggregate':v={'sum':sum,'min':min,'max':max,'mean':statistics.mean}[a.get('method','sum')](a['values'])
                elif op=='convert':v=a['quantity']['value']*{'m':1000,'cm':10,'mm':1}[a['quantity']['unit']]/{'m':1000,'cm':10,'mm':1}[a['target']]
                elif op=='filter':
                    v=[x for x in a['records'] if x['score']>=a['options']['minimum']]
                    if a['options'].get('ordered',False):v=sorted(v,key=lambda x:x['id'])
                elif op=='quote':v={'total_cents':sum(x['price_cents']*x['quantity'] for x in a['items'])-a['discount_cents']+a['delivery']['shipping_cents'],'address':a['delivery']['address']}
                elif op=='format':
                    v=a['separator'].join(a['words']);v=v.upper() if a.get('uppercase',False) else v
                elif op=='distance':
                    assert len(a['a'])==len(a['b'])==2
                    v=sum(abs(x-y) for x,y in zip(a['a'],a['b']))
                elif op=='polynomial':v=sum(c*a['x']**i for i,c in enumerate(a['coefficients']))
                elif op=='overlap':v=max(0,min(a['first']['end'],a['second']['end'])-max(a['first']['start'],a['second']['start']))
                elif op=='checksum':v=sum((i+1)*x for i,x in enumerate(a['values']))%a['modulus']
                elif op=='dot':
                    assert len(a['u'])==len(a['v'])
                    v=sum(x*y for x,y in zip(a['u'],a['v']))
                elif op=='rotate':
                    k=a['positions']%len(a['values']);v=a['values'][k:]+a['values'][:k]
                elif op=='runs':
                    v=[]
                    for ch in a['letters']:
                        if v and v[-1]['letter']==ch:v[-1]['count']+=1
                        else:v.append({'letter':ch,'count':1})
                elif op=='weighted':
                    assert all(x['weight']>0 for x in a['entries'])
                    v=sum(x['value']*x['weight'] for x in a['entries'])/sum(x['weight'] for x in a['entries'])
                return {'ok':True,'value':v}
            except (ValueError,ZeroDivisionError,AssertionError):return {'ok':False,'code':'DOMAIN_ERROR'}
        if op=='lookup':return {'ok':True,'objects':[copy.deepcopy(x) for x in self.s['objects'].values() if x['label']==a['label']]}
        if op=='mkdir':
            if a['path'] in self.s['groups']:return {'ok':False,'code':'ALREADY_EXISTS'}
            self.s['groups'].append(a['path']);return {'ok':True,'path':a['path']}
        x=self.s['objects'].get(a['ref'])
        if x is None:return {'ok':False,'code':'NOT_FOUND'}
        if op=='read':return {'ok':True,'object':copy.deepcopy(x)}
        if a['revision']!=x['revision']:return {'ok':False,'code':'STALE_REVISION','current_revision':x['revision']}
        if op=='move':
            if self.s.get('temporary',0):self.s['temporary']-=1;return {'ok':False,'code':'TEMPORARY','state_changed':False}
            if a['to'] not in self.s['groups']:return {'ok':False,'code':'DESTINATION_MISSING','destination':a['to']}
            x['location']=a['to']
        elif op=='patch':x['tag']=a['update']['tag']
        elif op=='delete':del self.s['objects'][a['ref']];return {'ok':True,'deleted':a['ref']}
        x['revision']+=1
        return {'ok':True,'object':copy.deepcopy(x)}

def parse_output(raw):
    # Native generation can emit either a thinking block or a direct action.
    if '<think>' in raw and '</think>' not in raw:return {'ok':False,'error':'unclosed_thinking','calls':[],'text':''}
    body=raw.split('</think>')[-1].strip()
    blocks=re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>',body,re.S)
    if body.count('<tool_call>')!=len(blocks) or body.count('</tool_call>')!=len(blocks):return {'ok':False,'error':'malformed_tags','calls':[],'text':body}
    calls=[]
    try:
        for b in blocks:
            c=json.loads(b)
            if not isinstance(c,dict) or set(c)!={'name','arguments'} or not isinstance(c['name'],str) or not isinstance(c['arguments'],dict):raise ValueError()
            calls.append(c)
    except (ValueError,TypeError):return {'ok':False,'error':'malformed_call','calls':[],'text':body}
    text=re.sub(r'<tool_call>.*?</tool_call>','',body,flags=re.S).strip()
    if any(tag in text for tag in ['<tool_response>','</tool_response>','<|im_start|>','<|im_end|>']):
        return {'ok':False,'error':'fabricated_role_or_tool_response','calls':[],'text':text}
    return {'ok':True,'calls':calls,'text':text}

def action_text(message):
    if message.get('tool_calls'):
        return '\n'.join('<tool_call>\n'+json.dumps({'name':c['function']['name'],'arguments':json.loads(c['function']['arguments'])},ensure_ascii=False)+'\n</tool_call>' for c in message['tool_calls'])
    return message.get('content','')

def clean_message(m):
    return {k:v for k,v in m.items() if k in ['role','content','tool_calls','tool_call_id','name','reasoning_content']}

def read_path(state,path):
    value=state
    for k in path:value=value[k]
    return value

def goal_pass(row,state):
    return all(read_path(state,g['path'])==g['value'] for g in row['audit']['goals'])

def protected_pass(row,state):
    return all(read_path(state,g['path'])==g['value'] for g in row['audit']['protected'])

def response_pass(text,expectation):
    try:return json.loads(text)==expectation
    except (ValueError,TypeError):return False

def step_pass(parsed,message,tools):
    if not parsed['ok']:return False
    schemas={t['function']['name']:t['function']['parameters'] for t in tools}
    if any(c['name'] not in schemas or not schema_valid(c['arguments'],schemas[c['name']]) for c in parsed['calls']):return False
    expected=[{'name':c['function']['name'],'arguments':json.loads(c['function']['arguments'])} for c in message.get('tool_calls',[])]
    if expected:return sorted(call_key(c,schemas) for c in expected)==sorted(call_key(c,schemas) for c in parsed['calls'])
    return not parsed['calls'] and response_pass(parsed['text'],json.loads(message['content']))

def normalized(value,schema):
    if schema.get('type')=='object':
        result={k:normalized(v,schema['properties'][k]) for k,v in value.items()}
        for k,s in schema['properties'].items():
            if k not in result and 'default' in s:result[k]=copy.deepcopy(s['default'])
        return result
    if schema.get('type')=='array':return [normalized(x,schema['items']) for x in value]
    return value

def call_key(call,schemas):
    return digest({'name':call['name'],'arguments':normalized(call['arguments'],schemas[call['name']])})
