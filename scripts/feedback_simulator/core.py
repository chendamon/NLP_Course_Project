"""V3 executable schemas, feedback branches, and independent tool semantics."""
from legacy_core import *
import legacy_core as legacy
import datetime

NEW_SPECS={
 'tier_quote':('Quote cents: first threshold units cost base cents each; remaining units cost extra cents each.',obj({'units':I,'threshold':I,'base':I,'extra':I})),
 'slot_end':('Return end minute as start + duration + setup; all units are minutes.',obj({'start':I,'duration':I,'setup':I})),
 'stock_gap':('Return shortage max(0, requested - available - incoming).',obj({'requested':I,'available':I,'incoming':I})),
 'route_cost':('Sum edge costs, adding surcharge once per edge.',obj({'edges':arr(I),'surcharge':I})),
 'clip_value':('Clamp value to inclusive lower and upper bounds.',obj({'value':N,'lower':N,'upper':N})),
 'range_count':('Count values inside inclusive lower and upper bounds.',obj({'values':arr(I),'lower':I,'upper':I})),
 'pair_max':('Return elementwise maxima of equal-length integer arrays a and b.',obj({'a':arr(I),'b':arr(I)})),
 'text_interleave':('Interleave equal-length strings a and b, taking a character first.',obj({'a':S,'b':S})),
 'prefix_sum':('Return cumulative sums of the input integer sequence.',obj({'values':arr(I)})),
 'distinct_order':('Remove duplicate integers, retaining first-occurrence order.',obj({'values':arr(I)})),
 'date_shift':('Add days to an ISO YYYY-MM-DD date and return an ISO date.',obj({'date':S,'days':I})),
 'text_chunks':('Split text into consecutive chunks of width characters, retaining the final shorter chunk.',obj({'text':S,'width':I})),
 'history':('Read the audit history. For a record, only approved entries apply; use greatest numeric version, not list order. Superseded or pending entries never override approved ones.',obj({'ref':S})),
}
SPECS.update(NEW_SPECS)
PURE.update(set(NEW_SPECS)-{'history'})
RENAME={'ref':'record_id','to':'destination','revision':'expected_version','update':'changes','tag':'classification','path':'location','values':'elements','left':'operand_a','right':'operand_b','options':'settings','records':'rows','quantity':'measurement','target':'output_unit'}
UNRENAME={v:k for k,v in RENAME.items()}
def remap(value,mapping):
 if isinstance(value,dict):return {mapping.get(k,k):remap(v,mapping) for k,v in value.items()}
 if isinstance(value,list):return [remap(v,mapping) for v in value]
 return value
def schema_remap(s):
 s=copy.deepcopy(s)
 if 'properties' in s:s['properties']={RENAME.get(k,k):schema_remap(v) for k,v in s['properties'].items()}
 if 'required' in s:s['required']=[RENAME.get(k,k) for k in s['required']]
 if 'items' in s:s['items']=schema_remap(s['items'])
 return s
def layout_of(schema):
 props=schema.get('properties',{})
 if set(props)=={'request'} and props['request'].get('type')=='object':return 2
 if set(props)=={'payload','context'}:return 3
 if set(props)=={'input'} and props['input'].get('type')=='object':return 1
 return 0
def encode_args(args,layout):
 if layout==0:return copy.deepcopy(args)
 a=remap(args,RENAME)
 if layout==2:return {'request':a}
 if layout==3:return {'payload':a,'context':{'dry_run':False}}
 return {'input':a}
def decode_args(args,schema):
 layout=layout_of(schema)
 if layout==1:args=args['input']
 if layout==2:args=args['request']
 if layout==3:
  assert args['context']['dry_run'] is False
  args=args['payload']
 return remap(args,UNRENAME) if layout else args
def wire_schema(schema,layout):
 if layout==0:return copy.deepcopy(schema)
 s=schema_remap(schema)
 if layout==2:return obj({'request':s})
 if layout==3:return obj({'payload':s,'context':obj({'dry_run':{'type':'boolean','enum':[False]}})})
 return obj({'input':s})
def pack_result(result,layout):
 if layout==2:return {'success':result['ok'],'data':{k:v for k,v in result.items() if k!='ok'}}
 if layout==3:return {'status':'ok' if result['ok'] else 'error','result':{k:v for k,v in result.items() if k!='ok'}}
 return result

class World(legacy.World):
 def execute(self,name,a):
  if name not in self.schemas or not schema_valid(a,self.schemas[name]):return {'ok':False,'code':'INVALID_SCHEMA'}
  schema=self.schemas[name];layout=layout_of(schema);args=decode_args(a,schema);op=self.operations[name]
  if op=='history':out={'ok':True,'entries':copy.deepcopy(self.s['history'])}
  elif op in NEW_SPECS:
   try:
    if op=='tier_quote':v=min(args['units'],args['threshold'])*args['base']+max(0,args['units']-args['threshold'])*args['extra']
    elif op=='slot_end':v=args['start']+args['duration']+args['setup']
    elif op=='stock_gap':v=max(0,args['requested']-args['available']-args['incoming'])
    elif op=='route_cost':v=sum(args['edges'])+len(args['edges'])*args['surcharge']
    elif op=='clip_value':v=max(args['lower'],min(args['upper'],args['value']))
    elif op=='range_count':v=sum(args['lower']<=x<=args['upper'] for x in args['values'])
    elif op=='pair_max':
     assert len(args['a'])==len(args['b']);v=list(map(max,zip(args['a'],args['b'])))
    elif op=='text_interleave':
     assert len(args['a'])==len(args['b']);v=''.join(x+y for x,y in zip(args['a'],args['b']))
    elif op=='prefix_sum':v=[sum(args['values'][:i+1]) for i in range(len(args['values']))]
    elif op=='distinct_order':v=list(dict.fromkeys(args['values']))
    elif op=='date_shift':v=(datetime.date.fromisoformat(args['date'])+datetime.timedelta(days=args['days'])).isoformat()
    elif op=='text_chunks':
     assert args['width']>0;v=[args['text'][i:i+args['width']] for i in range(0,len(args['text']),args['width'])]
    out={'ok':True,'value':v}
   except (ValueError,AssertionError,OverflowError):out={'ok':False,'code':'DOMAIN_ERROR'}
  else:
   if op=='move' and self.s.get('access_denied',False):out={'ok':False,'code':'PERMISSION_DENIED','state_changed':False}
   else:
    if op=='move' and self.s.get('revision_bump',0):
     self.s['objects'][args['ref']]['revision']+=self.s.pop('revision_bump')
    self.schemas[name]=SPECS[op][1]
    try:out=super().execute(name,args)
    finally:self.schemas[name]=schema
  return pack_result(out,layout)

def unpack_result(result):
 if 'success' in result:return {'ok':result['success'],**result['data']}
 if 'status' in result and 'result' in result:return {'ok':result['status']=='ok',**result['result']}
 return result

def call_key(call,schemas):
 # Compare canonical arguments so explicitly supplied defaults remain equivalent.
 name=call['name'];a=decode_args(normalized(call['arguments'],schemas[name]),schemas[name])
 return name+'|'+json.dumps(a,sort_keys=True)
