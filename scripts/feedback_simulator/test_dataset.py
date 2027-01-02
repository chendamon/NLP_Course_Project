"""Reference replay plus adversarial scoring and schema checks; no model calls."""
from core import *
from build_dataset import validate
from evaluate import Episode
from pathlib import Path
import argparse,collections
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);a=ap.parse_args()
 files=['train','retention_train','validation_id','validation_ood','retention_validation','test_id','test_ood','retention_test']
 rows=[json.loads(l) for name in files for l in (a.data/(name+'.jsonl')).open()]
 ids=set();message_hashes=set();groups=collections.defaultdict(set);counts=collections.Counter();pairs=collections.defaultdict(list);negative=[]
 for row in rows:
  validate(row);assert row['id'] not in ids;ids.add(row['id'])
  h=digest([row['tools'],row['messages']]);assert h not in message_hashes,row['id'];message_hashes.add(h)
  split='train' if row['split']=='train' else 'validation' if 'validation' in row['split'] else 'test'
  groups[split].add(row['group_id']);counts[split]+=1
  ep=Episode(row)
  for m in row['messages'][row['evaluation_start']:]:
   if m['role']=='assistant':ep.consume(action_text(m))
  assert ep.result()['success'],(row['id'],ep.result())
  if 'feedback_contrast' in row:pairs[row['group_id']].append(row)
 assert dict(counts)=={'train':3600,'validation':600,'test':600}
 for x in groups:
  for y in groups:
   if x!=y:assert not groups[x]&groups[y]
 for name,pair in pairs.items():
  assert len(pair)==4
  assert all(x['tools']==pair[0]['tools'] and x['messages'][:4]==pair[0]['messages'][:4] for x in pair)
  assert len({x['feedback_contrast']['observed_error'] for x in pair})==4
  assert len({digest(x['messages'][6:]) for x in pair})==4
 for row in [r for r in rows if r.get('feedback_contrast',{}).get('variant')=='permission_denied'][:10]:
  ep=Episode(row);ep.consume('{"status":"blocked","reason":"permission"}');assert not ep.result()['success'];negative.append('unobserved_permission_guess')
 # Incorrect direct completion must fail when the requested state is not reached.
 for row in [x for x in rows if x.get('long_context_target')][:10]:
  ep=Episode(row);ep.consume('{"status":"done"}');assert not ep.result()['success'];negative.append('false_completion')
 # Deleting the target before the first completion must fail rather than crash.
 row=next(x for x in rows if x.get('long_context_target'));ep=Episode(row)
 name=next(n for n,op in row['operations'].items() if op=='delete');ref=next(iter(ep.w.s['objects']))
 args=encode_args({'ref':ref,'revision':ep.w.s['objects'][ref]['revision']},layout_of(ep.w.schemas[name]))
 ep.consume('<tool_call>'+json.dumps({'name':name,'arguments':args})+'</tool_call>');ep.consume('{"status":"done"}')
 assert not ep.result()['success'];negative.append('deleted_target_guard')
 for raw in ['<think>unfinished','<tool_call>{"name":"x"}</tool_call>','<tool_call>{"arguments":{}}</tool_call>','<tool_call>not JSON</tool_call>','<tool_response>{"ok":true}</tool_response>']:
  assert not parse_output(raw)['ok'];negative.append('malformed_output')
 for layout in range(4):
  schema=wire_schema(SPECS['aggregate'][1],layout)
  tools=[{'type':'function','function':{'name':'sum_tool','parameters':schema}}]
  expected={'tool_calls':[{'function':{'name':'sum_tool','arguments':json.dumps(encode_args({'values':[1,2]},layout))}}]}
  parsed={'ok':True,'calls':[{'name':'sum_tool','arguments':encode_args({'values':[1,2],'method':'sum'},layout)}]}
  assert step_pass(parsed,expected,tools)
  parsed['calls'][0]['arguments']=encode_args({'values':[1,2],'method':'max'},layout)
  assert not step_pass(parsed,expected,tools);negative.append('default_normalization')
  assert not schema_valid(encode_args({'values':['bad']},layout),schema);negative.append('nested_type')
 for row in [r for r in rows if r['kind']=='parallel_read'][:12]:
  m=next(m for m in row['messages'] if m.get('parallel_required'));parsed=parse_output(action_text(m));assert step_pass(parsed,m,row['tools'])
  parsed['calls']=parsed['calls'][:1];assert not step_pass(parsed,m,row['tools']);negative.append('missing_parallel_call')
 report={'reference_rollouts_passed':len(rows),'counts':dict(counts),'feedback_contrast_groups':len(pairs),'negative_controls':dict(collections.Counter(negative)),'split_groups_disjoint':True,'unique_ids':len(ids),'model_inference_performed':False}
 (a.data/'harness_tests.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
if __name__=='__main__':main()
