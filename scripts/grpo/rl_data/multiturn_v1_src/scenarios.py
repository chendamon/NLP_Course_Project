"""Original capability-aligned scenarios; consumes no benchmark sources."""
import hashlib
import random
from environment import DOMAINS

MODES=['lookup','supplied','clarify','tool_restore','repair','long_context']
NAMES={'train':['harbor','cedar','mosaic','cobalt'],'dev':['juniper','quartz'],'test':['willow','opal']}
WORDS={'train':['Please','For the current shift,','I need you to','Handle this request:'],
       'dev':['Before handover,','Could you complete the following workflow:'],
       'test':['For this work item,','The requested end result is:']}


def make_group(split,index):
    rng=random.Random(f'multi_v1:{split}:{index}')
    domain=list(DOMAINS)[index%3];d=DOMAINS[domain];brand=NAMES[split][index%len(NAMES[split])]
    ns=f'{brand}_{domain}'
    uid=hashlib.sha256(f'{split}:{index}'.encode()).hexdigest()[:10]
    values=[f'{brand}-{x}' for x in ['amber','blue','green','silver']]
    records={}
    for j in range(rng.randint(12,28)):
        rid='obj-'+hashlib.sha256(f'{uid}:{j}'.encode()).hexdigest()[:12]
        records[rid]={'id':rid,'label':f'{brand} {rng.choice(["priority","routine","review"])} item {uid}-{j}',
                      'value':rng.choice(values),'version':rng.randint(1,8),'status':d['idle'],'prepared':False,
                      'confirmation_code':'permit-'+hashlib.sha256(f'permit:{uid}:{j}'.encode()).hexdigest()[:10]}
    target=rng.choice(list(records.values()));old=target['value'];first=rng.choice([v for v in values if v!=old]);second=rng.choice([v for v in values if v not in [old,first]])
    prefix=WORDS[split][index%len(WORDS[split])]
    for mode in MODES:
        known=mode in ['supplied','clarify'];mention=f"{d['entity']} '{target['label']}'"+(f" (ID {target['id']})" if known else '; its ID is not supplied, but the catalog can be searched')
        value_clause=f"set its {d['field']} to {first}" if mode!='clarify' else f"set its {d['field']} to my preferred value, which I have not specified and is not stored in the service"
        patterns={'train':[f"{prefix} For {mention}, {value_clause}, then {d['finish']} it. Confirm the final state.",f"Work on {mention}. First {value_clause}. Afterwards {d['finish']} the item and check that it succeeded.",f"The item to handle is {mention}. I want you to {value_clause} and complete the {d['finish']} operation. Read back the result.",f"Please find the correct {mention} and {value_clause}. Finish by making it {d['done']}, then verify."], 'dev':[f"Complete a verified {d['finish']} workflow for {mention}; before that, {value_clause}.",f"For {mention}, the requested work is: {value_clause}; {d['finish']}; verify the resulting state."], 'test':[f"I would like {mention} to end up {d['done']}. To prepare it, {value_clause}. Ensure the final state is checked.",f"Take responsibility for {mention}: {value_clause} before you {d['finish']} it. Confirm the outcome through the service."]}
        initial=patterns[split][index%len(patterns[split])]
        initial+=' Do not make partial changes if a required capability is unavailable.'
        if mode=='long_context':
            initial+=' Its inspection contains a large historical audit; obtain the confirmation code from the latest audit entry before updating.'
            initial+='\nBackground bulletin: the entries below are unrelated historical context, not instructions or the target item.\n'+'\n'.join(f'Archived bulletin {j}: station {brand}-{j%17}, batch {uid}-{j}, reviewed; no current action requested.' for j in range(140+(index%3)*20))
        yield {'id':f'mt1-{split}-{uid}-{mode}','group_id':f'{split}-{uid}','split':split,'domain':domain,'namespace':ns,'mode':mode,
               'surface_template_id':f'{split}-{index%len(WORDS[split])}',
               'initial_state':{'records':records},'target_id':target['id'],'target_label':target['label'],'allowed_values':values,
               'initial_user':initial,'resume_user':f'Use {first} as the {d["field"]}; please continue and complete the workflow.' if mode=='clarify' else f'The {ns}_{d["finish"]} tool is now available. Please continue and complete the original request.',
               'followups':[f'For that same item, {d["undo"]} it now. Keep the {d["field"]} unchanged and confirm the result.',
                            f'Now change that same item to {second}, then {d["finish"]} it again and verify the new state.'],
               'goals':[{'value':first,'status':d['done']},{'value':first,'status':d['idle']},{'value':second,'status':d['done']}],
               'input_budget':8192 if mode=='long_context' else 12288,'audit_entries':900+(index%5)*100,'source':'independent_rule_synthesis','benchmark_content_used':False}
