"""Whole-request combinations, semantic contrasts, and independent evaluation-only families."""
from generate import *

def combos(split,items,n):
    # Combine unrelated real requests, preserving tool schemas and complete answers.
    rng=random.Random(ident(split,'combine',1))
    seen=set()
    while len(seen)<n:
        a,b=rng.sample(items,k=2)
        pair=tuple(sorted([a['id'],b['id']]))
        if pair in seen or len(a['tools'])+len(b['tools'])>10:continue
        if a['calls'][0]['name']==b['calls'][0]['name']:continue
        seen.add(pair)
        tools=a['tools']+b['tools'];rng.shuffle(tools)
        q=(f"I have two independent requests. {a['user']} Also, {b['user']}" if split!='dev'
           else f"Could you take care of both items together?\n• {b['user']}\n• {a['user']}")
        task=single(split,'parallel_multiple','real'+str(len(seen)),q,tools,a['calls']+b['calls'])
        task.update(parents=list(pair),source='paired_natural')
        yield task

def routing(split,i):
    dev=split=='dev';tag=ident(split,'route',i)[:6].upper()
    brand=BRANDS[split][i%4];rng=random.Random(tag)
    cities={'PDX':'Portland','BOS':'Boston','DUB':'Dublin','YVR':'Vancouver','MEL':'Melbourne'} if not dev else {'FCO':'Rome','ZRH':'Zurich','BER':'Berlin','HND':'Tokyo'}
    code=rng.choice(list(cities));keep=i%3==0
    city=code if keep else cities[code]
    fn=brand+('_manifest' if dev else '_waybill')
    fields={'reference':S,'destination':dict(type='string',description='Use the airport code exactly.' if keep else 'Use the full city name, not the airport code.')}
    tool=schema(fn,'Set destination for a parcel. '+', '.join(f'{c} = {v}' for c,v in cities.items()),**fields)
    q=f'Redirect parcel {tag} to {code}.' if not dev else f'{code} is the new destination. Please amend consignment {tag}.'
    task=single(split,'semantic','route'+str(i),q,[tool],[call(fn,reference=tag,destination=city)])
    task['skill']='literal_code' if keep else 'city_alias'
    return task

def challenge():
    # Deliberately absent in both training stages: percentages, lists of objects,
    # distractor-only requests and repeated names with different arguments.
    for i in range(24):
        idx=f'RF-{730+i}';n=11+i
        tool=schema('lab_blend','Mix an ordered list of ingredients. Give concentration as an integer percentage.',
                    batch=S,ingredients={'type':'array','items':schema('','',name=S,percent=N)['parameters']})
        row=single('dev','semantic','lab'+str(i),f'For batch {idx}, blend {n/100:.2f} mint, then the remainder lemon. Keep that order.',
                   [tool],[call('lab_blend',batch=idx,ingredients=[dict(name='mint',percent=n),dict(name='lemon',percent=100-n)])])
        row['skill']='unseen_composition'
        yield row
        stock=schema('shelf_count','Retrieve available quantities for one title.',title=S)
        title=f'Near the Mill, edition {i+1}'
        yield single('dev','no_call','book'+str(i),f'Please reserve "{title}" for pickup.',[stock],[],
                     'I can check stock but cannot place a reservation.')
        fn=schema('set_tray','Assign a sample to one numbered tray.',sample=S,tray=N)
        yield single('dev','parallel','tray'+str(i),f'Trays {n} and {n+3} are for {idx}A and {idx}B respectively. Set both now.',
                     [fn],[call('set_tray',sample=idx+'A',tray=n),call('set_tray',sample=idx+'B',tray=n+3)])
