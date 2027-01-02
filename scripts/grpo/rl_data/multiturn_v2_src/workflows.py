"""Generate multi-turn state and independently replayable demonstrations."""
import random,copy
from generate import BRANDS,ident,N,S
from tasks import call,schema,show
MODES=['lookup','supplied','clarify','tool_restore','repair','long_context','transfer','batch','conditional','revise']
DOMAINS={'sft':[('device','volume','set_volume'),('desk','height','adjust_height'),('bin','units','restock'),('job','workers','scale')],
         'rl':[('lamp','brightness','dim'),('pod','replicas','resize'),('pool','credits','fund'),('fan','speed','regulate')],
         'dev':[('mixer','gain','tune'),('freezer','capacity','configure'),('vault','tokens','deposit'),('room','seats','arrange')]}
def workflow(split,i):
    mode=MODES[i%len(MODES)]
    # Same underlying record within a group. Vary availability and user information.
    j=i//len(MODES)
    # No related dev instances. In training, only paired availability cases share a world.
    world=i if split=='dev' or mode not in ('lookup','supplied','clarify','tool_restore') else 'contrast'+str(j)
    gid=ident(split,'world',world)
    rng=random.Random(gid);dev=split=='dev'
    entity,slot,verb=DOMAINS[split][j%4]
    brand=BRANDS[split][(j//4)%4]
    prefix=f'{brand}_{entity}_'
    field=entity+('_key' if dev else '_id')
    names={op:prefix+word for op,word in zip(['find','get','set','add','move'],
            ['resolve','describe',verb,'increment','reassign'] if dev else ['search','read',verb,'increase','transfer'])}
    labels=[f'{brand.title()} {w} {rng.randint(100,999)}' for w in ['North','East','West']]
    ids=[f'{entity[:2].upper()}{rng.randint(10000,99999)}{k}' for k in range(3)]
    a,b,c=ids
    initial={k:rng.randint(25,65) for k in ids};state=initial.copy()
    revision=mode=='repair'
    tools=[schema(names['find'],f'Find the active {field} from a label.',label=S),
           schema(names['get'],f'Read current {slot} and revision by {field}.',**{field:S}),
           schema(names['set'],f'Set the absolute {slot} of one {entity}.'+(' First read the latest revision.' if revision else ''),**{field:S,slot:N,**({'revision':N} if revision else {})})]
    if mode=='transfer' or j%4==2:
        tools.append(schema(names['move'],f'Transfer {slot} from {field} to destination ID in one atomic operation.',**{field:S,'destination':S,'quantity':N}))
    if mode in ('conditional','batch') or j%2:
        tools.append(schema(names['add'],f'Increase {slot} by a positive quantity.',**{field:S,'quantity':N}))
    rng.shuffle(tools)
    turns=[];oracle=[]
    def event(user,actions,reply,updates=None,reads=(),**kw):
        changes=updates or {}
        state.update(changes)
        turns.append(dict(user=user,state=state.copy(),reads=[list(x) for x in reads],changed=list(changes),**kw))
        oracle.append([show(batch) for batch in actions]+[reply])
    def get(k):return call(names['get'],**{field:k})
    def setval(k,n,**kw):return call(names['set'],**{field:k,slot:n,**kw})
    def move(k,target,n):return call(names['move'],**{field:k},destination=target,quantity=n)
    def inc(k,n):return call(names['add'],**{field:k},quantity=n)
    n=rng.randint(68,94);m=rng.randint(10,22);u=rng.randint(2,9)
    old=initial[a]
    label=labels[0]
    req=f'For {entity} {a}, set {slot} to {n}.' if not dev else f'I want {a} running with {n} as its {slot} setting.'
    if mode in ('lookup','long_context'):
        q=f'Find the {entity} named "{label}" and change its {slot} to {n}.' if not dev else f'Bring the {slot} of "{label}" to {n}. I only know its label.'
        if mode=='long_context':
            q+='\nEarlier log entries for unrelated records (historical only):\n'+'\n'.join(f'{k}: {entity} {ids[k%3]} had {slot} {rng.randint(1,90)} before maintenance.' for k in range(180))
        event(q,[[call(names['find'],label=label)],[setval(a,n)]],f'{label} now has {slot} {n}.',{a:n},[('find',a)])
    elif mode=='transfer':
        event(f'Move {u} {slot} from {a} to {b} in a single transfer.' if not dev else f'Reassign {u} {slot} to {b}, drawing them from {a}. Use the transfer operation.',
              [[move(a,b,u)]],f'Moved {u} from {a} to {b}.',{a:old-u,b:initial[b]+u})
    elif mode=='batch':
        event(f'Increase {slot} on {a} by {u} and on {b} by {m}. Apply both independently.' if not dev else f'Add {m} to {b} and {u} to {a} for {slot}.',
              [[inc(a,u),inc(b,m)]],f'Added {u} to {a} and {m} to {b}.',{a:old+u,b:initial[b]+m})
    elif mode=='conditional':
        # Conditional write depends on a real observation, including the no-op branch.
        write=old<45
        q=f'Check {slot} for {a}. Only if it is below 45, increase it by {u}.' if not dev else f'If {a} has at least 45 {slot}, leave it alone. Otherwise add {u}. Check first.'
        event(q,[[get(a)]]+([[inc(a,u)]] if write else []),
              f'It was {old}, so I added {u}.' if write else f'It was {old}. No change needed.',{a:old+u} if write else {},[] if write else [('get',a)])
    elif mode=='repair':
        event(req,[[get(a)],[setval(a,n,revision=1)],[get(a)],[setval(a,n,revision=2)]],
              f'I refreshed the revision and changed {slot} to {n}.',{a:n})
    else:
        if mode=='clarify':
            event(f'Set the {slot} on {a} to my preferred value. I have not given you the number.' if not dev else f'Change {a} to a new {slot}. I will choose the value.',
                  [],f'What {slot} value should I set for {a}?',pause='clarify')
            req=f'Use {n} for it, please.' if not dev else f'{n} is my choice. Go ahead.'
        if mode=='tool_restore':
            event(req+' Use the dedicated absolute setting tool only. If missing, wait and do nothing.',
                  [],f'The required {slot} setting tool is unavailable.',pause='tool_restore',hidden=names['set'])
            req=f'{names["set"]} is available now. Finish my request.' if not dev else 'I just enabled the missing function. Please resume.'
        event(req,[[setval(a,n)]],f'Updated {a} to {n}.',{a:n})
    if mode=='transfer':
        event(f'Now send {u} of those {slot} onward from the recipient to {c}.',[[move(b,c,u)]],
              f'Sent {u} on to {c}.',{b:initial[b],c:initial[c]+u})
    elif mode=='revise':
        event(f'Actually, replace that with {m} instead.' if not dev else f'I changed my mind. Make it {m}.',[[setval(a,m)]],f'The new {slot} is {m}.',{a:m})
    elif mode=='batch':
        event('Check both current settings now.' if not dev else 'Read back the two updated values.',[[get(a),get(b)]],
              f'{a} has {state[a]} and {b} has {state[b]}.',reads=[('get',a),('get',b)])
    else:
        event(f'Read the current {slot} of the same {entity} now.' if not dev else 'Can you report its latest value directly from the service?',
              [[get(a)]],f'{a} currently has {slot} {state[a]}.',reads=[('get',a)])
    if mode in ('revise','batch','transfer','long_context') or dev and mode in ('supplied','lookup'):
        target=c if mode=='transfer' else b if mode=='batch' else a
        new=rng.randint(95,99)
        event(f'Finally, set {slot} on {target} to {new}.' if not dev else f'One last change for {target}. Use {new} as the absolute {slot}.',
              [[setval(target,new)]],f'Set {target} to {new}.',{target:new})
    if dev and mode in ('transfer','batch','conditional'):
        event(f'Compare the latest {slot} on {a} and {c}. Retrieve both before answering.',
              [[get(a),get(c)]],f'{a} has {state[a]} and {c} has {state[c]}.',reads=[('get',a),('get',c)])
    task=dict(id=ident(split,mode,i),group_id=gid,kind='multi',mode=mode,split=split,domain=entity,field=field,slot=slot,initial=initial,
              directory=dict(zip(labels,ids)),tools=tools,ops={name:k for k,name in names.items()},turns=turns,
              budget=sum(s.count('<tool_call>') for turn in oracle for s in turn))
    return task,oracle
