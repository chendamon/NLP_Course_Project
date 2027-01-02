"""Deterministic original tool tasks, plus a screened subset of the previous single-turn corpus."""
from pathlib import Path
import json,random,hashlib,datetime,re,copy
from tasks import call,schema,show
ROOT=Path(__file__).resolve().parents[2]
S={'type':'string'}
N={'type':'integer','minimum':1}
B={'type':'boolean'}
def ident(split,family,i):
    return hashlib.sha256(f'mt2/{split}/{family}/{i}'.encode()).hexdigest()[:12]
def single(split,mode,i,q,tools,calls,answer='',family=None):
    uid=ident(split,mode,i)
    return dict(id=uid,group_id=family or uid,split=split,kind='single',mode=mode,user=q,tools=tools,calls=calls,answer=answer)
def legacy():
    # Keep sources and entire tool families apart, including distractors.
    src=ROOT/'rl_data/tool_single_v3/manifest.jsonl'
    rows=[json.loads(l) for l in src.open()]
    rows=[r for r in rows if r['subtype']=='legacy_schema_grounded_single_call' and r['prompt_tokens']<1500 and
          not re.search('password|api.key|access.token|secret|[<>]',r['query'],re.I)]
    random.Random(731).shuffle(rows)
    used=set();queries=set()
    for split,n in [('dev',72),('rl',180),('sft',300)]:
        count=0
        for r in rows:
            if r['output_split']!=('dev' if split=='dev' else 'train'):continue
            names={t['name'].casefold() for t in r['tools']}
            q=r['query'].casefold()
            if names & used or q in queries:continue
            used.update(names);queries.add(q)
            item=single(split,'natural',r['index'],r['query'],r['tools'],r['calls'])
            item.update(source_id=r['index'],source=r['source'])
            yield item
            count+=1
            if count==n:break
        assert count==n,(split,count)
BRANDS={'sft':['quarry','cypress','marina','alpine'],'rl':['ridge','plaza','grove','elm'],'dev':['delta','spruce','glen','bay']}
def parallel(split,i,mixed):
    mode='parallel_multiple' if mixed else 'parallel'
    uid=ident(split,mode,i);rng=random.Random(uid)
    dev=split=='dev'
    brand=BRANDS[split][i%4]
    domain=['ward','kitchen','stage','cabin','studio'][i//4%5] if not dev else ['gallery','salon','greenhouse'][i//4%3]
    field='station' if not dev else 'zone'
    unit='seconds' if not dev else 'minutes'
    name=f'{brand}_{domain}_timer';other=f'{brand}_{domain}_light'
    timer=schema(name,f'Start a timer for one {domain} {field}. Supply the duration in {unit}.',**{field:S,unit:N})
    light=schema(other,f'Set brightness in percent for one {domain} {field}.',**{field:S,'percent':N})
    tools=[timer,light] if mixed or i%3==0 else [timer]
    rng.shuffle(tools)
    actions=[];clauses=[]
    for j in range(2+i%3):
        code=f'{brand[:2].upper()}-{chr(65+j)}{rng.randint(10,99)}'
        amount=rng.randint(2,40)
        if mixed and j%2:
            clauses.append(f'lights in {code} at {amount}%')
            actions.append(call(other,**{field:code,'percent':amount}))
        else:
            length=amount*60 if not dev and (i+j)%2 else amount
            duration=f'{amount} minutes' if length!=amount else f'{amount} {unit}'
            clauses.append(f'a {duration} timer for {code}')
            actions.append(call(name,**{field:code,unit:length}))
    intro=(['Please arrange all of these at once','Set up the following independently','I need these settings for the next shift','At the same time, set'][i%4]
           if not dev else ['For opening time, could you get these ready','My setup list for today','Apply every item on this list together'][i%3])
    q=f'{intro} in the {domain}: '+', '.join(clauses[:-1])+' and '+clauses[-1]+'.'
    return single(split,mode,i,q,tools,actions)

def semantic(split,i):
    # Evaluation uses different fields, units, alias tables and phrasings.
    uid=ident(split,'semantic',i);rng=random.Random(uid)
    dev=split=='dev';brand=BRANDS[split][i//6%4]
    case=i%6
    tag=brand+'-'+str(rng.randint(100,9999));n=rng.randint(2,55)
    field='ticket' if dev else 'project'
    fn=brand+('_dispatch' if dev else '_render')+str(case)
    if case==0:
        field2='grams' if dev else 'milliseconds'
        unit='kg' if dev else 'seconds'
        q=f'Weigh out {n} kg for ticket {tag}.' if dev else f'Set the preview duration for {tag} to {n} seconds.'
        desc='Allocate materials by mass in grams.' if dev else 'Configure preview duration in milliseconds.'
        args={field2:n*1000};fields={field2:N}
    elif case==1:
        vals=['urgent','standard','deferred'] if dev else ['high','normal','low']
        words=['right away','regular','whenever convenient'] if dev else ['top priority','routine','not a rush']
        k=rng.randrange(3)
        q=f'Handle ticket {tag} {words[k]}.' if dev else f'Change priority on {tag} to {words[k]}.'
        desc='Choose the priority tier. '+', '.join(f'{w} means {a}' for w,a in zip(words,vals))
        fields={'priority':dict(type='string',enum=vals)};args={'priority':vals[k]}
    elif case==2:
        date=datetime.date(2027 if dev else 2026,rng.randint(1,12),rng.randint(1,26))
        q=f'Today is {date}. Put {tag} on the schedule for the day after tomorrow.' if dev else f'As of {date}, schedule {tag} for tomorrow.'
        desc='Schedule by calendar date in ISO YYYY-MM-DD.'
        fields={'date':S};args={'date':str(date+datetime.timedelta(days=2 if dev else 1))}
    elif case==3:
        enabled=bool(rng.randrange(2));flag='suppress_receipt' if dev else 'mute_alerts'
        q=(f'For {tag}, '+('send the receipt.' if enabled else 'skip sending a receipt.')) if dev else f'Please {"enable" if enabled else "disable"} alerts for {tag}.'
        desc='Set notification preferences. True suppresses delivery.'
        fields={flag:B};args={flag:not enabled}
    elif case==4:
        field2='delivery' if dev else 'options';literal=f'keep rack {n} clear'
        q=f'Ship {tag} by express and add the note "{literal}".' if dev else f'Use the quickest render for {tag}. Put "{literal}" in the notes.'
        desc='Save a nested policy. Use fast for express or quickest. Preserve notes verbatim.'
        fields={field2:schema('x','',speed={'type':'string','enum':['fast','slow']},notes=S)['parameters']}
        args={field2:dict(speed='fast',notes=literal)}
    else:
        path=f'./audit/{n}/raw data.csv' if dev else f'../drafts/v{n}/frame.png'
        q=f'Attach the relative file "{path}" to ticket {tag}.' if dev else f'Link "{path}" with {tag}, keeping the path unchanged.'
        fields={'path':S};args={'path':path};desc='Link a file. Pass the literal relative path.'
    tool=schema(fn,desc,**{field:S,**fields})
    tools=[tool,schema(brand+'_check','Read the status only.',**{field:S})] if i%5 else [tool]
    rng.shuffle(tools)
    result=single(split,'semantic',i,q,tools,[call(fn,**{field:tag,**args})])
    result['skill']=['unit','enum','date','boolean','nested','literal'][case];return result

def contrast(split,i):
    uid=ident(split,'contrast',i);rng=random.Random(uid)
    brand=BRANDS[split][i//5%4]
    entity='locker' if split=='dev' else ['sensor','printer','badge'][i//20%3]
    code=f'{brand}-{rng.randint(1000,99999)}'
    k=i%5;fn=f'{brand}_{entity}_read'
    full=schema(fn,f'Read the status of a {entity} by code.',code=S)
    backup=schema(brand+'_count',f'Count the number of {entity}s. Cannot retrieve individual details.')
    query=f'Is {entity} {code} active? Look up its status.' if split!='dev' else f'I need a status report on {entity} {code}.'
    bad=[backup];good=[full,backup]
    answer=f'The counter cannot report the status of an individual {entity}.'
    if k==1:
        query=f'Rename {entity} {code} to "North {i}".' if split!='dev' else f'Change the name on {code} to "North {i}".'
        fn=f'{brand}_rename';bad=[full];good=[full,schema(fn,'Change name.',code=S,name=S)]
        answer='The available lookup is read-only and cannot rename anything.'
    elif k==2:
        bad=[schema(fn,'Read status for one code and a mandatory branch. No default branch.',code=S,branch=S)]
        good=[full];answer=f'Which branch should I use to look up {code}?'
    elif k==3:
        bad=[schema(fn,'Only codes in the listed set can be inspected.',code={'type':'string','enum':[code+'B',code+'C']})]
        good=[full];answer=f'{code} is outside the supported set.'
    elif k==4:
        num=rng.randint(11,99)+(100 if split=='rl' else 0);query=f'What is {num} times {i+1}?' if split!='dev' else f'Compute the product of {num} and {i+1}.'
        fn=brand+'_product';bad=[schema(brand+'_format','Convert a number to a string.',value=N)]
        good=bad+[schema(fn,'Multiply two positive integers.',first=N,second=N)]
        answer=f'The product is {num*(i+1)}.'
    args={'first':num,'second':i+1} if k==4 else {'code':code}
    if k==1:args['name']=f'North {i}'
    rng.shuffle(good)
    return [single(split,'no_call',i,query,bad,[],answer,uid),single(split,'paired_call',i,query,good,[call(fn,**args)],family=uid)]
