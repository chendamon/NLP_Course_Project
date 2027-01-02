"""Original, rule-verifiable positive tasks; never imports benchmark content."""
import copy
import datetime as dt
import random

KINDS = ['enum_alias', 'unit_conversion', 'date_resolution', 'boolean_semantics',
         'nested_list', 'optional_semantics']


def semantic_args(kind, spec):
    if kind == 'enum_alias':
        return {'parcel_id':spec['id'], 'service':{'next business day':'EXPRESS', 'lowest cost':'ECONOMY', 'within three business days':'STANDARD'}[spec['intent']]}
    if kind == 'unit_conversion':
        return {'session_id':spec['id'], 'duration_seconds':spec['minutes']*60, 'payload_bytes':spec['kib']*1024}
    if kind == 'date_resolution':
        return {'inspection_id':spec['id'], 'scheduled_date':(dt.date.fromisoformat(spec['anchor'])+dt.timedelta(days=spec['offset'])).isoformat()}
    if kind == 'boolean_semantics':
        return {'archive_id':spec['id'], 'include_archived':not spec['active_only'], 'ascending':not spec['newest_first']}
    if kind == 'nested_list':
        return {'rack_id':spec['id'], 'filter':{'channels':list(dict.fromkeys(spec['channels'])), 'minimum_samples':spec['minimum']}}
    if kind == 'optional_semantics':
        return {'ledger_id':spec['id'], 'limit':spec['count'], 'sort_by':'created_at', 'direction':'desc'}
    raise ValueError(kind)


def semantic_rows(split):
    rows=[]
    for kind in KINDS:
        for i in range(30 if split=='train' else 5):
            rid=f'{"QA" if split=="train" else "VX"}-{kind[:3]}-{i+100}'
            spec={'id':rid}
            idkeys={'enum_alias':'parcel_id','unit_conversion':'session_id','date_resolution':'inspection_id',
                    'boolean_semantics':'archive_id','nested_list':'rack_id','optional_semantics':'ledger_id'}
            props={idkeys[kind]:{'type':'string'}};required=[idkeys[kind]]
            if kind=='enum_alias':
                spec['intent']=['next business day','lowest cost','within three business days'][i%3]
                props['service']={'type':'string','enum':['EXPRESS','ECONOMY','STANDARD']};required+=['service']
                desc='Choose a parcel service: EXPRESS delivers the next business day; ECONOMY minimizes cost; STANDARD delivers within three business days.'
                query=f'For parcel {rid}, my priority is {spec["intent"]}. Select the matching service.'
            elif kind=='unit_conversion':
                spec.update(minutes=3+i,kib=11+i*3)
                props.update(duration_seconds={'type':'integer','minimum':1},payload_bytes={'type':'integer','minimum':1});required+=['duration_seconds','payload_bytes']
                desc='Configure a capture session. Duration is in seconds, payload cap in bytes. One minute is 60 seconds; one KiB is 1024 bytes.'
                query=f'Set capture session {rid} to run for {spec["minutes"]} minutes with a {spec["kib"]} KiB payload cap.'
            elif kind=='date_resolution':
                anchor=dt.date(2028 if split=='train' else 2030,2,1)+dt.timedelta(days=i*9)
                spec.update(anchor=anchor.isoformat(),offset=[1,2,7][i%3])
                props['scheduled_date']={'type':'string','pattern':r'^\d{4}-\d{2}-\d{2}$'};required+=['scheduled_date']
                desc='Schedule an inspection on an ISO YYYY-MM-DD date. Resolve relative dates using the explicit reference date in the request, not the system date.'
                phrase={1:'tomorrow',2:'the day after tomorrow',7:'one week later'}[spec['offset']]
                query=f'The reference date is {spec["anchor"]}. Schedule inspection {rid} for {phrase}.'
            elif kind=='boolean_semantics':
                spec.update(active_only=bool(i%2),newest_first=bool((i//2)%2))
                props.update(include_archived={'type':'boolean'},ascending={'type':'boolean'});required+=['include_archived','ascending']
                desc='Search an archive. include_archived=true includes archived entries alongside active ones; false returns only active entries. ascending=true sorts oldest first; false sorts newest first.'
                query=f'Search archive {rid}, '+('excluding archived entries' if spec['active_only'] else 'including archived entries')+', '+('newest first.' if spec['newest_first'] else 'oldest first.')
            elif kind=='nested_list':
                spec.update(channels=[f'ch-{i+2}',f'ch-{i+4}',f'ch-{i+2}',f'ch-{i+5}'],minimum=2+i)
                props['filter']={'type':'object','properties':{'channels':{'type':'array','items':{'type':'string'},'uniqueItems':True,'minItems':1},'minimum_samples':{'type':'integer','minimum':1}},'required':['channels','minimum_samples'],'additionalProperties':False};required+=['filter']
                desc='Select rack channels. Remove duplicate channel names while preserving first-mentioned order. filter.minimum_samples is the inclusive observation count threshold.'
                query=f'For rack {rid}, consider {", ".join(spec["channels"])} and return channels with no fewer than {spec["minimum"]} samples.'
            else:
                spec['count']=3+i
                props.update(limit={'type':'integer','minimum':1,'default':50},sort_by={'type':'string','enum':['created_at','amount'],'default':'amount'},direction={'type':'string','enum':['asc','desc'],'default':'asc'})
                desc='Read ledger entries. limit sets how many entries to return. created_at sorts by creation time; amount sorts by monetary amount. desc places the latest/largest first. Optional fields must follow explicit user intent rather than defaults.'
                query=f'From ledger {rid}, show just the newest {spec["count"]} entries.'
            if split=='dev':
                if kind=='enum_alias':
                    intent={'next business day':'arrival on the following business day','lowest cost':'the cheapest available delivery','within three business days':'delivery within a three-business-day window'}[spec['intent']]
                    query=f'Choose shipping for {rid}: I need {intent}.'
                elif kind=='unit_conversion':
                    query=f'Capture settings requested for {rid}: payload allowance {spec["kib"]} KiB; elapsed recording time {spec["minutes"]} minutes. Apply both settings.'
                elif kind=='date_resolution':
                    query=f'Inspection reference {rid} should be booked {spec["offset"]} calendar days after {spec["anchor"]}. Use that explicit date as the anchor.'
                elif kind=='boolean_semantics':
                    query=f'For {rid}, order results '+('from most recent to earliest' if spec['newest_first'] else 'from earliest to most recent')+' and '+('restrict results to active entries.' if spec['active_only'] else 'keep both active and archived entries.')
                elif kind=='nested_list':
                    query=f'Use rack {rid}. Channel names in requested order: {" / ".join(spec["channels"])}. Deduplicate; the sample-count floor is {spec["minimum"]}.'
                else:
                    query=f'Ledger {rid}: return {spec["count"]} records at most, with the most recently created record first.'
            tool={'name':f'semantic_{split}_{kind}.apply','description':desc,
                  'parameters':{'type':'object','properties':props,'required':required,'additionalProperties':False}}
            tools=[tool]
            if i%2:
                tools.append({'name':f'semantic_{split}_{kind}.describe_api','description':'Return documentation about the API only; cannot carry out requests, access records, or alter configuration.',
                              'parameters':{'type':'object','properties':{},'required':[],'additionalProperties':False}})
                random.Random(f'{split}:{kind}:{i}').shuffle(tools)
            rows.append({'source':'synthetic','source_id':f'v3:{split}:{kind}:{i}','original_split':split,
                'query':query,'tools':tools,'calls':[{'name':tool['name'],'arguments':semantic_args(kind,spec)}],
                'task_type':'single' if len(tools)==1 else 'multiple','subtype':'semantic_'+kind,'synthetic':True,
                'family':f'semantic_{split}_{kind}','language':'en','quality_tier':'rule_verified_semantic_transform',
                'evidence':{'kind':'semantic_transform','transform':kind,'spec':spec,'target_name':tool['name']}})
    return rows


def paired_rows(original, split):
    rows=[]
    kinds=['missing_required','unsupported_detail','operation_mismatch','no_tools']
    for k,kind in enumerate(kinds):
        candidates=[r for r in original if r['output_split']==split and r['subtype']==kind]
        random.Random('v3:'+split+kind).shuffle(candidates)
        n=45 if split=='train' else [8,8,7,7][k]
        for neg in candidates[:n]:
            row=copy.deepcopy(neg);request=copy.deepcopy(neg['evidence']['request'])
            direct=next(r for r in original if r['output_split']==split and r['family']==neg['family'] and r['subtype']=='direct_call')
            tool=copy.deepcopy(direct['tools'][0]);args=copy.deepcopy(request['arguments'])
            name=tool['name'];query=neg['query']
            if kind=='missing_required':
                ident='REC-'+neg['index'][:10].upper();args[request['id_key']]=ident
                query=f'Retrieve the {request["entity"]} at site {args["site"]}. The record identifier is {ident}.'
                if neg['language']=='zh':query=f'请查询 {args["site"]} 站点的{request["entity"]}，档案编号为 {ident}。'
            elif kind=='unsupported_detail':
                tool['parameters']['properties']['detail']['enum'].append('raw_binary')
                tool['description']+=' This deployment supports raw_binary detail output as well as summary and full.'
            elif kind=='operation_mismatch':
                tool['name']=name.replace('.get_record','.delete_record');name=tool['name']
                tool['description']=f'Delete the {request["entity"]} by identifier at a supported site. This tool performs deletion, not retrieval.'
                tool['parameters']['properties']={key:value for key,value in tool['parameters']['properties'].items() if key in args}
                tool['parameters']['required']=list(args)
            row.update(source_id='v3:pair:'+neg['index'],query=query,tools=[tool],calls=[{'name':name,'arguments':args}],
                       task_type='single',subtype='paired_callable_'+kind,quality_tier='rule_verified_callable_counterpart',
                       evidence={'kind':'callable_counterpart','parent_index':neg['index'],'parent_subtype':kind,
                                 'change':'supply_record_identifier' if kind=='missing_required' else 'provide_supporting_tool',
                                 'supplied_identifier':args.get(request['id_key']) if kind=='missing_required' else None})
            for key in ['index','output_split','prompt_tokens']:row.pop(key,None)
            rows.append(row)
        assert len(candidates)>=n
    return rows


def verify_added(row, original):
    e=row['evidence'];call=row['calls'][0]
    if e['kind']=='semantic_transform':
        assert call=={'name':e['target_name'],'arguments':semantic_args(e['transform'],e['spec'])}
        return
    parent=original[e['parent_index']];assert not parent['calls']
    assert row['original_split']==parent['original_split']
    request=parent['evidence']['request'];args=copy.deepcopy(request['arguments'])
    if e['parent_subtype']=='missing_required':
        args[request['id_key']]=e['supplied_identifier'];assert e['supplied_identifier'] in row['query']
    else:assert row['query']==parent['query']
    assert call['arguments']==args
    if e['parent_subtype']=='operation_mismatch':assert call['name'].endswith('.delete_record')
    else:assert call['name'].endswith('.get_record')
    assert any(t['name']==call['name'] for t in row['tools'])
