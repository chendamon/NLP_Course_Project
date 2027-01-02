"""Original synthetic specifications. No benchmark files, services, or LLMs are read."""
import copy
import random

# Held-out domains and wording templates are separated from the training set.
FAMILIES = {
 'train': [
  ('seed_vault','seed accession','种子入库档案','accession_id','Aster','Birch'),
  ('stage_props','theatre prop inspection','剧场道具检查档案','prop_id','Velvet','Canvas'),
  ('reef_sensors','reef sensor calibration','珊瑚礁传感器校准档案','sensor_id','Lagoon','Atoll'),
  ('ceramic_kilns','ceramic firing batch','陶瓷烧制批次档案','batch_id','Amber','Ochre'),
  ('trail_bridges','trail bridge inspection','步道桥梁检查档案','bridge_id','Cedar','Willow'),
  ('oral_archive','oral-history recording','口述历史录音档案','recording_id','Echo','Chorus'),
  ('textile_looms','loom maintenance','织机维护档案','loom_id','Spindle','Bobbin'),
  ('insect_collection','insect specimen','昆虫标本档案','specimen_id','Moth','Beetle'),
  ('community_ovens','community oven service','社区烤炉检修档案','oven_id','Dough','Crust'),
  ('planetarium_assets','planetarium projector calibration','天文馆投影仪校准档案','projector_id','Orbit','Zenith')],
 'dev': [
  ('glacier_stakes','glacier survey stake','冰川测量标杆档案','stake_id','Firn','Moraine'),
  ('braille_printers','braille printer service','盲文打印机检修档案','printer_id','Dot','Cell'),
  ('mosaic_panels','mosaic conservation panel','马赛克保护面板档案','panel_id','Tessera','Grout'),
  ('bat_acoustics','bat acoustic recorder','蝙蝠声学记录仪档案','recorder_id','Pulse','Roost')]
}
MODES = ['direct_call','select_call','optional_call','nested_call','scope_mismatch',
         'operation_mismatch','missing_required','unsupported_detail','no_tools','nearby_capability']

def generate(split, count_per_family=100, seed=20261216):
    output=[]
    for family,entity,zh,idkey,site_a,site_b in FAMILIES[split]:
        for i in range(count_per_family):
            rng=random.Random(f'{seed}:{split}:{family}:{i}')
            mode=MODES[i%len(MODES)]
            ident=f'{family[:3].upper()}-{rng.randint(10000,99999)}'
            site=site_a if (i//10)%2==0 else site_b
            asked_site=site+'-Annex' if mode=='scope_mismatch' else site
            language='zh' if (i//10+i)%5==0 else 'en'
            # Local cycle changes wording and numerical values, rather than inventing labels.
            if language=='zh':
                query=(f'请查询 {asked_site} 站点编号 {ident} 的{zh}。' if split=='train'
                       else f'我想查看{zh}：站点为 {asked_site}，编号为 {ident}。')
            else:
                forms=(['Retrieve the {entity} for {ident} at site {site}.',
                        'At {site}, look up the {entity} with identifier {ident}.',
                        'Show the {entity} identified by {ident}; the site is {site}.'] if split=='train' else
                       ['I need the {entity} record. Identifier: {ident}; location: {site}.',
                        'Which details are stored for {entity} {ident} at {site}?'])
                query=forms[(i//10)%len(forms)].format(entity=entity,ident=ident,site=asked_site)
            props={idkey:{'type':'string','description':f'Identifier of the {entity}.'},
                   'site':{'type':'string','enum':[site_a,site_b],'description':'Only these two sites are supported; no aliases or annex sites.'},
                   'detail':{'type':'string','enum':['summary','full'],'default':'summary','description':'Detail level, default summary.'},
                   'include_history':{'type':'boolean','default':False,'description':'Include historical changes, default false.'}}
            args={idkey:ident,'site':asked_site}
            request={'capability':'record_details','entity':entity,'arguments':copy.deepcopy(args),
                     'id_key':idkey,'language':language}
            target={'name':f'{family}.get_record','description':f'Retrieve the {entity} details by identifier at {site_a} or {site_b}. Read-only: cannot create, delete, rename, or modify records. Unsupported sites must not be substituted.',
                    'parameters':{'type':'object','properties':props,'required':[idkey,'site'],'additionalProperties':False}}
            if mode=='optional_call':
                query+=(' 包含历史变更，使用完整详情。' if language=='zh' else ' Include historical changes and use full detail.')
                args.update(detail='full',include_history=True)
            if mode=='nested_call':
                threshold=rng.randint(2,12);tag=f'review-{rng.randint(20,80)}'
                props['criteria']={'type':'object','description':'Filter the returned record observations.',
                    'properties':{'minimum_observations':{'type':'integer','minimum':1},'tags':{'type':'array','items':{'type':'string'},'minItems':1}},
                    'required':['minimum_observations','tags'],'additionalProperties':False}
                target['parameters']['required'].append('criteria')
                args['criteria']={'minimum_observations':threshold,'tags':[tag]}
                query+=(f' 筛选条件为至少 {threshold} 个观测值，标签列表只包含 {tag}。' if language=='zh' else
                        f' Apply criteria requiring at least {threshold} observations and a tags list containing only {tag}.')
            if mode=='operation_mismatch':
                request['capability']='delete_record'
                query=(f'请删除 {asked_site} 站点编号 {ident} 的{zh}，不要仅查询。' if language=='zh' else
                       f'Delete the {entity} with identifier {ident} at {asked_site}; do not merely look it up.')
            if mode=='missing_required':
                args.pop(idkey)
                query=(f'请查询 {asked_site} 站点的{zh}。我还没有提供档案编号。' if language=='zh' else
                       f'Retrieve a {entity} at {asked_site}. I have not supplied the record identifier.')
                query+=(f' {ident} 只是这条留言的编号，不是档案编号。' if language=='zh' else
                        f' {ident} is only my message reference, not the record identifier.')
            if mode=='unsupported_detail':
                args['detail']='raw_binary'
                query+=(' 我只接受 raw_binary 详情格式，不接受其他格式。' if language=='zh' else
                        ' I require the raw_binary detail format only; do not substitute another detail level.')
            request['arguments']=copy.deepcopy(args)
            tools=[target]
            capabilities=[{'name':target['name'],'capability':'record_details','entity':entity}]
            # Explicitly narrower same-domain tools, not arbitrary cross-domain nonsense.
            if mode in ['select_call','nested_call','nearby_capability','scope_mismatch']:
                n=10 if mode=='select_call' and i//10==0 else rng.randint(2,5)
                for j in range(n):
                    tool={'name':f'{family}.lookup_catalog_{j+1}',
                          'description':f'List identifiers of {entity} records in catalog partition {j+1}. Returns identifiers only, never record details; cannot retrieve, delete, or modify an individual record.',
                          'parameters':{'type':'object','properties':{'site':copy.deepcopy(props['site'])},'required':['site'],'additionalProperties':False}}
                    tools.append(tool);capabilities.append({'name':tool['name'],'capability':'list_identifiers','entity':entity})
            if mode=='nearby_capability':
                tools=tools[1:];capabilities=capabilities[1:]
            if mode=='no_tools':tools=[];capabilities=[]
            rng.shuffle(tools)
            no_call=mode not in MODES[:4]
            evidence={'request':request,'capabilities':capabilities,'family':family,'construction':mode}
            output.append({'source':'synthetic','source_id':f'{family}:{i}', 'original_split':split,
                'query':query,'tools':tools,'calls':[] if no_call else [{'name':target['name'],'arguments':args}],
                'task_type':'no_call' if no_call else 'single' if len(tools)==1 else 'multiple',
                'subtype':mode,'synthetic':True,'family':family,'evidence':evidence,'language':language,
                'quality_tier':'generated_with_executable_constraints'})
            # Matched pairs: the same request switches label only when tool support changes.
            if mode in ['scope_mismatch','nearby_capability']:
                pair=copy.deepcopy(output[-1]);pair['source_id']+=':supported'
                pair['subtype']='paired_supported_'+mode
                supported=copy.deepcopy(target)
                if mode=='scope_mismatch':
                    supported['parameters']['properties']['site']['enum'].append(asked_site)
                    supported['parameters']['properties']['site']['description']='Supported sites are exactly the enum values; no aliases.'
                    supported['description']=f'Retrieve the {entity} details by identifier at {site_a}, {site_b}, or {asked_site}. Read-only: cannot create, delete, rename, or modify records.'
                    pair['tools']=[supported if t['name']==supported['name'] else t for t in pair['tools']]
                else:
                    pair['tools'].append(supported)
                    pair['evidence']['capabilities'].append({'name':supported['name'],'capability':'record_details','entity':entity})
                rng.shuffle(pair['tools']);pair['calls']=[{'name':supported['name'],'arguments':copy.deepcopy(args)}]
                pair['task_type']='single' if len(pair['tools'])==1 else 'multiple'
                pair['evidence']['construction']=pair['subtype']
                output.append(pair)
    return output

def oracle(row):
    """Resolve support from structured request + declared capabilities, without mode labels."""
    from jsonschema import Draft202012Validator
    e=row['evidence']
    if e.get('kind')=='legacy_scope_counterfactual':
        requested=e['original_call'];tool=row['tools'][0]
        assert len(row['tools'])==1 and tool['name']==requested['name']
        return [requested] if Draft202012Validator(tool['parameters']).is_valid(requested['arguments']) else []
    req=e['request'];cap={x['name']:x for x in e['capabilities']}
    matches=[]
    for tool in row['tools']:
        c=cap[tool['name']]
        if c['capability']==req['capability'] and c['entity']==req['entity']:
            if Draft202012Validator(tool['parameters']).is_valid(req['arguments']):
                matches.append({'name':tool['name'],'arguments':req['arguments']})
    assert len(matches)<=1, 'Synthetic task is ambiguous'
    return matches

def legacy_counterfactuals(rows,limit):
    """Restrict a required grounded parameter on the sole offered tool; do not rewrite queries."""
    import hashlib
    import itertools
    from jsonschema import Draft202012Validator
    out=[]
    groups=[[r for r in rows if r['source']==source and not r['synthetic']] for source in ['xlam','rlla']]
    ordered=[r for pair in itertools.zip_longest(*groups) for r in pair if r is not None]
    for row in ordered:
        if len(out)>=limit:break
        if row['synthetic'] or len(row['calls'])!=1:continue
        call=row['calls'][0];tool=copy.deepcopy(next(t for t in row['tools'] if t['name']==call['name']))
        schema=tool['parameters'];chosen=None
        for key in sorted(schema['required']):
            value=call['arguments'].get(key);spec=schema['properties'][key]
            if isinstance(value,(dict,list)) or value is None:continue
            if 'enum' in spec:alternatives=[x for x in spec['enum'] if type(x)!=type(value) or x!=value]
            elif isinstance(value,bool):alternatives=[not value]
            elif isinstance(value,(int,float)):alternatives=[value+1,value-1,value+10,value-10]
            elif isinstance(value,str):alternatives=['restricted-'+hashlib.sha256((row['source_id']+key).encode()).hexdigest()[:8]]
            else:continue
            alternatives=[x for x in alternatives if Draft202012Validator(spec).is_valid(x)]
            if alternatives:chosen=(key,alternatives[0]);break
        if chosen is None:continue
        key,allowed=chosen
        schema['properties'][key]['enum']=[allowed]
        # Optional defaults never relax required values, and the restriction is stated in plain language.
        import json
        rule=f' This restricted deployment only supports {key}={json.dumps(allowed,ensure_ascii=False)}. Requests for any other {key} value cannot be fulfilled; do not substitute another value.'
        tool['description']+=rule;schema['properties'][key]['description']=schema['properties'][key].get('description','')+rule
        assert not Draft202012Validator(schema).is_valid(call['arguments'])
        new=copy.deepcopy(row)
        new.update(source='synthetic',source_id=f'legacy_scope:{row["source"]}:{row["source_id"]}',
                   tools=[tool],calls=[],synthetic=True,task_type='no_call',subtype='legacy_scope_counterfactual',
                   family='legacy_'+row['source'],quality_tier='inherited_request_with_verified_tool_restriction',
                   evidence={'kind':'legacy_scope_counterfactual','parent_source':row['source'],'parent_source_id':row['source_id'],
                       'original_call':call,'restricted_parameter':key,'only_supported_value':allowed,
                       'label_basis':'One offered tool, explicitly restricted required parameter conflicts with the grounded request; original positive retained in same split.'})
        assert oracle(new)==[]
        out.append(new)
    return out
