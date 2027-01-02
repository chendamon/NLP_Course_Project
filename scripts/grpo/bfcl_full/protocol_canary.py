"""Pre-evaluation checks using synthetic requests and the official Qwen FC handler."""
import json
import urllib.request

def assess(text,extract):
    calls=extract(text)
    malformed=('tool_call' in text.casefold() and (not calls or text.count('<tool_call>')!=len(calls)))
    malformed=malformed or any(not isinstance(c,dict) or set(c)!={'name','arguments'} or not isinstance(c['name'],str) or not isinstance(c['arguments'],dict) for c in calls)
    return {'valid_calls':len(calls) if not malformed else 0,'malformed':bool(malformed)}

def run(model,port):
    from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler
    handler=object.__new__(QwenFCHandler)
    cases=[('sensor_read','Read the current value of sensor probe-K7.','sensor_id','string'),
           ('lookup_batch','Look up batch 317.','batch_id','integer'),
           ('device_status','Check whether device device-R4 is online.','device_id','string')]
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}));rows=[]
    for name,question,arg,kind in cases:
        tool={'name':name,'description':'Retrieve the requested record from the service.','parameters':{'type':'dict','properties':{arg:{'type':kind}},'required':[arg]}}
        prompt=handler._format_prompt([{'role':'user','content':question}],[tool])
        body=json.dumps({'model':model,'prompt':prompt,'max_tokens':4096,'temperature':.001,'top_p':.95,'top_k':20,'seed':42}).encode()
        req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/completions',data=body,headers={'Content-Type':'application/json'})
        with opener.open(req,timeout=180) as f:response=json.load(f)
        text=response['choices'][0]['text']
        rows.append({'case':name,'output':text,**assess(text,handler._extract_tool_calls)})
    return {'status':'passed' if any(r['valid_calls'] for r in rows) and not any(r['malformed'] for r in rows) else 'blocked',
            'scope':'Synthetic protocol check only; not BFCL task data or scoring. Semantic argument correctness is not gated.','cases':rows}
