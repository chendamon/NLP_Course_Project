"""Bounded multi-turn rollout collection against an already running local server.
This is NOT an optimizer/GRPO training launcher. No server is started here.
"""
import os
import argparse
import json
from pathlib import Path
import urllib.request
from transformers import AutoTokenizer
from runtime import run_model


def main():
    p=argparse.ArgumentParser();p.add_argument('--scenarios',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--endpoint',default='http://127.0.0.1:18400/v1/completions');p.add_argument('--model',required=True)
    p.add_argument('--tokenizer',default=os.environ.get("GRPO_BASE_MODEL", "Qwen/Qwen3-1.7B"));p.add_argument('--limit',type=int,default=8);p.add_argument('--rollouts',type=int,default=4);p.add_argument('--temperature',type=float,default=1.0);p.add_argument('--server-context-limit',type=int)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Output exists; choose a fresh file')
    with urllib.request.urlopen(a.endpoint.rsplit('/',1)[0]+'/models',timeout=15) as response: catalog=json.load(response)
    model=next((m for m in catalog['data'] if m['id']==a.model),None)
    if model is None:raise ValueError('Requested model is not served by this endpoint')
    capacity=model.get('max_model_len') or a.server_context_limit
    if capacity is None:raise ValueError('Server does not advertise max_model_len; supply --server-context-limit explicitly')
    if int(capacity)<14400:raise ValueError('Server context is too small for the 12288+2048 token budget and margin; use at least14400')
    t=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True)
    scenarios=[json.loads(l) for l in a.scenarios.open() if l.strip()][:a.limit]
    def generate(req):
        body={'model':a.model,'prompt':req['prompt'],'max_tokens':req['max_tokens'],'temperature':a.temperature,'top_p':1.0,'seed':generate.seed}
        request=urllib.request.Request(a.endpoint,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=180) as response:data=json.load(response)
        return data['choices'][0]['text']
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:
        for s in scenarios:
            for k in range(a.rollouts):
                generate.seed=42+k
                ep=run_model(s,t,generate) # A fresh environment/archive per rollout.
                row={'scenario_id':s['id'],'rollout':k,'reward':ep.reward,'success':ep.success,'failure':ep.failure,
                     'steps':ep.steps,'trace':ep.trace,'assistant_decisions':ep.decisions,'archives':ep.archive.data}
                f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
                print(s['id'],k,ep.reward,ep.failure,flush=True)


if __name__=='__main__':main()
