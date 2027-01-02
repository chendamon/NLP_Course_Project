#!/usr/bin/env python3
"""SFT and window-based GRPO with real tool execution and synchronous data parallel updates.
Uses verl's GRPO advantage and KL implementations; does not flatten rewritten histories.
"""
import argparse
import contextlib
from datetime import datetime,timezone,timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time
import uuid
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM,AutoTokenizer
from core import (ROOT,SRC,HFSampler,collect_episode,collect_retention,load_single_reward,
                  grpo_advantages,window_objective,token_logprobs,sft_indices,task_for_group,render)
from sft_dataset import DecisionSFTDataset

STOP=False

def stop_handler(*_):
    global STOP
    STOP=True


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def append_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:f.write(json.dumps(value,ensure_ascii=False)+'\n');f.flush()


def read_jsonl(path):return [json.loads(line) for line in Path(path).open() if line.strip()]


def seed_all(seed):
    random.seed(seed);np.random.seed(seed%(2**32));torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)


def gather_objects(obj,world):
    if world==1:return [obj]
    result=[None]*world;dist.all_gather_object(result,obj);return result


def any_stop(device,world):
    t=torch.tensor(int(STOP),device=device)
    if world>1:dist.all_reduce(t,op=dist.ReduceOp.MAX)
    return bool(t.item())


def sync_grads(model,world):
    # Variable episode/window counts across ranks prohibit per-window DDP collectives.
    # Exactly one ordered reduction per parameter after local accumulation.
    for p in model.parameters():
        if not p.requires_grad:continue
        if p.grad is None:p.grad=torch.zeros_like(p)
        if world>1:dist.all_reduce(p.grad);p.grad.div_(world)


def rng_state():
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state()}


def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch']);torch.cuda.set_rng_state(state['cuda'])


def save_checkpoint(model,tokenizer,optimizer,cfg,step,rank,world,best):
    output=Path(cfg['output']);final=output/'checkpoints'/f'step_{step:06d}'
    states=gather_objects(rng_state(),world)
    if rank==0:
        if not final.exists():
            tmp=final.with_name(final.name+'.tmp-'+uuid.uuid4().hex);(tmp/'hf').mkdir(parents=True)
            # Keep full precision master weights for exact optimizer continuation.
            model.save_pretrained(tmp/'hf',safe_serialization=True,max_shard_size='2GB')
            tokenizer.save_pretrained(tmp/'hf')
            torch.save({'optimizer':optimizer.state_dict(),'rng_states':states,'step':step,'world_size':world,
                        'fingerprint':cfg['fingerprint'],'best_validation':best,'reference_model':cfg.get('reference_model')},tmp/'trainer.pt')
            atomic_json(tmp/'complete.json',{'step':step,'stage':cfg['stage'],'fingerprint':cfg['fingerprint'],'utc':datetime.now(timezone.utc).isoformat()})
            tmp.rename(final)
        atomic_json(output/'latest.json',{'step':step,'checkpoint':str(final),'hf_model':str(final/'hf')})
        print(f'Checkpoint committed: {final}',flush=True)
    if world>1:dist.barrier()
    return final


def update_status(cfg,step,state,**extra):
    atomic_json(Path(cfg['output'])/'status.json',{'stage':cfg['stage'],'status':state,'completed_steps':step,
        'utc':datetime.now(timezone.utc).isoformat(),**extra})


def evaluation_tasks(multi,single,per_mode):
    chosen=[]
    for mode in ['lookup','supplied','clarify','tool_restore','repair','long_context']:
        for row in sorted((s for s in multi if s['mode']==mode),key=lambda s:s['id'])[:per_mode]:chosen.append(('multi',row))
    ordered=sorted(single,key=lambda r:r['extra_info']['index'])
    positives=[r for r in ordered if json.loads(r['reward_model']['ground_truth'])['action']=='call']
    negatives=[r for r in ordered if json.loads(r['reward_model']['ground_truth'])['action']=='no_call']
    chosen += [('retention',r) for r in positives[:per_mode]+negatives[:per_mode]]
    return chosen


def run_task(kind,row,tok,sampler,reward_fn,cfg,greedy=False):
    if kind=='retention':return collect_retention(row,tok,sampler,reward_fn,greedy)
    return collect_episode(row,tok,sampler,greedy,cfg['episode_steps'],cfg['turn_steps'],lambda:STOP)


def validate_rl(model,tok,sampler,reward_fn,dev_multi,dev_single,cfg,step,rank,world):
    saved=rng_state();local=[];model.eval()
    try:
        tasks=evaluation_tasks(dev_multi,dev_single,cfg['val_per_mode'])
        for i in range(rank,len(tasks),world):
            if STOP:break
            kind,row=tasks[i];seed_all(cfg['seed']+700000+i)
            result=run_task(kind,row,tok,sampler,reward_fn,cfg,True)
            # Keep the real trace and token windows for diagnosis, separately per rank.
            append_json(Path(cfg['output'])/'validation'/f'step_{step:06d}_rank{rank}.jsonl',result)
            local.append({k:result[k] for k in ['task_id','kind','mode','reward','success','failure','steps','compactions']})
    finally:restore_rng(saved)
    rows=[r for part in gather_objects(local,world) for r in part]
    if any_stop(sampler.device,world):return None
    assert len(rows)==len(tasks)
    m=[r for r in rows if r['kind']=='multi'];s=[r for r in rows if r['kind']=='retention']
    mean=lambda rs,key:sum(float(r[key]) for r in rs)/len(rs) if rs else 0.0
    metrics={'step':step,'multi_success':mean(m,'success'),'multi_reward':mean(m,'reward'),
             'retention_exact':mean(s,'success'),'retention_reward':mean(s,'reward'),
             'selection_score':.75*mean(m,'success')+.25*mean(s,'success'),
             'mode_success':{mode:mean([r for r in m if r['mode']==mode],'success') for mode in sorted({r['mode'] for r in m})},
             'failure_counts':{k:sum(r['failure']==k for r in rows) for k in sorted({r['failure'] for r in rows if r['failure']})},
             'tasks':len(rows),'mean_steps':mean(rows,'steps'),'full_horizon':not cfg['smoke']}
    if rank==0:append_json(Path(cfg['output'])/'validation_metrics.jsonl',metrics);print('VALIDATION '+json.dumps(metrics),flush=True)
    return metrics


def validate_sft(model,tok,dataset,cfg,step,rank,world,device):
    model.eval();selected=[]
    for mode in ['lookup','supplied','clarify','tool_restore','repair','long_context']:
        selected += [i for i,r in enumerate(dataset.rows) if r['mode']==mode][:cfg['val_per_mode']]
    selected += [i for i,r in enumerate(dataset.rows) if r['kind']=='retention'][:2*cfg['val_per_mode']]
    loss_sum=0.0;tokens=0
    with torch.no_grad():
        for i in selected[rank::world]:
            if STOP:break
            r=dataset.rows[i];a=tok.encode(render(tok,r['prompt_messages']),add_special_tokens=False);b=tok.encode(r['response']+tok.eos_token,add_special_tokens=False)
            loss_sum-=float(token_logprobs(model,a,b,device).sum());tokens+=len(b)
    values=torch.tensor([loss_sum,tokens],device=device,dtype=torch.float64)
    if world>1:dist.all_reduce(values)
    if any_stop(device,world):return None
    metrics={'step':step,'assistant_nll':float(values[0]/values[1]),'assistant_tokens':int(values[1]),'windows':len(selected)}
    if rank==0:append_json(Path(cfg['output'])/'validation_metrics.jsonl',metrics);print('VALIDATION '+json.dumps(metrics),flush=True)
    return metrics


def summarize_training(results,world):
    brief=[{k:r[k] for k in ['kind','reward','success','steps','failure']}|{'tokens':sum(len(w['response_ids']) for w in r['windows'])} for r in results]
    rows=[r for part in gather_objects(brief,world) for r in part]
    return {'episodes':len(rows),'reward_mean':float(np.mean([r['reward'] for r in rows])),
            'success_rate':float(np.mean([r['success'] for r in rows])),
            'assistant_tokens':sum(r['tokens'] for r in rows),'mean_steps':float(np.mean([r['steps'] for r in rows]))}


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);args=p.parse_args();cfg=json.loads(args.config.read_text())
    rank=int(os.environ.get('RANK',0));local_rank=int(os.environ.get('LOCAL_RANK',0));world=int(os.environ.get('WORLD_SIZE',1))
    torch.cuda.set_device(local_rank);device=torch.device('cuda',local_rank)
    if world>1:dist.init_process_group('nccl',timeout=timedelta(minutes=60))
    signal.signal(signal.SIGTERM,stop_handler);signal.signal(signal.SIGINT,stop_handler)
    seed_all(cfg['seed']+rank);torch.backends.cuda.matmul.allow_tf32=False
    output=Path(cfg['output']);output.mkdir(parents=True,exist_ok=True)
    resume=Path(cfg['resume_checkpoint']) if cfg.get('resume_checkpoint') else None
    actor_path=str(resume/'hf') if resume else cfg['model']
    tok=AutoTokenizer.from_pretrained(actor_path,local_files_only=True)
    actor=AutoModelForCausalLM.from_pretrained(actor_path,torch_dtype=torch.float32,attn_implementation='sdpa',local_files_only=True).to(device)
    if actor.config.model_type!='qwen3' or actor.config.attention_dropout!=0:raise ValueError('This exact-context implementation requires Qwen3 with dropout=0')
    actor.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    actor.config.use_cache=False
    optimizer=torch.optim.AdamW(actor.parameters(),lr=cfg['lr'],weight_decay=0,foreach=False)
    step=0;best=None;resume_rng=None
    if resume:
        state=torch.load(resume/'trainer.pt',map_location='cpu',weights_only=False)
        if state['world_size']!=world or state['fingerprint']!=cfg['fingerprint']:raise ValueError('Resume configuration/data/code/world size mismatch')
        optimizer.load_state_dict(state['optimizer']);step=state['step'];best=state['best_validation']
        resume_rng=state['rng_states'][rank];del state
    ref=None;reward_fn=None;dataset=None
    data=Path(cfg['data'])
    if cfg['stage']=='rl':
        ref=AutoModelForCausalLM.from_pretrained(cfg['reference_model'],torch_dtype=torch.float32,attn_implementation='sdpa',local_files_only=True).to(device).eval()
        ref.requires_grad_(False)
        sampler=HFSampler(actor,tok,device,cfg['max_new_tokens']);reward_fn=load_single_reward()
        train_multi=read_jsonl(data/'scenarios/train.jsonl');dev_multi=read_jsonl(data/'scenarios/dev.jsonl')
        train_single=pq.read_table(data/'retention/train.parquet').to_pylist();dev_single=pq.read_table(data/'retention/dev.parquet').to_pylist()
        validate=lambda n:validate_rl(actor,tok,sampler,reward_fn,dev_multi,dev_single,cfg,n,rank,world)
    else:
        dataset=DecisionSFTDataset(str(data/'sft/train.parquet'),tok,{'max_length':14336,'retention_repeat':cfg['retention_repeat']})
        dev=DecisionSFTDataset(str(data/'sft/dev.parquet'),tok,{'max_length':14336})
        validate=lambda n:validate_sft(actor,tok,dev,cfg,n,rank,world,device)
    if resume_rng is not None:restore_rng(resume_rng)
    if rank==0:update_status(cfg,step,'running',world_size=world)
    if cfg['val_before_train'] and not resume:validate(step)
    if any_stop(device,world):
        if rank==0:update_status(cfg,step,'interrupted')
        return
    while step<cfg['steps']:
        if any_stop(device,world):break
        start=time.monotonic();optimizer.zero_grad(set_to_none=True)
        for g in optimizer.param_groups:g['lr']=cfg['lr']*min(1.0,(step+1)/max(1,cfg['warmup_steps']))
        diagnostics={'policy_loss':0.0,'kl':0.0,'clip_fraction':0.0,'old_recompute_max_abs':0.0}
        if cfg['stage']=='sft':
            actor.train();local_batch=cfg['batch_size']//world
            indices=sft_indices(len(dataset),step,world,rank,local_batch,cfg['seed'])
            if cfg['smoke']:
                modes=['lookup','long_context','clarify','tool_restore','repair','supplied']
                indices=[]
                for j0 in range(local_batch):
                    mode=modes[(step*world+rank+j0)%len(modes)]
                    candidates=[i for i,j in enumerate(dataset.indices) if dataset.rows[j]['mode']==mode]
                    indices.append(max(candidates,key=lambda i:dataset.rows[dataset.indices[i]]['prompt_tokens']) if mode=='long_context' else candidates[0])
            rows=[dataset.rows[dataset.indices[i]] for i in indices]
            prepared=[(tok.encode(render(tok,r['prompt_messages']),add_special_tokens=False),tok.encode(r['response']+tok.eos_token,add_special_tokens=False)) for r in rows]
            token_total=sum(len(b) for a,b in prepared)
            total=torch.tensor(token_total,dtype=torch.float64,device=device)
            if world>1:dist.all_reduce(total)
            for a,b in prepared:
                if len(a)+len(b)>14336:raise ValueError('SFT sequence exceeds configured bound')
                nll=-token_logprobs(actor,a,b,device).sum();loss=nll*world/float(total)
                diagnostics['policy_loss']+=float(loss.detach());loss.backward()
            longest=torch.tensor(max(len(a)+len(b) for a,b in prepared),device=device)
            if world>1:dist.all_reduce(longest,op=dist.ReduceOp.MAX)
            metrics={'sft_windows':cfg['batch_size'],'assistant_tokens':int(total),'max_sequence_tokens':int(longest)}
        else:
            results=[];group_ids=[]
            for g in range(cfg['groups_per_rank']):
                kind,row=task_for_group(step,rank,g,world,cfg['groups_per_rank'],train_multi,train_single,cfg['retention_ratio'],cfg['seed'])
                gid=f'{step}:{rank}:{g}'
                for k in range(cfg['rollouts']):
                    if STOP:break
                    seed_all(cfg['seed']+step*1000003+rank*10007+g*101+k)
                    r=run_task(kind,row,tok,sampler,reward_fn,cfg)
                    r.update(group_id=gid,rollout_index=k,optimizer_step=step+1)
                    results.append(r);group_ids.append(gid)
                    print(f'rollout rank={rank} step={step+1} group={g} draw={k} kind={kind} reward={r["reward"]} decisions={len(r["windows"])} failure={r["failure"]}',flush=True)
            if any_stop(device,world):break
            assert len(results)==cfg['groups_per_rank']*cfg['rollouts']
            advantages=grpo_advantages([r['reward'] for r in results],group_ids)
            for r,adv in zip(results,advantages):
                r['advantage']=adv
                append_json(output/'rollouts'/f'step_{step+1:06d}_rank{rank}.jsonl',r)
            actor.train()
            for r,adv in zip(results,advantages):
                count=sum(len(w['response_ids']) for w in r['windows'])
                for w in r['windows']:
                    if not w['response_ids']:continue
                    old=torch.tensor(w['old_logprobs'],device=device,dtype=torch.float32)
                    with torch.no_grad():reference=token_logprobs(ref,w['prompt_ids'],w['response_ids'],device)
                    current=token_logprobs(actor,w['prompt_ids'],w['response_ids'],device)
                    loss,details=window_objective(current,old,reference,adv,count,1/len(results),cfg['clip_ratio'],cfg['kl_coef'])
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite GRPO objective')
                    loss.backward()
                    for key,value in details.items():
                        diagnostics[key]=max(diagnostics[key],value) if key=='old_recompute_max_abs' else diagnostics[key]+value
            metrics=summarize_training(results,world)
            zero_groups=sum(len({r['reward'] for r in results if r['group_id']==gid})==1 for gid in set(group_ids))
            zs=torch.tensor(zero_groups,device=device)
            if world>1:dist.all_reduce(zs)
            metrics['zero_variance_group_fraction']=float(zs)/(world*cfg['groups_per_rank'])
        sync_grads(actor,world)
        norm=torch.nn.utils.clip_grad_norm_(actor.parameters(),cfg['grad_clip'])
        if not torch.isfinite(norm):raise FloatingPointError('Nonfinite gradients')
        probe=dict(actor.named_parameters())['model.norm.weight'];before=probe.detach().clone()
        optimizer.step();delta=float((probe.detach()-before).abs().max());step+=1
        probes=gather_objects(hashlib.sha256(probe.detach().cpu().numpy().tobytes()).hexdigest(),world)
        if len(set(probes))!=1:raise RuntimeError('Ranks diverged after synchronized optimizer update')
        metrics['ranks_synchronized']=True
        ds=gather_objects(diagnostics,world)
        merged={k:(max(d[k] for d in ds) if k=='old_recompute_max_abs' else sum(d[k] for d in ds)/world) for k in diagnostics}
        metrics.update(step=step,lr=optimizer.param_groups[0]['lr'],grad_norm=float(norm),norm_weight_delta=delta,
                       update_seconds=time.monotonic()-start,**merged)
        peaks=gather_objects(torch.cuda.max_memory_allocated(device)/1024**3,world);metrics['peak_allocated_gib']=max(peaks)
        if rank==0:
            append_json(output/'metrics.jsonl',metrics);print('TRAIN '+json.dumps(metrics),flush=True)
            update_status(cfg,step,'running',last_metrics=metrics)
        validation=None
        if cfg['val_every']>0 and (step%cfg['val_every']==0 or step==cfg['steps']):validation=validate(step)
        if validation is not None:
            score=-validation['assistant_nll'] if cfg['stage']=='sft' else validation['selection_score']
            if best is None or score>best['score']:
                best={'step':step,'score':score,'metrics':validation}
                cp=save_checkpoint(actor,tok,optimizer,cfg,step,rank,world,best)
                if rank==0:atomic_json(output/'best.json',{'checkpoint':str(cp),**best})
        if step==1 or step%cfg['save_every']==0 or step==cfg['steps']:
            save_checkpoint(actor,tok,optimizer,cfg,step,rank,world,best)
        if any_stop(device,world):break
    if any_stop(device,world):
        # A committed checkpoint, never partial rollouts/gradients, is the resume boundary.
        if step:save_checkpoint(actor,tok,optimizer,cfg,step,rank,world,best)
        if rank==0:update_status(cfg,step,'interrupted')
    else:
        if step:save_checkpoint(actor,tok,optimizer,cfg,step,rank,world,best)
        if rank==0:update_status(cfg,step,'complete',best_validation=best)
    if world>1:dist.destroy_process_group()


if __name__=='__main__':main()
