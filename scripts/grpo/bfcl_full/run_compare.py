#!/usr/bin/env python3
"""BFCL v4 comparison with one replica per selected GPU.

Default action is a read-only plan. --run requires all preflight dependencies.
"""
import argparse
import concurrent.futures
import csv
import contextlib
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / "gorilla/berkeley-function-call-leaderboard"
PYTHON = os.path.join(os.environ.get("BFCL_BIN", os.path.dirname(sys.executable)), "python")
BFCL = os.path.join(os.environ.get("BFCL_BIN", os.path.dirname(sys.executable)), "bfcl")
VLLM = os.path.join(os.environ.get("BFCL_BIN", os.path.dirname(sys.executable)), "vllm")
BASE = os.environ.get("GRPO_BASE_MODEL", "Qwen/Qwen3-1.7B")
RL = str(Path(__file__).resolve().parents[1] / "rl_models/qwen3_1_7b_grpo_step100")
STOP = threading.Event()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def allocate(jobs, count=4):
    bins = [[] for _ in range(count)]
    weights = [0]*count
    for job in sorted(jobs, key=lambda j: (-j['weight'], j['category'])):
        i = min(range(count), key=lambda k: (weights[k], k))
        bins[i].append(job)
        weights[i] += job['weight']
    return bins


def evaluation_work(base_model,rl_model,gpus,bins,identical=False):
    if identical:
        return [('base',base_model,i,(gpus['base']+gpus['rl'])[i],batch) for i,batch in enumerate(bins)]
    return [(label,model,i,gpus[label][i],batch) for label,model in [('base',base_model),('rl',rl_model)] for i,batch in enumerate(bins)]


def base_env():
    env = dict(os.environ)
    env['PATH'] = str(Path(PYTHON).parent) + os.pathsep + env.get('PATH', '')
    # Local inference never goes through a proxy; web requests may retain proxies.
    for name in ['NO_PROXY', 'no_proxy']:
        env[name] = ','.join(filter(None, [env.get(name, ''), 'localhost', '127.0.0.1']))
    for name in ['REMOTE_OPENAI_BASE_URL','REMOTE_OPENAI_API_KEY','REMOTE_OPENAI_TOKENIZER_PATH']:
        env.pop(name, None)
    env.update(PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_DEVICE_ORDER='PCI_BUS_ID')
    return env


def gpu_probe_env(gpus):
    # Match worker selection instead of inheriting a training terminal's mask.
    env=base_env()
    env['CUDA_VISIBLE_DEVICES']=','.join(str(gpu) for gpu in gpus)
    return env


def stop_process(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass


def run_logged(cmd, env, log, timeout):
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, 'a') as f:
        f.write('\nSTART '+datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n');f.flush()
        proc = subprocess.Popen(cmd, env=env, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        started = time.monotonic()
        try:
            while proc.poll() is None:
                if STOP.wait(1):
                    raise RuntimeError('Interrupted')
                if time.monotonic()-started > timeout:
                    raise TimeoutError(f'Command timed out; see {log}')
            if proc.returncode:
                raise RuntimeError(f'Command exited {proc.returncode}; see {log}')
        finally:
            stop_process(proc)


def coverage(root, job):
    entries=[]
    for f in (root/'result'/job['registry'].replace('/','_')).rglob('*_result.json'):
        for line in f.read_text().splitlines():
            if line.strip(): entries.append(json.loads(line))
    expected=set(job['ids']);actual=[e['id'] for e in entries]
    unique=set(actual)
    return {'complete': unique==expected and len(actual)==len(unique),
            'expected':len(expected),'actual':len(actual),
            'missing_ids':sorted(expected-unique),'unexpected_ids':sorted(unique-expected),
            'duplicate_count':len(actual)-len(unique),
            'inference_error_count':sum('traceback' in e or str(e.get('result','')).startswith('Error during inference:') for e in entries)}


def worker(label, model, index, gpu, jobs, args):
    slot = index + (0 if label=='base' else len(args.base_gpus.split(',')))
    port=args.port_base+slot
    model_root=args.output/label
    worker_root=model_root/'workers'/str(index)
    worker_root.mkdir(parents=True,exist_ok=True)
    env=base_env()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu),LOCAL_SERVER_ENDPOINT='127.0.0.1',LOCAL_SERVER_PORT=str(port))
    # Model weights and tokenizers are local; these tasks need no external tools.
    env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    server=None
    server_log=None
    statuses=[]
    try:
        pending=[]
        for job in jobs:
            root=model_root/'jobs'/job['category']
            check=coverage(root,job)
            if check['complete']:
                statuses.append({'category':job['category'],'status':'reused','coverage':check})
            else:
                pending.append(job)
        if not pending:
            return statuses
        server_log=open(worker_root/'server.log','a')
        server_cmd=[VLLM,'serve',model,'--host','127.0.0.1','--port',str(port),
                    '--dtype','bfloat16','--tensor-parallel-size','1',
                    '--gpu-memory-utilization',str(args.gpu_memory), '--seed','42',
                    '--generation-config','vllm','--override-generation-config',
                    json.dumps({'temperature':0.001,'top_p':0.95,'top_k':20})]
        server=subprocess.Popen(server_cmd,env=env,cwd=REPO,stdout=server_log,stderr=subprocess.STDOUT,start_new_session=True)
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        start=time.monotonic()
        while True:
            if STOP.is_set():raise RuntimeError('Interrupted during server startup')
            if server.poll() is not None:raise RuntimeError(f'{label} GPU {gpu}: server failed; see {worker_root}/server.log')
            if time.monotonic()-start>900:raise TimeoutError('vLLM startup exceeded 15 minutes')
            try:
                with opener.open(f'http://127.0.0.1:{port}/v1/models',timeout=2) as response:
                    payload=json.load(response)
                if model not in [m['id'] for m in payload['data']]:
                    raise RuntimeError(f'Port {port} belongs to a different model')
                break
            except (OSError,TimeoutError):
                time.sleep(2)
        if args.protocol_canary:
            from protocol_canary import run as check_protocol
            check=check_protocol(model,port)
            save(worker_root/'protocol_canary.json',check)
            if check['status']!='passed':raise RuntimeError(f'Protocol canary blocked evaluation: {worker_root}/protocol_canary.json')
            args._canary_barrier.wait(timeout=1200)
        for job in pending:
            root=model_root/'jobs'/job['category']
            root.mkdir(parents=True,exist_ok=True)
            env['BFCL_PROJECT_ROOT']=str(root)
            threads=args.threads
            cmd=[BFCL,'generate','--model',job['registry'],'--local-model-path',model,
                 '--backend','vllm','--skip-server-setup','--num-threads',str(threads),
                 '--temperature','0.001','--test-category',job['category'],'--include-input-log']
            save(root/'status.json',{'status':'running','gpu':gpu,'category':job['category']})
            started=time.monotonic()
            run_logged(cmd,env,root/'generate.log',args.job_timeout_hours*3600)
            check=coverage(root,job)
            state={'category':job['category'],'status':'complete' if check['complete'] else 'incomplete',
                   'elapsed_seconds':time.monotonic()-started,'gpu':gpu,'coverage':check}
            save(root/'status.json',state)
            if not check['complete']:raise RuntimeError(f'Incomplete IDs in {root}; no subset score will be reported')
            statuses.append(state)
            print(f'{label} GPU {gpu}: {job["category"]} complete ({check["actual"]} records)',flush=True)
        return statuses
    except Exception as exc:
        barrier=getattr(args,'_canary_barrier',None)
        if barrier is not None:barrier.abort()
        save(worker_root/'failure.json',{'error':str(exc)})
        raise
    finally:
        stop_process(server)
        if server_log:server_log.close()


def combine_and_evaluate(label,jobs,args):
    model_root=args.output/label
    final=model_root/'aggregate'
    final.mkdir(parents=True,exist_ok=True)
    for job in jobs:
        root=model_root/'jobs'/job['category']
        if not coverage(root,job)['complete']:raise RuntimeError('Refusing incomplete aggregation')
        for f in (root/'result').rglob('*'):
            if f.is_file():
                dst=final/'result'/f.relative_to(root/'result')
                dst.parent.mkdir(parents=True,exist_ok=True)
                if dst.exists() and digest(dst)!=digest(f):
                    raise RuntimeError(f'Aggregate collision: {dst}. Use a fresh run directory.')
                if not dst.exists():shutil.copy2(f,dst)
    env=base_env();env['BFCL_PROJECT_ROOT']=str(final)
    groups={}
    for job in jobs:groups.setdefault(job['registry'],[]).append(job['category'])
    for registry,categories in groups.items():
        run_logged([BFCL,'evaluate','--model',registry,'--test-category',','.join(categories)],env,
                   final/('evaluate_fc.log' if registry.endswith('-FC') else 'evaluate_format.log'),args.job_timeout_hours*3600)
    summary=[]
    for f in (final/'score').rglob('*_score.json'):
        with open(f) as stream:
            first=next((s for s in stream if s.strip()),None)
        if first:summary.append({'file':str(f.relative_to(final)),**json.loads(first)})
    for job in jobs:
        matches=[s for s in summary if Path(s['file']).name==f"BFCL_v4_{job['category']}_score.json"
                 and job['registry'].replace('/','_') in Path(s['file']).parts]
        if len(matches)!=1 or matches[0].get('total_count')!=job['scored_entries']:
            raise RuntimeError(f"Official score coverage mismatch: {label}/{job['category']}")
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scope', choices=['six','four-groups'], default='six')
    p.add_argument('--output',type=Path,default=HERE.parent / "bfcl_runs/six_category_comparison_v1")
    p.add_argument('--base-model',default=BASE)
    p.add_argument('--rl-model',default=RL)
    p.add_argument('--base-gpus',default='0,1,2,3')
    p.add_argument('--rl-gpus',default='4,5,6,7')
    p.add_argument('--port-base',type=int,default=18000)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--protocol-canary',action='store_true',help='Require synthetic official-handler protocol checks before any scored task')
    p.add_argument('--reuse-identical',action='store_true',help='If both model paths are equal, evaluate once using all selected GPUs')
    p.add_argument('--timing-reference',type=Path,help='Prior complete run; scheduling only, no scoring changes')
    p.add_argument('--gpu-memory',type=float,default=.8)
    p.add_argument('--job-timeout-hours',type=float,default=6)
    p.add_argument('--preflight',action='store_true',help='Check local prerequisites, no GPU inference/search calls.')
    p.add_argument('--check-gpus',action='store_true',help='Check local prerequisites plus GPU memory/ports, without starting inference.')
    p.add_argument('--run',action='store_true',help='Launch evaluation on the selected GPUs.')
    args=p.parse_args()
    args.output=args.output.expanduser().resolve()
    args.base_model=str(Path(args.base_model).expanduser().resolve())
    args.rl_model=str(Path(args.rl_model).expanduser().resolve())
    gpus={k:[int(n) for n in s.split(',')] for k,s in [('base',args.base_gpus),('rl',args.rl_gpus)]}
    selected=gpus['base']+gpus['rl']
    if len(gpus['base'])!=len(gpus['rl']) or len(set(selected))!=len(selected) or any(g<0 for g in selected):
        p.error('Provide equally sized, disjoint lists of distinct nonnegative GPU indices')
    if args.threads<1 or not 0<args.gpu_memory<1:p.error('Invalid threads or GPU memory fraction')
    if args.job_timeout_hours<=0 or not 1<=args.port_base<=65536-len(selected):p.error('Invalid timeout or port range')
    jobs=json.loads(subprocess.check_output([PYTHON,str(HERE/'catalog.py'),'--scope',args.scope],env=base_env(),cwd=REPO,text=True))
    timing_files={}
    if args.timing_reference:
        prior=args.timing_reference.resolve()
        for job in jobs:
            samples=[]
            for label in ['base','rl']:
                path=prior/label/'jobs'/job['category']/'status.json'
                row=json.loads(path.read_text())
                if row.get('status')!='complete' or row.get('elapsed_seconds',0)<=0:
                    raise ValueError(f'Invalid timing reference: {path}')
                samples.append(row['elapsed_seconds']);timing_files[str(path)]=digest(path)
            job['weight']=sum(samples)/len(samples)
    identical=args.reuse_identical and args.base_model==args.rl_model
    bins=allocate(jobs,len(selected) if identical else len(gpus['base']))
    plan={'base_model':args.base_model,'rl_model':args.rl_model,'gpus':gpus,'threads':args.threads,
          'protocol_canary':args.protocol_canary,'identical_models_reused':identical,
          'temperature':.001,'top_p':.95,'top_k':20,'seed':42,'gpu_memory':args.gpu_memory,
          'bfcl_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
          'categories':[j['category'] for j in jobs],
          'scoring_entries_per_model':sum(j['scored_entries'] for j in jobs),
          'generation_entries_per_model':sum(j['entries'] for j in jobs),
          'assignments':[[j['category'] for j in b] for b in bins],
          'note':'Six complete single-turn categories, FC handler for both models. Subset comparison only; not a full BFCL V4 leaderboard score.'}
    if timing_files:plan['scheduling_timing_reference_sha256']=timing_files
    if args.scope == 'four-groups':
        plan['note']='Sixteen complete categories: Non-live, Live, Multi-turn, Irrelevance Detection. Official FC handler and execution checker; not full BFCL V4 Overall.'
    print(json.dumps(plan,indent=2),flush=True)
    if not (args.preflight or args.check_gpus or args.run):return
    # This script is intentionally launched with bfcl's Python.
    problems=[]
    from transformers import AutoTokenizer
    tokenizers=[]
    for model in [args.base_model,args.rl_model]:
        mp=Path(model)
        if not mp.is_dir() or not (list(mp.glob('*.safetensors')) or list(mp.glob('pytorch_model*.bin'))):
            problems.append(f'Missing exported model weights: {model}')
            continue
        try:tokenizers.append(AutoTokenizer.from_pretrained(model,local_files_only=True))
        except Exception as exc:problems.append(f'Tokenizer cannot load: {model}: {type(exc).__name__}')
    if len(tokenizers)==2 and tokenizers[0].get_vocab()!=tokenizers[1].get_vocab():
        problems.append('Tokenizer vocabularies differ; inspect before comparing')
    if args.run or args.check_gpus:
        try:
            probe_env=gpu_probe_env(selected)
            print('GPU probe CUDA_VISIBLE_DEVICES='+probe_env['CUDA_VISIBLE_DEVICES']+' (overrides inherited terminal mask)',flush=True)
            available=json.loads(subprocess.check_output([PYTHON,'-c','import torch,json; print(json.dumps({"count":torch.cuda.device_count(),"memory":[torch.cuda.mem_get_info(i) for i in range(torch.cuda.device_count())]}))'],env=probe_env,text=True,timeout=120))
            if available['count']!=len(selected):
                problems.append(f"Requested GPUs {selected}, but CUDA sees {available['count']} devices. Check GPU indices, driver or container device access; this is not a VRAM capacity diagnosis.")
            else:
                # CUDA remaps the selected devices to consecutive logical indices.
                for logical,gpu in enumerate(selected):
                    free,total=available['memory'][logical]
                    required=total*args.gpu_memory+1024**3
                    print(f'GPU {gpu}: free={free/1024**3:.2f} GiB, total={total/1024**3:.2f} GiB, required={required/1024**3:.2f} GiB',flush=True)
                    if free<required:
                        problems.append(f'GPU {gpu}: insufficient free VRAM ({free/1024**3:.2f} GiB available, {required/1024**3:.2f} GiB required)')
            for port in range(args.port_base,args.port_base+len(selected)):
                with socket.socket() as s:s.bind(('127.0.0.1',port))
        except Exception as exc:problems.append('GPU/port check failed: '+str(exc))
    if problems:
        print('\nPreflight blocked:\n- '+'\n- '.join(problems),flush=True)
        return 2
    print('Preflight passed. Selected categories need neither SerpAPI nor a memory embedding model.',flush=True)
    if not args.run:return 0
    args.output.mkdir(parents=True,exist_ok=True)
    with open(args.output/'run.lock','w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Resume requires exactly the same plan, code and model files.
        plan['script_sha256']=digest(Path(__file__))
        plan['catalog_sha256']=digest(HERE/'catalog.py')
        plan['model_files']={label:{f.name:{'size':f.stat().st_size,'mtime_ns':f.stat().st_mtime_ns} for f in sorted(Path(model).iterdir()) if f.is_file()} for label,model in [('base',args.base_model),('rl',args.rl_model)]}
        plan_path=args.output/'plan.json'
        if plan_path.exists() and json.loads(plan_path.read_text())!=plan:raise RuntimeError('Plan/model changed: choose a new --output directory')
        save(plan_path,plan);save(args.output/'catalog.json',jobs)
        save(args.output/'status.json',{'status':'running','started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
        with open(args.output/'environment.txt','w') as f:subprocess.run([PYTHON,'-m','pip','freeze'],stdout=f,check=True)
        def request_stop(*_):
            STOP.set()
            barrier=getattr(args,'_canary_barrier',None)
            if barrier is not None:barrier.abort()
        for signum in [signal.SIGINT,signal.SIGTERM]:signal.signal(signum,request_stop)
        completed=[]
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(selected)) as pool:
                work=evaluation_work(args.base_model,args.rl_model,gpus,bins,identical)
                active=sum(any(not coverage(args.output/label/'jobs'/j['category'],j)['complete'] for j in batch) for label,model,i,gpu,batch in work)
                args._canary_barrier=threading.Barrier(active) if args.protocol_canary and active else None
                futures=[pool.submit(worker,*item,args) for item in work]
                for future in concurrent.futures.as_completed(futures):
                    try:completed.extend(future.result())
                    except Exception:STOP.set();raise
            if identical:
                summaries={'base':combine_and_evaluate('base',jobs,args)}
                for folder in ['jobs','aggregate']:
                    shutil.copytree(args.output/'base'/folder,args.output/'rl'/folder,dirs_exist_ok=True)
                summaries['rl']=summaries['base']
                save(args.output/'identical_model_alias.json',{'rl':'base','reason':'Best and final point to the same validated model; generated and scored once.'})
            else:
                summaries={label:combine_and_evaluate(label,jobs,args) for label in ['base','rl']}
            save(args.output/'comparison.json',{'scope':plan['note'],'scores':summaries})
            with open(args.output/'comparison.csv','w',newline='') as f:
                writer=csv.writer(f)
                writer.writerow(['category','samples','base_accuracy_pct','rl_accuracy_pct','rl_minus_base_pp'])
                for job in jobs:
                    scores={label:next(s for s in rows if Path(s['file']).name==f"BFCL_v4_{job['category']}_score.json")['accuracy'] for label,rows in summaries.items()}
                    writer.writerow([job['category'],job['scored_entries'],scores['base']*100,scores['rl']*100,(scores['rl']-scores['base'])*100])
            save(args.output/'status.json',{'status':'complete','finished_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'jobs':completed})
        except BaseException as exc:
            STOP.set();save(args.output/'status.json',{'status':'failed_or_interrupted','error':str(exc),'completed_jobs':completed});raise
    return 0


if __name__=='__main__':
    sys.exit(main())
