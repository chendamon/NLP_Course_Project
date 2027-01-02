#!/usr/bin/env python3
"""Launch detached step50/step60 BFCL evaluation, then audit and compare baselines."""
import argparse,csv,datetime,hashlib,json,os,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT/'bfcl_runs/multiturn_v1_step50_vs_step60_four_groups_v1'
PRIOR=ROOT/'bfcl_runs/single_v3_step60_four_groups_v1'
REPO=ROOT/'gorilla/berkeley-function-call-leaderboard'
PYTHON=os.path.join(os.environ.get("BFCL_BIN", os.path.dirname(sys.executable)), "python")

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def audit_prior():
    prior=json.loads((PRIOR/'provenance.json').read_text());mismatches=[]
    for group in ['bfcl_code_sha256','data_sha256']:
        for relative,expected in prior[group].items():
            f=REPO/relative
            if not f.exists() or digest(f)!=expected:mismatches.append(relative)
    if mismatches:raise RuntimeError('Historical BFCL code/data mismatch: '+str(mismatches[:10]))
    return {'matching_code_files':len(prior['bfcl_code_sha256']),'matching_data_files':len(prior['data_sha256']),'reference':str(PRIOR),'all_match':True}
def command():
    return [PYTHON,str(HERE/'run_compare.py'),'--scope','four-groups','--base-model',str(ROOT/'rl_models/qwen3_1_7b_multiturn_v1_step50'),
        '--rl-model',str(ROOT/'rl_models/qwen3_1_7b_multiturn_v1_step60'),'--output',str(OUT),'--base-gpus','0,1,2,3','--rl-gpus','4,5,6,7',
        '--port-base','18800','--threads','16','--gpu-memory','0.8','--timing-reference',str(PRIOR),'--run']
def report():
    subprocess.run([PYTHON,str(HERE/'report_four_groups.py'),str(OUT),'--base-name','multiturn_v1 step50','--rl-name','multiturn_v1 step60'],check=True)
    old=json.loads((PRIOR/'analysis.json').read_text())['models'];new=json.loads((OUT/'analysis.json').read_text())['models']
    models={'original':old['base'],'single_v3_step60':old['rl'],'multiturn_v1_step50':new['base'],'multiturn_v1_step60':new['rl']}
    lines=['# BFCL v4 同口径对照','','原始模型与 single_v3 为已完成的历史评测；BFCL 源码和数据哈希已核对一致。本次并发从 4 提升到 16，任务按历史耗时重新分配；并发推理仍可能有数值差异。','',
           '| 分组 | 原始模型 | single_v3 step60 | multiturn_v1 step50 | multiturn_v1 step60 |','|---|---:|---:|---:|---:|']
    rows=[]
    for group in models['original']['groups_pct']:
        values={name:m['groups_pct'][group] for name,m in models.items()}
        rows.append({'group':group,**values});lines.append('| '+group+' | '+' | '.join(f'{v:.2f}%' for v in values.values())+' |')
    lines += ['','分组汇总和原六子集加权口径沿用既有 report_four_groups.py；不报告 BFCL 全量 Overall。失败、推理异常均保留在分母。']
    (OUT/'historical_comparison.md').write_text('\n'.join(lines)+'\n')
    with (OUT/'historical_comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(OUT/'historical_comparison.json',{'groups':rows,'model_labels':{'base':'multiturn_v1 step50','rl':'multiturn_v1 step60'},'prior':str(PRIOR)})
def worker():
    write(OUT/'orchestrator_status.json',{'status':'running','pid':os.getpid(),'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
    with (OUT/'gpu_metrics.csv').open('a') as metrics:
        monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw','--format=csv,noheader,nounits','--loop=30'],stdout=metrics,stderr=subprocess.STDOUT)
        try:
            subprocess.run(command(),check=True)
            audit_prior();report()
            write(OUT/'orchestrator_status.json',{'status':'complete','finished_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
        except BaseException as exc:
            write(OUT/'orchestrator_status.json',{'status':'failed','error':str(exc)});raise
        finally:
            monitor.terminate();monitor.wait(timeout=15)
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--worker',action='store_true');a=p.parse_args()
    if a.worker:worker();return
    audit=audit_prior();print(json.dumps(audit))
    if not a.run:
        subprocess.run(command()[:-1]+['--preflight'],check=True);return
    if OUT.exists():raise FileExistsError('Fresh output required: '+str(OUT))
    OUT.mkdir(parents=True)
    write(OUT/'protocol_audit.json',audit)
    write(OUT/'model_labels.json',{'base':'multiturn_v1 step50 (validation-selected)','rl':'multiturn_v1 step60 (final)','historical_reference':str(PRIOR)})
    with (OUT/'launcher.log').open('a') as log:
        proc=subprocess.Popen([PYTHON,str(Path(__file__).resolve()),'--worker'],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    write(OUT/'launcher_pid.json',{'pid':proc.pid,'command':command()});print('Started detached evaluation PID',proc.pid,'output',OUT)
if __name__=='__main__':main()
