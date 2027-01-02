from pathlib import Path
import os,sys,subprocess,json,hashlib,shutil,datetime,time
R=Path(os.environ.get('PROJECT_ROOT', '.'))
D=R/'datasets/toolmind-sft-02'
J=R/'experiments/qwen3-lora-sft/toolmind-sft-02'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=D/'step05'
def start(step,file,cpu=False):
 print(datetime.datetime.now(),step,file,flush=True)
 env={**os.environ,'HF_HUB_OFFLINE':'1','PYTHONDONTWRITEBYTECODE':'1'}
 if cpu:env['CUDA_VISIBLE_DEVICES']=''
 subprocess.run([R/'.venv-sft/bin/python','-u',J/step/file],cwd=J/step,env=env,check=True)
for _ in range(3600):
 if (p/'complete.json').exists():break
 if 'Traceback' in (D/'build.log').read_text():raise RuntimeError('Check dataset build.log')
 time.sleep(3)
a=read(p/'audit.json')
assert a['rows']==a['distinct_ids']==a['native_template_token_match']==a['segment_match']==39046 and a['passed'] and a['truncated']==a['dropped']==0
assert a['max_length_measured']<=32768
start('step06','init06.py',True)
start('step07','launch07.py')
print('TRAINED',datetime.datetime.now(),flush=True)
