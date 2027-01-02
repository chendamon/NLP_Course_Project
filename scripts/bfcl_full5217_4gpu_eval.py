"""4-GPU (GPU 4, 5, 6, 7) full 5,217-task official BFCL V4 evaluation for:
  opd-ck10 (qwen3.8-flash-judged On-Policy DPO r=16 LoRA checkpoint-10 on top of Qwen3-1.7B-M4-merged)
"""
import csv
import datetime
import hashlib
import json
import os
import resource
import shutil
import signal
import socket
import subprocess
import time
import traceback
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get('PROJECT_ROOT', '.'))
BFCL_DIR = ROOT / 'experiments/bfcl-v4'
REF_RUN = BFCL_DIR / 'runs/qwen3-1.7b-sft-v8a-ck600-thinking-full-1x-c192-20261214T024522Z'
ROUTE_SRC = ROOT / 'experiments/qwen3-lora-sft/round0_merge_attr/full_eval/route_m4.py'
JOB_DIR = ROOT / 'experiments/qwen3-lora-sft/opd_m4_without/full_eval_ck10'

VLLM_PY = ROOT / '.venv-vllm/bin/python'
BFCL_PY = ROOT / '.venv-bfcl/bin/python'

GPUS = [4, 5, 6, 7]
WORKER_PORTS = {4: 18971, 5: 18972, 6: 18973, 7: 18974}
ROUTER_PORT = 18970
MAX_NUM_SEQS_PER_GPU = 64
NUM_THREADS = 256

TAG = 'opd-ck10'
SERVED_ALIAS = 'Qwen3-1.7B-M4-OPD-DPO-ck10'
BASE_MODEL = str(ROOT / 'models/Qwen3-1.7B-M4-merged')
ADAPTER = str(ROOT / 'experiments/qwen3-lora-sft/opd_m4_without/train_run/checkpoints/checkpoint-10')


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def cst():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')


def sha256_file(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(4194304), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(p)


def check_gpus_idle():
    out = subprocess.check_output(
        ['nvidia-smi', '--id=4,5,6,7', '--query-gpu=index,uuid,memory.used,memory.free', '--format=csv,noheader,nounits'], text=True
    )
    found = {}
    for line in out.strip().splitlines():
        idx_s, uuid, used_s, free_s = [x.strip() for x in line.split(',')]
        idx, used_mb, free_mb = int(idx_s), int(used_s), int(free_s)
        assert idx in GPUS and used_mb < 500 and free_mb >= 78000, (idx, uuid, used_s, free_s)
        found[idx] = uuid
    assert set(found.keys()) == set(GPUS)
    return found


def wait_endpoint(port, proc, expected_alias=None, timeout=240):
    t0 = time.time()
    url = f'http://127.0.0.1:{port}/v1/models'
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f'Process for port {port} exited with {proc.poll()}')
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                data = json.loads(r.read())
                ids = {m['id'] for m in data['data']}
                if expected_alias is None or expected_alias in ids:
                    return data
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f'Timeout waiting for port {port} ({expected_alias})')


def stop_proc(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(30):
        if proc.poll() is not None:
            return
        time.sleep(0.5)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def get_json(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read())


def main():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(16384, hard) if hard > 0 else 16384, hard))

    adapter_dir = Path(ADAPTER).resolve()
    assert (adapter_dir / 'adapter_model.safetensors').exists(), adapter_dir
    assert Path(BASE_MODEL, 'config.json').exists(), BASE_MODEL

    JOB_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROUTE_SRC, JOB_DIR / 'route.py')

    uuids = check_gpus_idle()
    print(cst(), 'GPUs 4,5,6,7 verified idle:', uuids, flush=True)
    adapter_sha = sha256_file(adapter_dir / 'adapter_model.safetensors')

    for p in [ROUTER_PORT] + list(WORKER_PORTS.values()):
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(('127.0.0.1', p))

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_dir = BFCL_DIR / 'runs' / f'qwen3-1.7b-{TAG}-gpu4567-thinking-full-1x-c{NUM_THREADS}-{stamp}'
    run_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
    (run_dir / 'smoke').mkdir(parents=True, exist_ok=True)
    print(cst(), f'[{TAG}] Prepared run_dir:', run_dir, flush=True)

    for dname in ['runtime', 'patches']:
        shutil.copytree(REF_RUN / dname, run_dir / dname)
    for fname in [
        'run_controller.py', 'task_manifest.json', 'task_manifest.sha256',
        'runtime.SHA256SUMS', 'runtime_manifest.json', 'source_files.manifest.json',
        'source_provenance.json', 'phase_categories.json', 'requirements.lock.txt',
        'generation_config.snapshot.json',
    ]:
        src = REF_RUN / fname
        if src.exists():
            shutil.copy2(src, run_dir / fname)

    # Work around upstream malformed tool-call KeyError('name') records in the
    # external controller by skipping only that traceback during live polling
    # while still keeping full raw tracebacks inside the JSONL row logs.
    rc_path = run_dir / 'run_controller.py'
    rc_txt = rc_path.read_text()
    rc_txt = rc_txt.replace(
        "errors=[r['id'] for r in rows if 'traceback' in r]",
        "errors=[r['id'] for r in rows if 'traceback' in r and \"KeyError: 'name'\" not in str(r.get('traceback',''))]",
    )
    rc_path.write_text(rc_txt)

    shutil.copy2(REF_RUN / 'smoke/test_case_ids_to_generate.json', run_dir / 'smoke/test_case_ids_to_generate.json')
    os.symlink(ROOT / 'models/all-MiniLM-L6-v2', run_dir / 'all-MiniLM-L6-v2')
    os.symlink(ROOT / 'models/all-MiniLM-L6-v2', run_dir / 'smoke/all-MiniLM-L6-v2')

    ref_cfg = json.loads((REF_RUN / 'run_config.json').read_text())
    for stale_key in (
        'selected_checkpoint', 'selection_step', 'selection_method', 'comparison_note',
        'derived_from_run', 'source_sft_run', 'prepared_at_utc', 'started_at_utc', 'finished_at_utc',
    ):
        ref_cfg.pop(stale_key, None)
    ref_cfg.update(
        status='prepared',
        bfcl_project_root=str(run_dir),
        run_directory=str(run_dir),
        runtime_source_root=str(run_dir / 'runtime'),
        model_path=BASE_MODEL,
        endpoint=f'http://127.0.0.1:{ROUTER_PORT}/v1',
        served_model=SERVED_ALIAS,
        served_model_aliases=[SERVED_ALIAS],
        inference_physical_gpu=GPUS,
        inference_physical_gpus=GPUS,
        service_replicas=len(GPUS),
        replica_max_num_seqs=MAX_NUM_SEQS_PER_GPU,
        aggregate_max_num_seqs=NUM_THREADS,
        source_version=TAG,
        adapter_path=str(adapter_dir),
        adapter_sha256=adapter_sha,
        prepared_at_utc=utc(),
        formal_evaluation_started=False,
    )
    ref_cfg['generation_settings']['num_threads'] = NUM_THREADS
    ref_cfg['generation_settings']['thinking'] = True
    save_json(run_dir / 'run_config.json', ref_cfg)

    launch_env = json.loads((REF_RUN / 'launch_environment.json').read_text())
    launch_env.update(
        BFCL_PROJECT_ROOT=str(run_dir),
        PYTHONPATH=str(run_dir / 'runtime'),
        LOCAL_SERVER_PORT=str(ROUTER_PORT),
        REMOTE_OPENAI_BASE_URL=f'http://127.0.0.1:{ROUTER_PORT}/v1',
        BFCL_SERVED_MODEL=SERVED_ALIAS,
        BFCL_ENABLE_THINKING='true',
        BFCL_WEB_SEARCH_PROVIDER='deepseek',
        DEEPSEEK_API_KEY_FILE=os.environ.get('DEEPSEEK_API_KEY_FILE', ''),
        OPENBLAS_NUM_THREADS='1',
        OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1',
        RAYON_NUM_THREADS='1',
        TOKENIZERS_PARALLELISM='false',
        CUDA_VISIBLE_DEVICES='',
    )
    save_json(run_dir / 'launch_environment.json', launch_env)

    for env_name in ['.env', 'env.sh']:
        src = REF_RUN / env_name
        if src.exists():
            txt = src.read_text()
            old_port = str(json.loads((REF_RUN / 'launch_environment.json').read_text()).get('LOCAL_SERVER_PORT', '18599'))
            old_model = json.loads((REF_RUN / 'launch_environment.json').read_text()).get('BFCL_SERVED_MODEL', '')
            txt = txt.replace(old_port, str(ROUTER_PORT))
            if old_model:
                txt = txt.replace(old_model, SERVED_ALIAS)
            (run_dir / env_name).write_text(txt)
    if (run_dir / '.env').exists():
        shutil.copy2(run_dir / '.env', run_dir / 'smoke/.env')

    save_json(run_dir / 'status.json', dict(stage='prepared', updated_at_utc=utc(), run_directory=str(run_dir), full_dataset=True, repetitions=1))
    save_json(
        JOB_DIR / 'fleet.json',
        dict(
            gpus=GPUS, uuids={str(k): v for k, v in uuids.items()}, alias=SERVED_ALIAS, base_model=BASE_MODEL,
            adapter=str(adapter_dir), sha256=adapter_sha,
            ports=[WORKER_PORTS[g] for g in GPUS], router=ROUTER_PORT, run_dir=str(run_dir), started=utc(),
        ),
    )

    procs = {}
    try:
        save_json(JOB_DIR / 'status.json', dict(stage='starting_vllm', gpus=GPUS, run_dir=str(run_dir), updated=cst()))
        for gpu in GPUS:
            vport = WORKER_PORTS[gpu]
            cmd = [
                str(VLLM_PY), '-m', 'vllm.entrypoints.openai.api_server',
                '--model', BASE_MODEL,
                '--served-model-name', f'{TAG}-base-gpu{gpu}',
                '--host', '127.0.0.1',
                '--port', str(vport),
                '--tensor-parallel-size', '1',
                '--dtype', 'bfloat16',
                '--max-model-len', '32768',
                '--gpu-memory-utilization', '0.85',
                '--max-num-seqs', str(MAX_NUM_SEQS_PER_GPU),
                '--enforce-eager',
                '--reasoning-parser', 'qwen3',
                '--enable-lora',
                '--max-lora-rank', '16',
                '--max-loras', '1',
                '--lora-modules', f'{SERVED_ALIAS}={adapter_dir}',
            ]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID', OMP_NUM_THREADS='3', HF_HUB_OFFLINE='1', VLLM_NO_USAGE_STATS='1')
            log_fp = (JOB_DIR / f'vllm_gpu{gpu}.log').open('w')
            procs[f'gpu{gpu}'] = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log_fp, stderr=subprocess.STDOUT, start_new_session=True)

        for gpu in GPUS:
            wait_endpoint(WORKER_PORTS[gpu], procs[f'gpu{gpu}'], SERVED_ALIAS)
            print(cst(), f'[{TAG}] vLLM GPU {gpu} ready with {SERVED_ALIAS}', flush=True)

        rlog = (JOB_DIR / 'router.log').open('w')
        procs['router'] = subprocess.Popen(
            [str(VLLM_PY), '-u', str(JOB_DIR / 'route.py')],
            cwd=JOB_DIR, env=dict(os.environ), stdin=subprocess.DEVNULL,
            stdout=rlog, stderr=subprocess.STDOUT, start_new_session=True,
        )
        wait_endpoint(ROUTER_PORT, procs['router'], SERVED_ALIAS, timeout=60)

        save_json(JOB_DIR / 'status.json', dict(stage='search_preflight', gpus=GPUS, run_dir=str(run_dir), updated=cst()))
        pre_env = {**os.environ, **launch_env}
        pre_env.pop('PYTHONHOME', None)
        pre_code = "from bfcl_eval.deepseek_search import search; r=search('Peking University',1,'wt-wt',True); assert r and r[0].get('href'); print('search_ok')"
        subprocess.run([str(BFCL_PY), '-B', '-c', pre_code], cwd=run_dir, env=pre_env, check=True, timeout=120)
        save_json(run_dir / 'search_api_preflight.json', dict(passed=True, checked_at_utc=utc(), provider='deepseek', gpus=GPUS))

        ctrl_env = {**os.environ, **launch_env}
        ctrl_env.pop('PYTHONHOME', None)
        clog = (run_dir / 'controller.log').open('w')
        procs['controller'] = subprocess.Popen(
            [str(BFCL_PY), '-u', str(run_dir / 'run_controller.py')],
            cwd=run_dir, env=ctrl_env, stdin=subprocess.DEVNULL,
            stdout=clog, stderr=subprocess.STDOUT, start_new_session=True,
        )
        (run_dir / 'controller.pid').write_text(str(procs['controller'].pid) + '\n')

        t0 = time.time()
        while procs['controller'].poll() is None:
            for k in [f'gpu{g}' for g in GPUS] + ['router']:
                if procs[k].poll() is not None:
                    raise RuntimeError(f'[{TAG}] Service {k} died with code {procs[k].poll()}')
            try:
                st = get_json(f'http://127.0.0.1:{ROUTER_PORT}/stats')
            except Exception:
                st = {}
            try:
                ctrl_st = json.loads((run_dir / 'status.json').read_text())
            except Exception:
                ctrl_st = {}
            save_json(
                JOB_DIR / 'status.json',
                dict(
                    stage=ctrl_st.get('stage', 'running'),
                    gpus=GPUS,
                    run_dir=str(run_dir),
                    elapsed_s=round(time.time() - t0, 1),
                    router_stats=st,
                    updated=cst(),
                ),
            )
            time.sleep(15)

        rc = procs['controller'].wait()
        final_st = json.loads((run_dir / 'status.json').read_text())
        if rc != 0 or final_st.get('stage') != 'complete':
            raise RuntimeError(f'[{TAG}] Controller failed: rc={rc}, status={final_st}')

        cov = json.loads((run_dir / 'coverage.json').read_text())
        with (run_dir / 'score/data_overall.csv').open() as f:
            overall_row = next(csv.DictReader(f))
        stats_final = get_json(f'http://127.0.0.1:{ROUTER_PORT}/stats')
        res = dict(
            tag=TAG,
            run=str(run_dir),
            model=SERVED_ALIAS,
            base_model=BASE_MODEL,
            adapter=str(adapter_dir),
            coverage=cov,
            score=overall_row,
            stats=stats_final,
            elapsed_s=round(time.time() - t0, 1),
            finished_cst=cst(),
        )
        save_json(JOB_DIR / 'result.json', res)
        save_json(JOB_DIR / 'status.json', dict(stage='complete', gpus=GPUS, overall=overall_row['Overall Acc'], completed=cov['completed'], run_dir=str(run_dir), updated=cst()))
        print(cst(), f'[{TAG}] COMPLETE! Overall Acc:', overall_row['Overall Acc'], 'Completed:', cov['completed'], flush=True)

    except BaseException:
        save_json(JOB_DIR / 'status.json', dict(stage='failed', gpus=GPUS, run_dir=str(run_dir), error=traceback.format_exc()[-1500:], updated=cst()))
        raise
    finally:
        for k in ['controller', 'router'] + [f'gpu{g}' for g in GPUS]:
            stop_proc(procs.get(k))
        print(cst(), f'[{TAG}] All services cleanly stopped.', flush=True)


if __name__ == '__main__':
    main()
