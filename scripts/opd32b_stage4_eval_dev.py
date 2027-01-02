"""Stage 4 of OPD: 4-GPU (GPU 4, 5, 6, 7 — 1 checkpoint per GPU) 630-task frozen dev screening
for all 4 OPD checkpoints on top of Qwen3-1.7B-M4-merged.
"""
import concurrent.futures
import csv
import datetime
import json
import os
import resource
import shutil
import signal
import socket
import statistics
import subprocess
import time
import traceback
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get('PROJECT_ROOT', '.'))
SFT_DIR = ROOT / 'experiments/qwen3-lora-sft'
R0_DIR = SFT_DIR / 'round0_merge_attr'
OPD_DIR = SFT_DIR / 'opd_32b_rkl'
EVAL_DIR = OPD_DIR / 'dev_eval'
CKPT_ROOT = OPD_DIR / 'train_run/checkpoints'
REF_RUN = ROOT / 'experiments/bfcl-v4/runs/qwen3-1.7b-sft-v8a-ck600-thinking-full-1x-c192-20261214T024522Z'
DEV_JSON = SFT_DIR / 'sft_v8a/step10/split/dev.json'
FREEZE_JSON = SFT_DIR / 'sft_v8a/step10/split/freeze.json'

VLLM_PY = ROOT / '.venv-vllm/bin/python'
BFCL_BIN = ROOT / '.venv-bfcl/bin/bfcl'
MODEL_ID = 'Qwen/Qwen3-1.7B-FC'
BASE_MODEL_PATH = str(ROOT / 'models/Qwen3-1.7B-M4-merged')
GPUS = [4, 5, 6, 7]


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')


def save(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def check_gpus_idle():
    out = subprocess.check_output(
        ['nvidia-smi', '--id=4,5,6,7', '--query-gpu=index,uuid,memory.used', '--format=csv,noheader,nounits'], text=True
    )
    found = {}
    for line in out.strip().splitlines():
        idx_s, uuid, mem_s = [x.strip() for x in line.split(',')]
        idx, mem = int(idx_s), int(mem_s)
        assert idx in GPUS and mem < 500, (idx, uuid, mem)
        found[idx] = uuid
    assert set(found.keys()) == set(GPUS)


def wait_models(port, proc, expected_aliases, timeout=240):
    t0 = time.time()
    url = f'http://127.0.0.1:{port}/v1/models'
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f'Process for port {port} exited early with {proc.poll()}')
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                ids = {m['id'] for m in json.loads(r.read())['data']}
                if set(expected_aliases).issubset(ids):
                    return sorted(ids)
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f'Timeout waiting for port {port} aliases {expected_aliases}')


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


def make_bfcl_env(run_dir, alias, proxy_port):
    base_env = json.loads((REF_RUN / 'launch_environment.json').read_text())
    env = {**os.environ, **base_env}
    env.pop('PYTHONHOME', None)
    env['BFCL_ENABLE_THINKING'] = 'true'
    env.update(
        BFCL_PROJECT_ROOT=str(run_dir),
        LOCAL_SERVER_PORT=str(proxy_port),
        REMOTE_OPENAI_BASE_URL=f'http://127.0.0.1:{proxy_port}/v1',
        BFCL_SERVED_MODEL=alias,
        MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',
        OMP_NUM_THREADS='1',
        RAYON_NUM_THREADS='1',
        PYTHONUNBUFFERED='1',
        CUDA_VISIBLE_DEVICES='',
        TOKENIZERS_PARALLELISM='false',
    )
    return env


def flatten(x):
    if isinstance(x, list):
        return sum(flatten(i) for i in x)
    return x if isinstance(x, (int, float)) else 0


def main():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(16384, hard) if hard > 0 else 16384, hard))

    comp = json.loads((OPD_DIR / 'train_run/complete.json').read_text())
    ckpts = comp['checkpoints'][:4]
    assert len(ckpts) == 4, ckpts

    jobs_spec = [
        dict(alias=f'rkl32b-ck{st}', gpu=GPUS[i], vllm_port=18944 + i, proxy_port=18954 + i, adapter=str(CKPT_ROOT / f'checkpoint-{st}'))
        for i, st in enumerate(ckpts)
    ]

    check_gpus_idle()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    for j in jobs_spec:
        for p in (j['vllm_port'], j['proxy_port']):
            with socket.socket() as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(('127.0.0.1', p))

    # Validate all required inputs before touching any run directory
    assert Path(DEV_JSON).exists(), f'Missing dev ID file: {DEV_JSON}'
    embed_model = ROOT / 'models/all-MiniLM-L6-v2'
    assert embed_model.exists(), f'Missing embedding model: {embed_model}'
    for spec in jobs_spec:
        assert Path(spec['adapter'], 'adapter_model.safetensors').exists(), spec['adapter']

    jobs = []
    run_stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    for spec in jobs_spec:
        rdir = EVAL_DIR / 'runs' / spec['alias']
        if rdir.exists():
            if os.environ.get('FORCE_OVERWRITE') == '1':
                shutil.rmtree(rdir)
            else:
                rdir = EVAL_DIR / 'runs' / f"{spec['alias']}_{run_stamp}"
        rdir.mkdir(parents=True, exist_ok=True)
        os.symlink(embed_model, rdir / 'all-MiniLM-L6-v2')
        shutil.copy2(DEV_JSON, rdir / 'test_case_ids_to_generate.json')
        jobs.append({**spec, 'root': str(rdir)})

    save(EVAL_DIR / 'config.json', dict(created=now(), gpus=GPUS, base_model=BASE_MODEL_PATH, jobs=jobs, threads_per_job=64))
    save(EVAL_DIR / 'status.json', dict(stage='starting_vllm', updated=now()))

    services = {}
    children = {}
    try:
        for j in jobs:
            gpu, vport = j['gpu'], j['vllm_port']
            cmd = [
                str(VLLM_PY), '-m', 'vllm.entrypoints.openai.api_server',
                '--model', BASE_MODEL_PATH,
                '--served-model-name', f'opd-base-gpu{gpu}',
                '--host', '127.0.0.1',
                '--port', str(vport),
                '--tensor-parallel-size', '1',
                '--dtype', 'bfloat16',
                '--max-model-len', '32768',
                '--gpu-memory-utilization', '0.85',
                '--max-num-seqs', '64',
                '--enforce-eager',
                '--reasoning-parser', 'qwen3',
                '--enable-lora',
                '--max-lora-rank', '16',
                '--max-loras', '1',
                '--lora-modules', f"{j['alias']}={j['adapter']}",
            ]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID', OMP_NUM_THREADS='3', HF_HUB_OFFLINE='1', VLLM_NO_USAGE_STATS='1')
            log_fp = (EVAL_DIR / f'vllm_gpu{gpu}.log').open('w')
            services[f'gpu{gpu}'] = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log_fp, stderr=subprocess.STDOUT, start_new_session=True)

        for j in jobs:
            wait_models(j['vllm_port'], services[f"gpu{j['gpu']}"], [j['alias']])
            print(now(), f"vLLM GPU {j['gpu']} ready: {j['alias']}", flush=True)

        plog = (EVAL_DIR / 'proxy.log').open('w')
        services['proxy'] = subprocess.Popen(
            [str(VLLM_PY), '-u', str(OPD_DIR / 'proxy_rkl.py')],
            cwd=EVAL_DIR, env=dict(os.environ), stdin=subprocess.DEVNULL,
            stdout=plog, stderr=subprocess.STDOUT, start_new_session=True,
        )
        for j in jobs:
            wait_models(j['proxy_port'], services['proxy'], [j['alias']], timeout=60)

        save(EVAL_DIR / 'status.json', dict(stage='generating', updated=now()))
        for j in jobs:
            rdir = Path(j['root'])
            env = make_bfcl_env(rdir, j['alias'], j['proxy_port'])
            cmd = [
                str(BFCL_BIN), 'generate',
                '--model', MODEL_ID,
                '--backend', 'vllm',
                '--num-threads', '64',
                '--skip-server-setup',
                '--local-model-path', BASE_MODEL_PATH,
                '--include-input-log',
                '--run-ids',
            ]
            glog = (rdir / 'generate.log').open('w')
            children[j['alias']] = subprocess.Popen(cmd, cwd=rdir, env=env, stdin=subprocess.DEVNULL, stdout=glog, stderr=subprocess.STDOUT, start_new_session=True)

        while any(p.poll() is None for p in children.values()):
            for k, p in services.items():
                if p.poll() is not None:
                    raise RuntimeError(f'Service {k} died with {p.poll()}')
            done_jobs = [k for k, p in children.items() if p.poll() is not None]
            counts = {}
            for j in jobs:
                rdir = Path(j['root']) / 'result'
                n = 0
                if rdir.exists():
                    for f in rdir.rglob('*_result.json'):
                        with f.open() as fp:
                            n += sum(1 for l in fp if l.strip())
                counts[j['alias']] = n
            save(EVAL_DIR / 'status.json', dict(stage='generating', done_jobs=done_jobs, results=counts, updated=now()))
            time.sleep(10)

        exit_codes = {k: p.wait() for k, p in children.items()}
        if any(exit_codes.values()):
            raise RuntimeError(f'Some generate jobs failed: {exit_codes}')
    except BaseException:
        save(EVAL_DIR / 'status.json', dict(stage='failed', error=traceback.format_exc()[-1500:], updated=now()))
        raise
    finally:
        for p in children.values():
            stop_proc(p)
        for p in services.values():
            stop_proc(p)

    try:
        save(EVAL_DIR / 'status.json', dict(stage='scoring', updated=now()))
        freeze = json.loads(FREEZE_JSON.read_text())
        sizes = freeze['counts']

        def eval_one(j):
            rdir = Path(j['root'])
            env = make_bfcl_env(rdir, j['alias'], j['proxy_port'])
            cmd = [str(BFCL_BIN), 'evaluate', '--model', MODEL_ID, '--test-category', 'all_scoring', '--partial-eval']
            with (rdir / 'score.log').open('w') as fp:
                subprocess.run(cmd, cwd=rdir, env=env, stdout=fp, stderr=subprocess.STDOUT, check=True)
            with (rdir / 'score/data_overall.csv').open() as fp:
                (summary,) = list(csv.DictReader(fp))
            rates = {}
            for f in (rdir / 'score').rglob('BFCL_v4_*_score.json'):
                cat = f.name[8:-11]
                if cat in rates:
                    raise ValueError(f"Duplicate score file for category '{cat}': {f}")
                lines = [json.loads(l) for l in f.open() if l.strip()]
                if not lines:
                    raise ValueError(f"Empty score file for category '{cat}': {f}")
                header = lines[0]
                correct = header['correct_count']
                total = sizes[cat]
                if not isinstance(correct, int) or isinstance(correct, bool):
                    raise ValueError(f"Non-integer correct_count for '{cat}': {correct!r}")
                if 'total_count' in header and header['total_count'] != total:
                    raise ValueError(f"Unexpected total_count for '{cat}': {header['total_count']} != {total}")
                if not (0 <= correct <= total):
                    raise ValueError(f"Invalid score count for '{cat}': {correct}/{total}")
                rates[cat] = correct / total
            out_toks = 0
            truncs = 0
            result_cats = {}
            for f in (rdir / 'result').rglob('BFCL_v4_*_result.json'):
                cat = f.name[8:-12]
                if cat in result_cats:
                    raise ValueError(f"Duplicate result file for category '{cat}': {f}")
                seen_ids = set()
                scored_count = 0
                for l in f.open():
                    if not l.strip():
                        continue
                    x = json.loads(l)
                    item_id = x.get('id')
                    if item_id is None:
                        raise ValueError(f"Missing id in result file for '{cat}': {f}")
                    if item_id in seen_ids:
                        raise ValueError(f"Duplicate id '{item_id}' in result file for '{cat}'")
                    seen_ids.add(item_id)
                    if '_prereq_' not in str(item_id):
                        scored_count += 1
                    out_toks += flatten(x.get('output_token_count', 0))
                    truncs += int(x.get('output_truncated_calls', 0) or 0)
                if cat in sizes and scored_count != sizes[cat]:
                    raise ValueError(f"Incomplete raw results for '{cat}': {scored_count}/{sizes[cat]}")
                result_cats[cat] = scored_count
            missing_cats = sorted(set(sizes) - set(rates))
            if missing_cats:
                raise ValueError(f"Missing score categories for {j['alias']}: {missing_cats}")
            missing_res = sorted(set(sizes) - set(result_cats))
            if missing_res:
                raise ValueError(f"Missing result categories for {j['alias']}: {missing_res}")
            cats = ['live_simple', 'live_multiple', 'live_parallel', 'live_parallel_multiple']
            expected_mt = {'multi_turn_base', 'multi_turn_miss_func', 'multi_turn_miss_param', 'multi_turn_long_context'}
            expected_mem = {'memory_kv', 'memory_vector', 'memory_rec_sum'}
            nl = (statistics.mean([rates['simple_python'], rates['simple_java'], rates['simple_javascript']]) + rates['multiple'] + rates['parallel'] + rates['parallel_multiple']) / 4
            lv = sum(rates[c] * sizes[c] for c in cats) / sum(sizes[c] for c in cats)
            mt = statistics.mean([rates[k] for k in sorted(expected_mt)])
            mem = statistics.mean([rates[k] for k in sorted(expected_mem)])
            web = statistics.mean([rates['web_search_base'], rates['web_search_no_snippet']])
            ir = statistics.mean([rates['irrelevance'], rates['live_irrelevance']])
            wo = (nl + lv + ir + 3 * mt) / 6
            ov = 0.60 * wo + 0.20 * web + 0.20 * mem
            return dict(
                alias=j['alias'], adapter=j['adapter'], overall=ov, without=wo, nonlive=nl, live=lv,
                multi=mt, web=web, memory=mem, irrelevance=ir, output_tokens=out_toks, truncations=truncs,
                official=summary, rates=rates,
            )

        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            opd_rows = list(pool.map(eval_one, jobs))

        best = max(opd_rows, key=lambda r: (r['without'] - max(0, r['truncations'] - 8) * 0.005, r['overall'], r['multi']))
        refs = []
        if (R0_DIR / 'dev_eval/comparison.json').exists():
            for r in json.loads((R0_DIR / 'dev_eval/comparison.json').read_text())['rows']:
                if r['alias'] in ('qwen3-base (step10)', 'm4-tri-55-25-35'):
                    refs.append(r)

        save(EVAL_DIR / 'comparison.json', dict(finished=now(), best_alias=best['alias'], best_adapter=best['adapter'], opd_rows=opd_rows, references=refs))
        save(EVAL_DIR / 'status.json', dict(stage='complete', best_alias=best['alias'], best_without=round(best['without'] * 100, 2), best_overall=round(best['overall'] * 100, 2), updated=now()))
    except BaseException:
        save(EVAL_DIR / 'status.json', dict(stage='failed', error=traceback.format_exc()[-1500:], updated=now()))
        raise
    print('\n=== QWEN3-32B TOP-32 REVERSE-KL OPD DEV SCREENING (630-TASK BFCL V4 DEV, SAME SEED, PREFILL) ===')
    for r in refs + opd_rows:
        print(
            f"  {r['alias']:<22} without={r['without']*100:5.2f}% | Overall={r['overall']*100:5.2f}% "
            f"| NonLive={r['nonlive']*100:5.2f}% | Live={r['live']*100:5.2f}% | Multi={r['multi']*100:5.2f}% "
            f"| Irrel={r['irrelevance']*100:5.2f}% | Web={r['web']*100:5.2f}% | Mem={r['memory']*100:5.2f}% "
            f"| out_tok={r['output_tokens']:7d} | trunc={r['truncations']}"
        )
    print(f"\n>>> BEST OPD CHECKPOINT: {best['alias']} (without={best['without']*100:.2f}%, Overall={best['overall']*100:.2f}%, Multi={best['multi']*100:.2f}%, trunc={best['truncations']})")


if __name__ == '__main__':
    main()
