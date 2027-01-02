"""Stage 1 of Strong-Teacher On-Policy DPO:
Sample K=4 on-policy completions y_1..y_4 ~ pi_m4(. | x) from Qwen3-1.7B-M4-merged across GPUs 4, 5, 6, 7
on 1,600 verified non-BFCL `without` prompts (0% BFCL leakage).
"""
import concurrent.futures
import datetime
import hashlib
import json
import os
import random
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get('PROJECT_ROOT', '.'))
DS_ROOT = ROOT / 'datasets'
V11_DIR = ROOT / 'experiments/qwen3-lora-sft/sft_v11_without'
OPD_DIR = ROOT / 'experiments/qwen3-lora-sft/opd_m4_without'
MODEL_DIR = str(ROOT / 'models/Qwen3-1.7B-M4-merged')
VLLM_PY = str(ROOT / '.venv-vllm/bin/python')

GPUS = [4, 5, 6, 7]
PORTS = {4: 18924, 5: 18925, 6: 18926, 7: 18927}
SEED = 20261219
TARGET_PROMPTS = 1600
K_SAMPLES = 4

ALLOWED_REAL_KINDS = {
    'V3': {'feedback_change', 'dependent_chain', 'clarification', 'authorization_boundary', 'parallel_write', 'idempotent_stop', 'reasonable_error', 'revision_recovery'},
    'V45': {'clarification', 'feedback', 'schema', 'parallel'},
    'ToolMind': {'multi_turn_call', 'clarification_or_unavailable', 'parallel', 'dependent_call', 'nested_call'},
}


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')


def extract_ref_action(completion: str) -> str:
    comp = completion.replace('<|im_end|>', '').strip()
    if '</think>' in comp:
        comp = comp.split('</think>', 1)[1].strip()
    return comp[:1200]


def load_prompt_pool():
    rng = random.Random(SEED)
    seen = set()
    pool = []

    def add_row(r, bucket):
        pid = r.get('id') or hashlib.sha256(r['prompt'].encode()).hexdigest()
        if pid in seen or len(r['prompt']) > 12000:
            return
        seen.add(pid)
        ref_act = extract_ref_action(r['completion'])
        if not ref_act:
            return
        pool.append(dict(
            id=pid,
            bucket=bucket,
            kind=r.get('kind', bucket),
            prompt=r['prompt'],
            ref_action=ref_act,
        ))

    real_cands = []
    with (DS_ROOT / 'qwen3-feedback-sft-v8a/mix/pool.jsonl').open() as fp:
        for line in fp:
            grp = json.loads(line)
            for r in grp:
                src = r.get('source', grp[0].get('source', ''))
                kind = r.get('kind', '')
                if src in ALLOWED_REAL_KINDS and kind in ALLOWED_REAL_KINDS[src]:
                    real_cands.append((r, f'real_{src}'))
    rng.shuffle(real_cands)
    for r, b in real_cands:
        if len(pool) >= 800:
            break
        add_row(r, b)

    mt_raw = [json.loads(l) for l in (V11_DIR / 'mt_targeted.jsonl').open() if l.strip()]
    rng.shuffle(mt_raw)
    for r in mt_raw:
        if len(pool) >= 1300:
            break
        add_row(r, 'mt_targeted')

    ir_raw = [json.loads(l) for l in (V11_DIR / 'irrel_typed.jsonl').open() if l.strip()]
    rng.shuffle(ir_raw)
    for r in ir_raw:
        if len(pool) >= TARGET_PROMPTS:
            break
        add_row(r, 'irrel_typed')

    rng.shuffle(pool)
    assert len(pool) == TARGET_PROMPTS, len(pool)
    return pool


def wait_ready(port, proc, timeout=180):
    t0 = time.time()
    url = f'http://127.0.0.1:{port}/v1/models'
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f'vLLM on port {port} exited {proc.poll()}')
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f'Timeout waiting for vLLM on port {port}')


def stop_proc(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(20):
        if proc.poll() is not None:
            return
        time.sleep(0.5)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def query_k(port, item):
    payload = json.dumps({
        'model': 'm4-student',
        'prompt': item['prompt'],
        'n': K_SAMPLES,
        'max_tokens': 768,
        'temperature': 0.8,
        'top_p': 0.95,
        'stop': ['<|im_end|>'],
        'skip_special_tokens': False,
    }).encode()
    req = urllib.request.Request(
        f'http://127.0.0.1:{port}/v1/completions',
        data=payload,
        headers={'Content-Type': 'application/json'},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read())
    uniq = []
    seen_txt = set()
    for ch in data['choices']:
        txt = ch['text'].strip()
        if not txt or txt in seen_txt:
            continue
        seen_txt.add(txt)
        uniq.append(dict(
            text=ch['text'] + '<|im_end|>',
            finish_reason=ch.get('finish_reason', ''),
        ))
    if len(uniq) < 2:
        return None
    return dict(item, candidates=uniq)


def main():
    OPD_DIR.mkdir(parents=True, exist_ok=True)
    pool = load_prompt_pool()
    print(now(), f'Loaded {len(pool)} non-BFCL prompts for K={K_SAMPLES} on-policy rollouts.', flush=True)

    for p in PORTS.values():
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(('127.0.0.1', p))

    procs = {}
    try:
        for gpu in GPUS:
            port = PORTS[gpu]
            cmd = [
                VLLM_PY, '-m', 'vllm.entrypoints.openai.api_server',
                '--model', MODEL_DIR,
                '--served-model-name', 'm4-student',
                '--host', '127.0.0.1',
                '--port', str(port),
                '--tensor-parallel-size', '1',
                '--dtype', 'bfloat16',
                '--max-model-len', '16384',
                '--gpu-memory-utilization', '0.85',
                '--max-num-seqs', '96',
                '--enforce-eager',
            ]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID', OMP_NUM_THREADS='3', HF_HUB_OFFLINE='1', VLLM_NO_USAGE_STATS='1')
            log_fp = (OPD_DIR / f'vllm_rollout_gpu{gpu}.log').open('w')
            procs[gpu] = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log_fp, stderr=subprocess.STDOUT, start_new_session=True)

        for gpu in GPUS:
            wait_ready(PORTS[gpu], procs[gpu])
            print(now(), f'vLLM GPU {gpu} ready.', flush=True)

        t0 = time.time()
        results = []
        ports_list = [PORTS[g] for g in GPUS]
        with concurrent.futures.ThreadPoolExecutor(max_workers=128) as ex:
            futs = [ex.submit(query_k, ports_list[i % len(ports_list)], item) for i, item in enumerate(pool)]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                try:
                    res = fut.result()
                    if res is not None:
                        results.append(res)
                except Exception as e:
                    if idx <= 5:
                        print('Rollout error:', e, flush=True)
                if idx % 400 == 0 or idx == len(pool):
                    print(now(), f'Rollout prompts: {idx}/{len(pool)} done, diverse_groups={len(results)}, elapsed={time.time()-t0:.1f}s', flush=True)

        out_path = OPD_DIR / 'rollout_groups.jsonl'
        with out_path.open('w') as fp:
            for r in results:
                fp.write(json.dumps(r, ensure_ascii=False) + '\n')
        print(now(), f'SAVED {len(results)} diverse K-rollout groups to {out_path}', flush=True)
    finally:
        for p in procs.values():
            stop_proc(p)
        print(now(), 'All rollout vLLM servers stopped.', flush=True)


if __name__ == '__main__':
    main()
