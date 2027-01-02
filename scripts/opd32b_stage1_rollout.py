"""Stage 1 of Qwen3-32B Top-32 Reverse-KL OPD:
Build 1,600-prompt comprehensive non-BFCL pool (55% Multi-Turn, 25% Live, 15% Implicit Mem, 5% Web)
and sample K=2 on-policy completions from Qwen3-1.7B-M4-merged across GPUs 4, 5, 6, 7.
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
V10_1_DIR = ROOT / 'experiments/qwen3-lora-sft/sft_v10_1'
OPD_DIR = ROOT / 'experiments/qwen3-lora-sft/opd_32b_rkl'
MODEL_DIR = str(ROOT / 'models/Qwen3-1.7B-M4-merged')
VLLM_PY = str(ROOT / '.venv-vllm/bin/python')

GPUS = [4, 5, 6, 7]
PORTS = {4: 18924, 5: 18925, 6: 18926, 7: 18927}
SEED = 20261220
K_SAMPLES = 2

MT_KINDS = {
    'V3': {'feedback_change', 'dependent_chain', 'clarification', 'authorization_boundary', 'parallel_write', 'idempotent_stop', 'reasonable_error', 'revision_recovery'},
    'V45': {'clarification', 'feedback'},
    'ToolMind': {'multi_turn_call', 'clarification_or_unavailable', 'dependent_call'},
}
LIVE_KINDS = {
    'V45': {'schema', 'parallel'},
    'ToolMind': {'parallel', 'nested_call'},
}


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')


def save_json(p: Path, obj):
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(p)


def build_prompt_pool():
    rng = random.Random(SEED)
    seen = set()
    pool = []
    bfcl_dir = os.environ.get('BFCL_DATA_DIR')
    is_leaked = None
    if bfcl_dir and Path(bfcl_dir).is_dir():
        from benchmark_guard import benchmark_guard
        is_leaked = benchmark_guard(bfcl_dir)

    def try_add(prompt_str, bucket, pid=None):
        if is_leaked and is_leaked(prompt_str):
            return False
        if not prompt_str or len(prompt_str) > 14000:
            return False
        pid = pid or hashlib.sha256(prompt_str.encode()).hexdigest()
        if pid in seen:
            return False
        seen.add(pid)
        pool.append(dict(id=pid, bucket=bucket, prompt=prompt_str))
        return True

    # 1. Multi-Turn (880 total = 480 mt_targeted + 400 real multi-turn)
    mt_targ = [json.loads(l) for l in (V11_DIR / 'mt_targeted.jsonl').open() if l.strip()]
    rng.shuffle(mt_targ)
    c_mt_t = 0
    for r in mt_targ:
        if c_mt_t >= 480:
            break
        if try_add(r['prompt'], 'mt_targeted', r.get('id')):
            c_mt_t += 1

    real_mt, real_live = [], []
    with (DS_ROOT / 'qwen3-feedback-sft-v8a/mix/pool.jsonl').open() as fp:
        for line in fp:
            grp = json.loads(line)
            for r in grp:
                src = r.get('source', grp[0].get('source', ''))
                kind = r.get('kind', '')
                if src in MT_KINDS and kind in MT_KINDS[src]:
                    real_mt.append((r, f'mt_real_{src}'))
                elif src in LIVE_KINDS and kind in LIVE_KINDS[src]:
                    real_live.append((r, f'live_{src}'))
    rng.shuffle(real_mt)
    rng.shuffle(real_live)

    c_mt_r = 0
    for r, b in real_mt:
        if c_mt_r >= 400:
            break
        if try_add(r['prompt'], b, r.get('id')):
            c_mt_r += 1

    # 2. Live / Multi-Tool (400)
    c_live = 0
    for r, b in real_live:
        if c_live >= 400:
            break
        if try_add(r['prompt'], b, r.get('id')):
            c_live += 1
    # Top up from remaining real_mt if real_live < 400
    for r, b in real_mt:
        if c_live >= 400:
            break
        if try_add(r['prompt'], 'live_backfill', r.get('id')):
            c_live += 1

    # 3. Implicit Multi-Turn Memory (240)
    mem_raw = [json.loads(l) for l in (V10_1_DIR / 'mem_synth.jsonl').open() if l.strip()]
    rng.shuffle(mem_raw)
    c_mem = 0
    for r in mem_raw:
        if c_mem >= 240:
            break
        if try_add(r['prompt'], 'mem_implicit', r.get('id')):
            c_mem += 1

    # 4. Web Multi-Hop (80)
    web_raw = [json.loads(l) for l in (V10_1_DIR / 'web_synth.jsonl').open() if l.strip()]
    rng.shuffle(web_raw)
    c_web = 0
    for r in web_raw:
        if c_web >= 80:
            break
        if try_add(r['prompt'], 'web_multihop', r.get('id')):
            c_web += 1

    rng.shuffle(pool)
    print(now(), f'Built prompt pool: total={len(pool)} (mt_t={c_mt_t}, mt_r={c_mt_r}, live={c_live}, mem={c_mem}, web={c_web})', flush=True)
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


def sample_one(item, port):
    prompt = item['prompt']
    if not prompt.endswith('<think>\n') and prompt.endswith('<|im_start|>assistant\n'):
        prompt = prompt + '<think>\n'
    payload = json.dumps(dict(
        model='m4-rollout',
        prompt=prompt,
        n=K_SAMPLES,
        temperature=0.7,
        top_p=0.95,
        max_tokens=2048,
        stop=['<|im_end|>'],
    )).encode()
    req = urllib.request.Request(
        f'http://127.0.0.1:{port}/v1/completions',
        data=payload,
        headers={'Content-Type': 'application/json'},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        resp = json.loads(r.read())
    outs = []
    for ch in resp['choices']:
        txt = ch['text']
        fr = ch.get('finish_reason', '')
        if fr != 'stop':
            continue
        if len(txt.strip()) < 8:
            continue
        if '</think>' not in txt:
            continue
        outs.append(dict(
            id=item['id'],
            bucket=item['bucket'],
            prompt=prompt,
            completion=txt + '<|im_end|>',
        ))
    return outs


def main():
    OPD_DIR.mkdir(parents=True, exist_ok=True)
    save_json(OPD_DIR / 'pipeline_status.json', dict(stage='stage1_rollout', updated=now()))
    pool = build_prompt_pool()
    procs = {}
    try:
        for g in GPUS:
            p = PORTS[g]
            with socket.socket() as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(('127.0.0.1', p))
            cmd = [
                VLLM_PY, '-m', 'vllm.entrypoints.openai.api_server',
                '--model', MODEL_DIR,
                '--served-model-name', 'm4-rollout',
                '--host', '127.0.0.1',
                '--port', str(p),
                '--tensor-parallel-size', '1',
                '--dtype', 'bfloat16',
                '--max-model-len', '16384',
                '--gpu-memory-utilization', '0.85',
                '--max-num-seqs', '64',
                '--enforce-eager',
            ]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), CUDA_DEVICE_ORDER='PCI_BUS_ID', HF_HUB_OFFLINE='1', VLLM_NO_USAGE_STATS='1')
            log_fp = (OPD_DIR / f'vllm_rollout_gpu{g}.log').open('w')
            procs[g] = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log_fp, stderr=subprocess.STDOUT, start_new_session=True)

        for g in GPUS:
            wait_ready(PORTS[g], procs[g])
            print(now(), f'Rollout vLLM GPU {g} ready', flush=True)

        t0 = time.time()
        all_rows = []
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=64) as ex:
            futs = [ex.submit(sample_one, item, PORTS[GPUS[i % 4]]) for i, item in enumerate(pool)]
            for fut in concurrent.futures.as_completed(futs):
                rows = fut.result()
                all_rows.extend(rows)
                done += 1
                if done % 200 == 0 or done == len(pool):
                    print(now(), f'Rollout progress: {done}/{len(pool)} prompts -> {len(all_rows)} clean trajectories ({time.time()-t0:.1f}s)', flush=True)

        out_path = OPD_DIR / 'rollouts.jsonl'
        with out_path.open('w') as fp:
            for r in all_rows:
                fp.write(json.dumps(r, ensure_ascii=False) + '\n')
        save_json(OPD_DIR / 'stage1_summary.json', dict(
            prompts=len(pool), clean_trajectories=len(all_rows), elapsed_s=round(time.time() - t0, 1), updated=now()
        ))
        print(now(), f'STAGE 1 COMPLETE: {len(all_rows)} clean trajectories saved to {out_path}', flush=True)
    finally:
        for p in procs.values():
            stop_proc(p)


if __name__ == '__main__':
    main()
