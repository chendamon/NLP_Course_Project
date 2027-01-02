"""Stage 1 of Closed-Loop Multi-Turn Interactive OPD (opd_32b_mt_closedloop):
1. Stratify 900 executable stateful multi-turn episodes from datasets/qwen3-feedback-sft-v3/data/train.jsonl
   (zero BFCL leakage).
2. Spin up 4x vLLM instances of Qwen3-1.7B-M4-merged on GPUs 4, 5, 6, 7.
3. Run TRUE closed-loop multi-turn interaction via Episode(row): student calls real tools,
   observes real world state updates / errors / user follow-ups, and decides next action.
4. Collect up to 2,200 clean closed-loop decision turns (prioritizing multi-turn & error-recovery turns)
   + 650 Live/Memory/Web anchor rollouts from opd_32b_rkl/rollouts.jsonl -> rollouts.jsonl (~2,850 turns).
"""
import collections
import concurrent.futures
import datetime
import hashlib
import json
import os
import random
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get('PROJECT_ROOT', '.'))
SIM_DIR = ROOT / 'datasets/qwen3-feedback-sft-v3'
sys.path.insert(0, str(SIM_DIR))
from evaluate import Episode  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

OPD_DIR = ROOT / 'experiments/qwen3-lora-sft/opd_32b_mt_closedloop'
ANCHOR_ROLLOUTS = ROOT / 'experiments/qwen3-lora-sft/opd_32b_rkl/rollouts.jsonl'
MODEL_DIR = str(ROOT / 'models/Qwen3-1.7B-M4-merged')
VLLM_PY = str(ROOT / '.venv-vllm/bin/python')

GPUS = [4, 5, 6, 7]
PORTS = {4: 18944, 5: 18945, 6: 18946, 7: 18947}
SEED = 20261228
MAX_TURNS = 10
MAX_CL_TURNS = 2200

BUCKET_QUOTA = {
    'dependent_chain': 90,
    'feedback_change': 90,
    'revision_recovery': 80,
    'loop_correction': 80,
    'clarification': 75,
    'missing_capability': 75,
    'reasonable_error': 70,
    'authorization_boundary': 65,
    'authorization_correction': 65,
    'idempotent_stop': 60,
    'parallel_read': 40,
    'parallel_write': 40,
    'nested_schema': 25,
    'schema_selection': 25,
    'no_tool': 20,
}


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')


def save_json(p: Path, obj):
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(p)


def wait_port(port, proc, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f'vLLM on port {port} exited early ({proc.poll()})')
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=1):
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=2) as r:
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
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=15)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass


def start_vllm_servers():
    procs = {}
    for g in GPUS:
        port = PORTS[g]
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(g)
        env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        env['HF_HUB_OFFLINE'] = '1'
        logf = (OPD_DIR / f'vllm_stage1_g{g}.log').open('w')
        cmd = [
            VLLM_PY, '-m', 'vllm.entrypoints.openai.api_server',
            '--model', MODEL_DIR,
            '--served-model-name', 'm4',
            '--host', '127.0.0.1',
            '--port', str(port),
            '--dtype', 'bfloat16',
            '--max-model-len', '12288',
            '--gpu-memory-utilization', '0.85',
            '--enforce-eager',
            '--no-enable-log-requests',
        ]
        p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)
        procs[g] = (p, logf)
    for g in GPUS:
        wait_port(PORTS[g], procs[g][0])
        print(now(), f'vLLM ready on GPU {g} port {PORTS[g]}', flush=True)
    return procs


def sample_episodes():
    rng = random.Random(SEED)
    by_b = collections.defaultdict(list)
    with (SIM_DIR / 'data/train.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            by_b[r.get('kind', r.get('capability_bucket', 'unknown'))].append(r)
    chosen = []
    for k, q in BUCKET_QUOTA.items():
        pool = by_b.get(k, [])
        rng.shuffle(pool)
        chosen.extend(pool[:q])
    rng.shuffle(chosen)
    return chosen


def call_vllm(port, prompt, seed, max_tokens=2048):
    payload = {
        'model': 'm4',
        'prompt': prompt,
        'max_tokens': max_tokens,
        'temperature': 0.6,
        'top_p': 0.95,
        'top_k': 20,
        'repetition_penalty': 1.0,
        'seed': seed,
    }
    req = urllib.request.Request(
        f'http://127.0.0.1:{port}/v1/completions',
        data=json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json'},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        d = json.loads(resp.read())
    c = d['choices'][0]
    return c['text'], c.get('finish_reason', 'stop')


def run_episode(args):
    idx, row, port, tok = args
    ep = Episode(row)
    kind = row.get('kind', row.get('capability_bucket', 'unknown'))
    turns_data = []
    for turn in range(MAX_TURNS):
        prompt = tok.apply_chat_template(
            ep.messages,
            tools=row['tools'],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        # Match BFCL Thinking prefill format for Stage 2 think/action segmentation
        prefilled = False
        if not prompt.endswith('<think>\n'):
            prompt = prompt + '<think>\n'
            prefilled = True
        p_toks = len(tok.encode(prompt, add_special_tokens=False))
        avail = min(2048, 12000 - p_toks)
        if avail < 64:
            ep.consume('', 'context_budget')
            break
        try:
            seed = (SEED + idx * 31 + turn) % 2147483647
            raw, finish = call_vllm(port, prompt, seed, max_tokens=avail)
        except Exception as e:
            ep.reason = f'transport_error:{type(e).__name__}'
            break

        # Store clean turn for Stage 2 OPD
        turns_data.append({
            'ep_id': row['id'],
            'turn_idx': turn,
            'bucket': f'cl_{kind}',
            'prompt': prompt,
            'completion': raw,
            'finish_reason': finish,
            'p_toks': p_toks,
        })

        raw_for_ep = ('<think>\n' + raw) if (prefilled and not raw.lstrip().startswith('<think>')) else raw
        ep.consume(raw_for_ep, finish)
        if ep.done:
            break
        if len(ep.calls) >= 32:
            ep.reason = 'call_budget'
            break
    else:
        ep.reason = 'turn_budget'

    res = ep.result()
    ep_reason = res.get('reason') or res.get('termination') or getattr(ep, 'reason', None)
    if ep_reason is not None and not res.get('reason'):
        res['reason'] = ep_reason
    for t in turns_data:
        t['ep_success'] = bool(res.get('success', False))
        t['ep_reason'] = ep_reason
        t['ep_turns'] = len(turns_data)
    return res, turns_data


def load_anchors():
    rng = random.Random(SEED + 7)
    by_b = collections.defaultdict(list)
    with ANCHOR_ROLLOUTS.open() as f:
        for line in f:
            r = json.loads(line)
            b = r.get('bucket', '')
            if b.startswith('live_'):
                by_b['live'].append(r)
            elif b == 'mem_implicit':
                by_b['mem'].append(r)
            elif b == 'web_multihop':
                by_b['web'].append(r)
    anchors = []
    for k, q in [('live', 250), ('mem', 250), ('web', 150)]:
        pool = by_b[k]
        rng.shuffle(pool)
        anchors.extend(pool[:q])
    return anchors


def main():
    t0 = time.time()
    OPD_DIR.mkdir(parents=True, exist_ok=True)
    episodes = sample_episodes()
    print(now(), f'Sampled {len(episodes)} closed-loop episodes across {len(BUCKET_QUOTA)} buckets', flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    procs = start_vllm_servers()
    results = []
    all_turns = []
    try:
        tasks = [(i, row, PORTS[GPUS[i % len(GPUS)]], tok) for i, row in enumerate(episodes)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
            futs = [pool.submit(run_episode, t) for t in tasks]
            for done_n, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                res, tdata = fut.result()
                results.append(res)
                all_turns.extend(tdata)
                if done_n % 100 == 0 or done_n == len(tasks):
                    succ = sum(1 for r in results if r.get('success'))
                    print(now(), f'Episodes {done_n}/{len(tasks)} | success={succ}/{done_n} ({100*succ/done_n:.1f}%) | raw_turns={len(all_turns)}', flush=True)
    finally:
        for g, (p, logf) in procs.items():
            stop_proc(p)
            logf.close()
        print(now(), 'Stopped all Stage 1 vLLM servers', flush=True)

    # Save raw episode summary
    by_kind = collections.defaultdict(lambda: [0, 0])
    reasons = collections.Counter()
    for r in results:
        k = r.get('kind', 'unknown')
        by_kind[k][1] += 1
        if r.get('success'):
            by_kind[k][0] += 1
        reasons[str(r.get('reason'))] += 1

    # Filter clean closed-loop turns: finish==stop, contains </think>, fits token budget
    clean_turns = []
    seen = set()
    for t in all_turns:
        comp = t['completion']
        if t['finish_reason'] != 'stop':
            continue
        if '</think>' not in comp or len(comp.strip()) < 16:
            continue
        if t['p_toks'] > 5000:
            continue
        tid = hashlib.sha256((t['prompt'] + '||' + comp).encode()).hexdigest()
        if tid in seen:
            continue
        seen.add(tid)
        t['id'] = tid
        clean_turns.append(t)

    # Prioritize multi-turn (turn_idx >= 1) and failed-episode turns (where 32B teacher gives strongest on-policy correction)
    rng = random.Random(SEED)
    rng.shuffle(clean_turns)
    pri_high = [t for t in clean_turns if (t['turn_idx'] >= 1 or not t['ep_success'])]
    pri_rest = [t for t in clean_turns if not (t['turn_idx'] >= 1 or not t['ep_success'])]
    selected_cl = (pri_high + pri_rest)[:MAX_CL_TURNS]

    anchors = load_anchors()
    final_rows = []
    for t in selected_cl:
        final_rows.append({
            'id': t['id'],
            'bucket': t['bucket'],
            'prompt': t['prompt'],
            'completion': t['completion'],
            'turn_idx': t['turn_idx'],
            'ep_success': t['ep_success'],
        })
    for a in anchors:
        final_rows.append({
            'id': a['id'],
            'bucket': a['bucket'],
            'prompt': a['prompt'],
            'completion': a['completion'],
            'turn_idx': 0,
            'ep_success': True,
        })
    rng.shuffle(final_rows)

    out_path = OPD_DIR / 'rollouts.jsonl'
    with out_path.open('w') as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    succ_total = sum(1 for r in results if r.get('success'))
    summary = {
        'elapsed_sec': round(time.time() - t0, 1),
        'episodes_total': len(results),
        'episodes_success': succ_total,
        'episodes_success_rate': round(100.0 * succ_total / max(1, len(results)), 2),
        'per_kind_success': {k: f'{v[0]}/{v[1]} ({100*v[0]/max(1,v[1]):.1f}%)' for k, v in sorted(by_kind.items())},
        'end_reasons': dict(reasons),
        'raw_turns_total': len(all_turns),
        'clean_turns_total': len(clean_turns),
        'selected_closedloop_turns': len(selected_cl),
        'selected_cl_turn_ge1': sum(1 for t in selected_cl if t['turn_idx'] >= 1),
        'selected_cl_from_failed_ep': sum(1 for t in selected_cl if not t['ep_success']),
        'anchor_turns': len(anchors),
        'final_rollouts_total': len(final_rows),
    }
    save_json(OPD_DIR / 'stage1_summary.json', summary)
    print(now(), 'STAGE 1 COMPLETE:', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
