"""Build and audit datasets/qwen3-v11-without (9,600 rows = 300 steps x 32).
`without`-subset only (0% Memory, 0% Web Search).
Exact step-normalized effective gradient share:
  - 35% mt_real      (3,360 rows): Curated real concise Multi-Turn/State/Clarification/ToolMind rows (think_len <= 300)
  - 25% mt_targeted  (2,400 rows): Targeted error-fix Multi-Turn (miss_param, miss_func, long_context, state_recovery)
  - 15% irrel_typed  (1,440 rows): Hard-negative live_irrelevance + paired relevance + Java/JS typed + Live string fidelity
  - 25% m4_replay    (2,400 rows): Verified m4 self-distillation replay anchoring Non-Live/Live/Multi-Turn
"""
import os
import collections
import datetime
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(os.environ.get('PROJECT_ROOT', '.'))
DS_ROOT = ROOT / 'datasets'
OUT_DIR = DS_ROOT / 'qwen3-v11-without'
V10_DIR = ROOT / 'experiments/qwen3-lora-sft/sft_v10_m4_boost'
SRC_DIR = ROOT / 'experiments/qwen3-lora-sft/sft_v11_without'
MODEL_DIR = ROOT / 'models/Qwen3-1.7B-M4-merged'

sys.path.insert(0, str(V10_DIR))
from segmented_v10 import NAMES, TICKS, UNIT, SegmentedData  # noqa: E402

SEED = 20261218
TOTAL_ROWS = 9600
BATCH_SIZE = 32
NUM_BATCHES = TOTAL_ROWS // BATCH_SIZE  # 300
TARGET_SHARES = {'mt_real': 0.35, 'mt_targeted': 0.25, 'irrel_typed': 0.15, 'm4_replay': 0.25}

ALLOWED_REAL_KINDS = {
    'V3': {
        'feedback_change', 'dependent_chain', 'clarification', 'authorization_boundary',
        'parallel_write', 'idempotent_stop', 'reasonable_error', 'revision_recovery',
        'loop_correction', 'authorization_correction',
    },
    'V45': {'clarification', 'feedback', 'schema', 'parallel'},
    'ToolMind': {
        'multi_turn_call', 'clarification_or_unavailable', 'parallel',
        'dependent_call', 'nested_call', 'read_after_write', 'change_after_error',
    },
}


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(4194304), b''):
            h.update(b)
    return h.hexdigest()


def save_json(p: Path, obj):
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(p)


def encode_row(tok, x, max_think=None):
    p = x['prompt']
    y = x['completion'].rstrip('\n')
    a = tok.encode(p, add_special_tokens=False)
    b = tok.encode(y, add_special_tokens=False)
    if len(a) + len(b) > 16384 or len(b) > 1024 or len(b) < 2:
        return None
    if b[-1] != 151645 or a[-1] != 198:
        return None
    seg = bytearray([0]) * len(a)
    t = bytearray([2 if 151657 in b else 3]) * len(b)
    think_len = 0
    if 151667 in b or 151668 in b:
        if b[0] != 151667 or b.count(151667) != 1 or b.count(151668) != 1:
            return None
        end = b.index(151668)
        if end >= len(b) - 2:
            return None
        think_len = end - 1
        if max_think is not None and think_len > max_think:
            return None
        t[0] = 4
        t[end] = 4
        t[1:end] = bytes([6 if x['bucket'] == 'm4_replay' else 1]) * think_len
    t[-1] = 5
    seg.extend(t)
    m = {n: seg.count(i) for i, n in enumerate(NAMES)}
    raw_ticks = sum(k * m[n] for n, k in zip(NAMES, TICKS))
    if raw_ticks <= 0:
        return None
    m.update(total=len(seg), target=len(b), raw=raw_ticks, think_len=think_len)
    return x, np.asarray(a + b, dtype='<u4'), seg, m


def main():
    rng = random.Random(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    seen_ids = set()

    # 1. Targeted Multi-Turn error-fix (2,400 rows)
    mt_t_raw = [json.loads(l) for l in (SRC_DIR / 'mt_targeted.jsonl').open() if l.strip()]
    mt_t_enc = []
    for r in mt_t_raw:
        if r['id'] in seen_ids:
            continue
        e = encode_row(tok, r, max_think=200)
        if e is not None:
            seen_ids.add(r['id'])
            mt_t_enc.append(e)
    assert len(mt_t_enc) >= 2400, len(mt_t_enc)
    mt_t_enc = mt_t_enc[:2400]

    # 2. Irrelevance + Java/JS typed + Live string fidelity (1,440 rows)
    ir_raw = [json.loads(l) for l in (SRC_DIR / 'irrel_typed.jsonl').open() if l.strip()]
    ir_enc = []
    for r in ir_raw:
        if r['id'] in seen_ids:
            continue
        e = encode_row(tok, r, max_think=200)
        if e is not None:
            seen_ids.add(r['id'])
            ir_enc.append(e)
    assert len(ir_enc) >= 1440, len(ir_enc)
    ir_enc = ir_enc[:1440]

    # 3. Curated real concise Multi-Turn/State/ToolMind from v8a pool (3,360 rows, ZERO memory/web, think <= 300)
    by_src = collections.defaultdict(list)
    with (DS_ROOT / 'qwen3-feedback-sft-v8a/mix/pool.jsonl').open() as fp:
        for line in fp:
            grp = json.loads(line)
            for r in grp:
                src = r.get('source', grp[0].get('source', ''))
                kind = r.get('kind', '')
                if src in ALLOWED_REAL_KINDS and kind in ALLOWED_REAL_KINDS[src]:
                    by_src[src].append(dict(r, bucket='mt_real', source=f'real_{src}', kind=f'{src}_{kind}'))

    # Balanced quotas across V3 (1,360), V45 (1,200), ToolMind (800) = 3,360
    mt_real_enc = []
    for src, quota in [('V3', 1360), ('V45', 1200), ('ToolMind', 800)]:
        cands = by_src[src]
        rng.shuffle(cands)
        got = 0
        for r in cands:
            if got >= quota:
                break
            if r['id'] in seen_ids:
                continue
            e = encode_row(tok, r, max_think=300)
            if e is not None:
                seen_ids.add(r['id'])
                mt_real_enc.append(e)
                got += 1
        print(f'Loaded real_{src} concise rows: {got}/{quota}', flush=True)
        assert got == quota, (src, got, quota)
    assert len(mt_real_enc) == 3360

    # 4. Verified m4 self-distillation replay (2,400 rows, max 2 draws)
    rep_raw = [json.loads(l) for l in (V10_DIR / 'm4_replay.jsonl').open() if l.strip()]
    rng.shuffle(rep_raw)
    rep_enc = []
    for r in rep_raw:
        if r['id'] in seen_ids:
            continue
        e = encode_row(tok, r)
        if e is not None:
            seen_ids.add(r['id'])
            rep_enc.append(e)
    print(f'Loaded unique m4_replay rows: {len(rep_enc)}', flush=True)
    if len(rep_enc) >= 2400:
        rep_enc = rep_enc[:2400]
    else:
        assert len(rep_enc) >= 1800, len(rep_enc)
        extra_needed = 2400 - len(rep_enc)
        extras = rng.sample(rep_enc, extra_needed)
        for idx_e, (x, arr, seg, m) in enumerate(extras):
            x2 = dict(x, id=x['id'] + f'-dup{idx_e}')
            rep_enc.append((x2, arr, seg, dict(m)))
    assert len(rep_enc) == 2400

    all_rows = mt_real_enc + mt_t_enc + ir_enc + rep_enc
    assert len(all_rows) == TOTAL_ROWS

    # 5. Calibrate per-bucket factor so exact step-normalized gradient shares == 35% / 25% / 15% / 25%
    raw_by_b = collections.Counter()
    for z in all_rows:
        raw_by_b[z[0]['bucket']] += z[3]['raw']
    TARGET_MASS = int(960_000 * UNIT)
    for z in all_rows:
        b = z[0]['bucket']
        z[3]['factor'] = max(1, round(TARGET_MASS * TARGET_SHARES[b] / raw_by_b[b]))
    factors = [z[3]['factor'] for z in all_rows]
    print(f'Raw ticks by bucket: {dict(raw_by_b)} | factor min={min(factors)}, max={max(factors)}, ratio={max(factors)/min(factors):.2f}x', flush=True)

    # 6. Pack into 300 balanced batches of 32
    rng.shuffle(all_rows)
    all_rows.sort(key=lambda z: z[3]['raw'] * z[3]['factor'], reverse=True)
    batches = [[] for _ in range(NUM_BATCHES)]
    mass = [0] * NUM_BATCHES
    for start in range(0, TOTAL_ROWS, NUM_BATCHES):
        order = sorted(range(NUM_BATCHES), key=lambda i: (mass[i], rng.random()))
        chunk = all_rows[start:start + NUM_BATCHES]
        for bi, z in zip(order, chunk):
            batches[bi].append(z)
            mass[bi] += z[3]['raw'] * z[3]['factor']
    rng.shuffle(batches)

    # 7. Write binary dataset
    actual_share = collections.Counter()
    b_counts = collections.Counter()
    k_counts = collections.Counter()
    totals = collections.Counter()
    offset = mx_len = mx_tgt = 0

    with (OUT_DIR / 'ids.u32').open('wb') as f_ids, \
         (OUT_DIR / 'segments.u8').open('wb') as f_seg, \
         (OUT_DIR / 'index.jsonl').open('w') as f_idx:
        for batch in batches:
            assert len(batch) == BATCH_SIZE
            b_denom = sum(z[3]['raw'] * z[3]['factor'] for z in batch)
            rng.shuffle(batch)
            for z in batch:
                x, arr, seg, m = z
                actual_share[x['bucket']] += (m['raw'] * m['factor']) / b_denom / NUM_BATCHES
                b_counts[x['bucket']] += 1
                k_counts[x['kind']] += 1
                mx_len = max(mx_len, m['total'])
                mx_tgt = max(mx_tgt, m['target'])
                for k in (*NAMES, 'total', 'target'):
                    totals[k] += m[k]
                rec = dict(
                    id=x['id'],
                    source=x['source'],
                    bucket=x['bucket'],
                    kind=x['kind'],
                    group_id=x['group_id'],
                    offset=offset,
                    total=m['total'],
                    target=m['target'],
                    factor=m['factor'],
                    **{k: m[k] for k in NAMES},
                )
                f_idx.write(json.dumps(rec, separators=(',', ':')) + '\n')
                arr.tofile(f_ids)
                f_seg.write(seg)
                offset += m['total']

    shutil.copyfile(V10_DIR / 'segmented_v10.py', OUT_DIR / 'segmented_v10.py')

    # 8. Full readback verification
    ds = SegmentedData(OUT_DIR)
    assert len(ds) == TOTAL_ROWS and sum(ds.ticks(i) for i in range(len(ds))) == sum(mass)
    for i, r in enumerate(ds.rows):
        a = ds[i]
        p = r['prompt']
        assert a['input_ids'][-1].item() == 151645 and a['segments'][-1].item() == 5
        assert a['weight_ticks'].sum().item() == ds.ticks(i)
        assert a['labels'][:p].eq(-100).all()
        assert a['labels'][p:].eq(a['input_ids'][p:]).all()
        assert a['weight_ticks'][p:].min().item() > 0

    for b, tgt in TARGET_SHARES.items():
        assert abs(actual_share[b] - tgt) < 0.005, (b, actual_share[b], tgt)
    assert mx_len <= 16384 and mx_tgt <= 1024 and totals['total'] == offset

    save_json(OUT_DIR / 'tokens.json', dict(totals=dict(totals), base_model=str(MODEL_DIR)))
    save_json(
        OUT_DIR / 'supervision.json',
        dict(names=list(NAMES), weight_ticks=list(TICKS), weights={k: v / 20 for k, v in zip(NAMES, TICKS)}, unit=UNIT, max_seq_length=16384),
    )
    audit = dict(
        passed=True,
        time=now(),
        seed=SEED,
        rows=TOTAL_ROWS,
        batches=NUM_BATCHES,
        batch_size=BATCH_SIZE,
        bucket_rows=dict(b_counts),
        target_share=TARGET_SHARES,
        actual_share=dict(actual_share),
        factor_min=min(factors),
        factor_max=max(factors),
        global_ticks=sum(mass),
        weighted_tokens=sum(mass) / UNIT,
        max_length_measured=mx_len,
        max_target_measured=mx_tgt,
        totals=dict(totals),
        kinds=dict(k_counts),
    )
    save_json(OUT_DIR / 'audit.json', audit)
    save_json(
        OUT_DIR / 'complete.json',
        dict(sha256={f: sha(OUT_DIR / f) for f in ['index.jsonl', 'ids.u32', 'segments.u8', 'segmented_v10.py', 'tokens.json', 'supervision.json', 'audit.json']}),
    )
    print(now(), 'PASS qwen3-v11-without dataset build!', json.dumps(audit, indent=2), flush=True)


if __name__ == '__main__':
    main()
