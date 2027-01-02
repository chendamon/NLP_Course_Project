"""Build and audit datasets/qwen3-v10-1-m4-boost (8,000 rows = 250 steps x 32).
Exact effective gradient share:
  - 30% Web Search + No-Snippet Fetch (2,400 rows, structured-format aware)
  - 35% Stateful Memory (KV/Vector/RecSum 2,400 + V3 core 400 = 2,800 rows, implicit multi-turn + JSON QA)
  - 35% m4 Self-Distillation Replay (2,800 rows, reusing verified m4_replay.jsonl)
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
OUT_DIR = DS_ROOT / 'qwen3-v10-1-m4-boost'
V10_DIR = ROOT / 'experiments/qwen3-lora-sft/sft_v10_m4_boost'
SRC_DIR = ROOT / 'experiments/qwen3-lora-sft/sft_v10_1'
MODEL_DIR = ROOT / 'models/Qwen3-1.7B-M4-merged'

sys.path.insert(0, str(V10_DIR))
from segmented_v10 import NAMES, TICKS, UNIT, SegmentedData  # noqa: E402

SEED = 20261217
TOTAL_ROWS = 8000
BATCH_SIZE = 32
NUM_BATCHES = TOTAL_ROWS // BATCH_SIZE  # 250
TARGET_SHARES = {'web_search': 0.30, 'memory': 0.35, 'm4_replay': 0.35}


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


def encode_row(tok, x):
    p = x['prompt']
    y = x['completion'].rstrip('\n')
    a = tok.encode(p, add_special_tokens=False)
    b = tok.encode(y, add_special_tokens=False)
    if len(a) + len(b) > 16384 or len(b) > 2048 or len(b) < 2:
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

    # 1. Load web_synth (2,400)
    web_raw = [json.loads(l) for l in (SRC_DIR / 'web_synth.jsonl').open() if l.strip()]
    web_enc = [e for r in web_raw if (e := encode_row(tok, r)) is not None]
    assert len(web_enc) >= 2400, len(web_enc)
    web_enc = web_enc[:2400]

    # 2. Load mem_synth (2,400) + V3 proven state-tracking core (400) = 2,800
    mem_raw = [json.loads(l) for l in (SRC_DIR / 'mem_synth.jsonl').open() if l.strip()]
    mem_enc = [e for r in mem_raw if (e := encode_row(tok, r)) is not None]
    assert len(mem_enc) >= 2400, len(mem_enc)
    mem_enc = mem_enc[:2400]

    v3_cands = []
    with (DS_ROOT / 'qwen3-feedback-sft-v8a/mix/pool.jsonl').open() as fp:
        for line in fp:
            grp = json.loads(line)
            if grp[0]['source'] == 'V3':
                for r in grp:
                    if r.get('kind') in ('feedback_change', 'dependent_chain', 'loop_correction', 'idempotent_stop', 'authorization_correction'):
                        r_copy = dict(r, bucket='memory', source='v3_state')
                        v3_cands.append(r_copy)
    rng.shuffle(v3_cands)
    v3_enc = []
    seen_ids = {z[0]['id'] for z in web_enc + mem_enc}
    for r in v3_cands:
        if len(v3_enc) >= 400:
            break
        if r['id'] in seen_ids:
            continue
        e = encode_row(tok, r)
        if e is not None:
            seen_ids.add(r['id'])
            v3_enc.append(e)
    assert len(v3_enc) == 400, len(v3_enc)
    mem_enc.extend(v3_enc)
    assert len(mem_enc) == 2800

    # 3. Load verified m4_replay (2,800: 2,177 unique + 623 balanced draws, max 2 draws/row)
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
    assert len(rep_enc) >= 1800, f'Too few m4_replay rows: {len(rep_enc)}'
    extra_needed = 2800 - len(rep_enc)
    extras = rng.sample(rep_enc, extra_needed)
    for idx_e, (x, arr, seg, m) in enumerate(extras):
        x2 = dict(x, id=x['id'] + f'-dup{idx_e}')
        rep_enc.append((x2, arr, seg, dict(m)))
    assert len(rep_enc) == 2800

    all_rows = web_enc + mem_enc + rep_enc
    assert len(all_rows) == TOTAL_ROWS

    # 4. Calibrate per-bucket factor so exact gradient shares == 30% / 35% / 35%
    raw_by_b = collections.Counter()
    for z in all_rows:
        raw_by_b[z[0]['bucket']] += z[3]['raw']
    TARGET_MASS = int(800_000 * UNIT)
    for z in all_rows:
        b = z[0]['bucket']
        z[3]['factor'] = max(1, round(TARGET_MASS * TARGET_SHARES[b] / raw_by_b[b]))
    factors = [z[3]['factor'] for z in all_rows]
    print(f'Raw ticks by bucket: {dict(raw_by_b)} | factor min={min(factors)}, max={max(factors)}, ratio={max(factors)/min(factors):.2f}x')

    # 5. Pack into 250 balanced batches of 32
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

    # 6. Write binary dataset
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

    # 7. Readback verification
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
    assert mx_len <= 16384 and mx_tgt <= 2048 and totals['total'] == offset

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
    print(now(), 'PASS qwen3-v10-1-m4-boost dataset build!', json.dumps(audit, indent=2), flush=True)


if __name__ == '__main__':
    main()
