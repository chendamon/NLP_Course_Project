"""Stage 1 of Full-Parameter Multi-Source Mix SFT:
Build 12,000-sample verified BFCL-excluded dataset directly mirroring m4's 3 parent sources + Base replay:
  - V3 (V3_core):   4,000 (33.3%)
  - V45 (V5 mix):   3,000 (25.0%, stratified across origins)
  - ToolMind:       2,715 (22.6%, all verified rows in v8a pool)
  - Base replay:    2,285 (19.0%, v8_base + V3_base + V6_original)
Pre-tokenize into compact .pt shards with segmented weights (think_body=0.05, action/delimiters/eos=1.00).
"""
import os
import collections
import datetime
import json
import random
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(os.environ.get('PROJECT_ROOT', '.'))
POOL_PATH = ROOT / 'datasets/qwen3-feedback-sft-v8a/mix/pool.jsonl'
BASE_MODEL = str(ROOT / 'models/Qwen3-1.7B')
OUT_DIR = ROOT / 'experiments/qwen3-lora-sft/full_ft_golden_sft'

SEED = 20261230
MAX_LEN = 4096
THINK_WEIGHT = 0.05
ACTION_WEIGHT = 1.00


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    by_src = collections.defaultdict(list)
    by_v45_origin = collections.defaultdict(list)

    # Optional BFCL decontamination guard when BFCL_DATA_DIR is provided
    bfcl_dir = os.environ.get('BFCL_DATA_DIR')
    is_leaked = None
    if bfcl_dir and Path(bfcl_dir).is_dir():
        from benchmark_guard import benchmark_guard
        is_leaked = benchmark_guard(bfcl_dir, audit_output_path=OUT_DIR / 'bfcl_guard_audit.json')

    # pool.jsonl stores a JSON list of records per line
    with POOL_PATH.open() as f:
        for line in f:
            parsed = json.loads(line)
            rows = parsed if isinstance(parsed, list) else [parsed]
            for r in rows:
                if is_leaked and is_leaked(r.get('prompt', '')):
                    continue
                src = r.get('source', '')
                if src == 'V3':
                    by_src['V3'].append(r)
                elif src == 'V45':
                    by_v45_origin[r.get('origin', 'other')].append(r)
                elif src == 'ToolMind':
                    by_src['ToolMind'].append(r)
                elif src == 'base':
                    by_src['base'].append(r)

    # Stratified sample 3,000 from V45 across its origins
    v45_total = sum(len(v) for v in by_v45_origin.values())
    v45_sel = []
    for orig, items in sorted(by_v45_origin.items()):
        rng.shuffle(items)
        q = max(1, round(3000 * len(items) / v45_total))
        v45_sel.extend(items[:q])
    rng.shuffle(v45_sel)
    v45_sel = v45_sel[:3000]

    for k in ('V3', 'ToolMind', 'base'):
        rng.shuffle(by_src[k])

    selected = (
        by_src['V3'][:4000]
        + v45_sel
        + by_src['ToolMind'][:2715]
        + by_src['base'][:2285]
    )
    rng.shuffle(selected)
    print(now(), f'Selected {len(selected)} raw rows (V3={min(4000, len(by_src["V3"]))}, V45={len(v45_sel)}, TM={min(2715, len(by_src["ToolMind"]))}, base={min(2285, len(by_src["base"]))})', flush=True)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    start_think_id = tok.encode('<think>', add_special_tokens=False)[-1]
    end_think_id = tok.encode('</think>', add_special_tokens=False)[-1]

    dataset = []
    skipped = 0
    src_kept = collections.Counter()
    for r in selected:
        p_ids = tok.encode(r['prompt'], add_special_tokens=False)
        c_ids = tok.encode(r['completion'], add_special_tokens=False)
        if len(c_ids) < 2 or len(p_ids) + len(c_ids) > MAX_LEN:
            skipped += 1
            continue
        # Segmented weights on completion tokens: inside <think>...</think> body -> 0.05, delimiters & action -> 1.00
        in_think = False
        c_w = []
        for tid in c_ids:
            if tid == start_think_id:
                c_w.append(ACTION_WEIGHT)
                in_think = True
            elif tid == end_think_id:
                c_w.append(ACTION_WEIGHT)
                in_think = False
            else:
                c_w.append(THINK_WEIGHT if in_think else ACTION_WEIGHT)

        full_ids = p_ids + c_ids
        dataset.append({
            'input_ids': torch.tensor(full_ids, dtype=torch.int32),
            'p_len': len(p_ids),
            'c_w': torch.tensor(c_w, dtype=torch.float16),
            'source': r['source'],
        })
        src_kept[r['source']] += 1

    out_pt = OUT_DIR / 'golden_12k.pt'
    torch.save(dataset, out_pt)
    meta = {
        'total_kept': len(dataset),
        'skipped': skipped,
        'by_source': dict(src_kept),
        'max_len': MAX_LEN,
        'think_weight': THINK_WEIGHT,
        'action_weight': ACTION_WEIGHT,
    }
    (OUT_DIR / 'data_meta.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(now(), 'STAGE 1 DATA READY:', json.dumps(meta), f'({out_pt.stat().st_size/1e6:.1f} MB)', flush=True)


if __name__ == '__main__':
    main()
