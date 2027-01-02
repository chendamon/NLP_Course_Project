"""Stage 2 of Qwen3-32B Top-32 Reverse-KL OPD:
Run 2 parallel workers (worker 0 on GPUs 4,5; worker 1 on GPUs 6,7), each loading Qwen3-32B BF16
with device_map='auto' (~33 GB/GPU) and extracting exact Top-32 token IDs + logprobs on assistant tokens only.
"""
import argparse
import datetime
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(os.environ.get('PROJECT_ROOT', '.'))
OPD_DIR = ROOT / 'experiments/qwen3-lora-sft/opd_32b_rkl_iter2'
TEACHER_DIR = str(ROOT / 'models/Qwen3-32B')
TOP_K = 32
MAX_TOTAL_LEN = 6144
THINK_WEIGHT = 0.20
ACTION_WEIGHT = 1.00


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rank', type=int, required=True)
    ap.add_argument('--world', type=int, default=2)
    args = ap.parse_args()

    rows = [json.loads(l) for l in (OPD_DIR / 'rollouts.jsonl').open() if l.strip()]
    my_rows = rows[args.rank::args.world]
    print(now(), f'[Worker {args.rank}] Loading Qwen3-32B BF16 for {len(my_rows)} trajectories...', flush=True)

    tok = AutoTokenizer.from_pretrained(TEACHER_DIR, local_files_only=True)
    end_think_id = tok.encode('</think>', add_special_tokens=False)[-1]

    model = AutoModelForCausalLM.from_pretrained(
        TEACHER_DIR,
        torch_dtype=torch.bfloat16,
        device_map='auto',
        local_files_only=True,
    )
    model.eval()
    first_dev = next(model.parameters()).device
    lm_head_dev = model.lm_head.weight.device
    print(now(), f'[Worker {args.rank}] Qwen3-32B ready (input_dev={first_dev}, lm_head_dev={lm_head_dev})', flush=True)

    t0 = time.time()
    cached = []
    skipped = 0
    for idx, r in enumerate(my_rows):
        p_ids = tok.encode(r['prompt'], add_special_tokens=False)
        c_ids = tok.encode(r['completion'], add_special_tokens=False)
        if len(c_ids) < 6 or len(p_ids) + len(c_ids) > MAX_TOTAL_LEN:
            skipped += 1
            continue
        full = p_ids + c_ids
        p_len = len(p_ids)
        c_len = len(c_ids)

        # Build segment weights: 0.20 inside <think>...</think>, 1.00 on </think> + tool_call/answer
        seg_w = []
        after_think = False
        for tid in c_ids:
            if tid == end_think_id:
                after_think = True
                seg_w.append(ACTION_WEIGHT)
            else:
                seg_w.append(ACTION_WEIGHT if after_think else THINK_WEIGHT)

        inp = torch.tensor([full], dtype=torch.long, device=first_dev)
        with torch.no_grad():
            hidden = model.model(input_ids=inp, use_cache=False).last_hidden_state
            # Slice ONLY positions predicting c_ids[0..c_len-1]
            resp_h = hidden[:, p_len - 1 : p_len + c_len - 1, :].to(lm_head_dev)
            logits = model.lm_head(resp_h).float()  # [1, c_len, V]
            logp = F.log_softmax(logits, dim=-1)
            vals, ids = torch.topk(logp, k=TOP_K, dim=-1)  # [1, c_len, 32]
            c_t = torch.tensor(c_ids, dtype=torch.long, device=lm_head_dev)
            tok_nll = -logp[0].gather(-1, c_t.unsqueeze(-1)).squeeze(-1)  # [c_len]
            sw_t = torch.tensor(seg_w, dtype=torch.float32, device=lm_head_dev)
            act_mask = sw_t > 0.5
            act_nll = float(tok_nll[act_mask].mean().item()) if act_mask.any() else float(tok_nll.mean().item())
            all_nll = float(tok_nll.mean().item())

        cached.append(dict(
            id=r['id'],
            bucket=r['bucket'],
            input_ids=torch.tensor(full, dtype=torch.int32),
            p_len=p_len,
            c_len=c_len,
            topk_ids=ids[0].to(torch.int32).cpu(),
            topk_logp=vals[0].to(torch.float16).cpu(),
            seg_w=torch.tensor(seg_w, dtype=torch.float16),
            teacher_act_nll=act_nll,
            teacher_all_nll=all_nll,
        ))
        del inp, hidden, resp_h, logits, logp, vals, ids

        if (idx + 1) % 100 == 0 or (idx + 1) == len(my_rows):
            rate = (idx + 1) / max(1e-3, time.time() - t0)
            print(now(), f'[Worker {args.rank}] {idx+1}/{len(my_rows)} scored ({len(cached)} kept, {skipped} skipped, {rate:.2f} seq/s)', flush=True)

    out_pt = OPD_DIR / f'teacher_topk_shard{args.rank}.pt'
    torch.save(cached, out_pt)
    print(now(), f'[Worker {args.rank}] Saved {len(cached)} Top-32 tensors to {out_pt} ({out_pt.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
