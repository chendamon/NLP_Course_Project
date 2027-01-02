"""Stage 2 of Full-Parameter Golden Mix SFT:
4-GPU DDP Full-Parameter BF16 training on Qwen3-1.7B Base (lr=3e-6, cosine, GBS=64, 192 steps).
Saves 4 full BF16 checkpoints at step 48, 96, 144, 192.
"""
import datetime
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

ROOT = Path(os.environ.get('PROJECT_ROOT', '.'))
OUT_DIR = ROOT / 'experiments/qwen3-lora-sft/full_ft_golden_sft'
TRAIN_DIR = OUT_DIR / 'train_run'
BASE_MODEL = str(ROOT / 'models/Qwen3-1.7B')

SEED = 20261230
LR = 3e-6
MIN_LR = 1e-7
GLOBAL_BATCH_SIZE = 64
MAX_STEPS = 192
SAVE_STEPS = [48, 96, 144, 192]


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')


def save_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(p)


def main():
    dist.init_process_group('nccl')
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')
    set_seed(SEED + rank)

    data = torch.load(OUT_DIR / 'golden_12k.pt', map_location='cpu', weights_only=False)
    if not data:
        raise ValueError('Empty training dataset loaded from golden_12k.pt')
    rng = random.Random(SEED)
    rng.shuffle(data)

    total_needed = MAX_STEPS * GLOBAL_BATCH_SIZE
    while len(data) < total_needed:
        extra = list(data)
        rng.shuffle(extra)
        data.extend(extra)
    data = data[:total_needed]

    if rank == 0:
        TRAIN_DIR.mkdir(parents=True, exist_ok=True)
        print(now(), f'Full-FT DDP starting: {len(data)} items, {MAX_STEPS} steps, GBS={GLOBAL_BATCH_SIZE}, lr={LR}', flush=True)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, local_files_only=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.to(device)
    ddp = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    opt = torch.optim.AdamW(ddp.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = max(8, int(MAX_STEPS * 0.1))

    per_rank_bs = GLOBAL_BATCH_SIZE // world
    t0 = time.time()
    history = []

    for step in range(1, MAX_STEPS + 1):
        if step <= warmup:
            cur_lr = LR * step / warmup
        else:
            prog = (step - warmup) / max(1, MAX_STEPS - warmup)
            cur_lr = MIN_LR + 0.5 * (LR - MIN_LR) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg['lr'] = cur_lr

        opt.zero_grad(set_to_none=True)
        batch_start = (step - 1) * GLOBAL_BATCH_SIZE
        my_slice = data[batch_start + rank * per_rank_bs : batch_start + (rank + 1) * per_rank_bs]

        # Precompute total weighted token count across all ranks for exact gradient normalization
        local_wsum = sum(float(item['c_w'].float().sum().item()) for item in my_slice)
        wsum_t = torch.tensor([local_wsum], dtype=torch.float64, device=device)
        dist.all_reduce(wsum_t, op=dist.ReduceOp.SUM)
        global_wsum = max(1.0, float(wsum_t.item()))

        step_loss_sum = 0.0
        for idx, item in enumerate(my_slice):
            inp = item['input_ids'].long().unsqueeze(0).to(device)
            p_len = int(item['p_len'])
            c_w = item['c_w'].float().to(device)
            c_len = c_w.numel()
            targets = inp[0, p_len : p_len + c_len]

            sync_ctx = ddp.no_sync() if (idx < len(my_slice) - 1) else torch.enable_grad()
            with sync_ctx:
                out = ddp(input_ids=inp, use_cache=False)
                logits = out.logits[0, p_len - 1 : p_len + c_len - 1, :].float()
                ce = F.cross_entropy(logits, targets, reduction='none')
                loss = (ce * c_w).sum() * (world / global_wsum)
                loss.backward()
                step_loss_sum += float((ce * c_w).sum().detach().item())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(ddp.parameters(), 1.0).item())
        opt.step()

        ls_t = torch.tensor([step_loss_sum], dtype=torch.float64, device=device)
        dist.all_reduce(ls_t, op=dist.ReduceOp.SUM)
        mean_loss = float(ls_t.item()) / global_wsum

        if rank == 0:
            rec = dict(step=step, lr=round(cur_lr, 8), loss=round(mean_loss, 4), grad_norm=round(grad_norm, 3), elapsed=round(time.time() - t0, 1))
            history.append(rec)
            if step % 12 == 0 or step in SAVE_STEPS:
                print(now(), f'step {step:03d}/{MAX_STEPS} | lr={cur_lr:.2e} | loss={mean_loss:.4f} | gnorm={grad_norm:.2f} | {time.time()-t0:.1f}s', flush=True)

        if step in SAVE_STEPS:
            dist.barrier()
            if rank == 0:
                ck_dir = TRAIN_DIR / 'checkpoints' / f'checkpoint-{step}'
                ck_dir.mkdir(parents=True, exist_ok=True)
                ddp.module.save_pretrained(str(ck_dir), safe_serialization=True)
                tok.save_pretrained(str(ck_dir))
                print(now(), f'Saved full BF16 checkpoint {ck_dir}', flush=True)
            dist.barrier()

    if rank == 0:
        save_json(TRAIN_DIR / 'complete.json', dict(checkpoints=SAVE_STEPS, history=history, elapsed=round(time.time() - t0, 1)))
        print(now(), 'STAGE 2 FULL-FT TRAINING COMPLETE!', flush=True)

    dist.destroy_process_group()


if __name__ == '__main__':
    main()
