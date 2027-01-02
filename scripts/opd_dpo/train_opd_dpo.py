"""Stage 3 of Strong-Teacher On-Policy DPO:
4-GPU DDP DPO training on top of Qwen3-1.7B-M4-merged using qwen3.8-flash judged on-policy pairs.
Includes exact frozen m4 reference logprobs + gentle 0.05 NLL anchor on chosen to prevent drift.
"""
import datetime
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from peft import PeftModel
from safetensors.torch import load_file
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

ROOT = Path(os.environ.get('PROJECT_ROOT', '.'))
OPD_DIR = ROOT / 'experiments/qwen3-lora-sft/opd_m4_without'
TRAIN_DIR = OPD_DIR / 'train_run'
BASE_MODEL = str(ROOT / 'models/Qwen3-1.7B-M4-merged')
INIT_ADAPTER = str(ROOT / 'experiments/qwen3-lora-sft/toolmind-sft-02/step06/adapter-init')

SEED = 20261219
LR = 5e-6
BETA = 0.1
NLL_WEIGHT = 0.05
BATCH_SIZE = 32


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')


def save_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(p)


def frob_norm(ts, scale=2.0):
    a_keys = sorted(k for k in ts if '.lora_A.' in k)
    tot_sq = 0.0
    for ak in a_keys:
        bk = ak.replace('.lora_A.', '.lora_B.')
        A, B = ts[ak].float(), ts[bk].float()
        tot_sq += (scale ** 2) * float(((B.T @ B) * (A @ A.T)).sum().item())
    return math.sqrt(max(0.0, tot_sq))


def seq_logp_sum(model, p_ids, c_ids, dev):
    full = p_ids + c_ids
    ids = torch.tensor([full], dtype=torch.long, device=dev)
    start = len(p_ids) - 1
    out = model(input_ids=ids, use_cache=False, logits_to_keep=len(full) - start)
    logits = out.logits[0, :-1, :].float()
    target = ids[0, start + 1:]
    lp = F.log_softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return lp.sum(), len(c_ids)


def main():
    rank = int(os.environ['LOCAL_RANK'])
    world = int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(rank)
    dev = torch.device('cuda', rank)
    dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=12), device_id=dev)

    set_seed(SEED + rank)
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    raw = [json.loads(l) for l in (OPD_DIR / 'dpo_pairs.jsonl').open() if l.strip()]
    encoded = []
    for r in raw:
        p_ids = tok.encode(r['prompt'], add_special_tokens=False)
        w_ids = tok.encode(r['chosen'], add_special_tokens=False)
        l_ids = tok.encode(r['rejected'], add_special_tokens=False)
        if len(w_ids) < 2 or len(l_ids) < 2 or len(p_ids) + max(len(w_ids), len(l_ids)) > 16384:
            continue
        encoded.append(dict(id=r['id'], margin=r['margin'], p_ids=p_ids, w_ids=w_ids, l_ids=l_ids))

    rng = random.Random(SEED)
    rng.shuffle(encoded)
    n_keep = (len(encoded) // BATCH_SIZE) * BATCH_SIZE
    encoded = encoded[:n_keep]
    total_steps = n_keep // BATCH_SIZE
    assert total_steps >= 8, len(encoded)
    ckpt_steps = sorted({max(1, total_steps // 4), max(1, total_steps // 2), max(1, (3 * total_steps) // 4), total_steps})
    while len(ckpt_steps) < 4:
        for s in range(1, total_steps + 1):
            if s not in ckpt_steps:
                ckpt_steps.append(s)
                if len(ckpt_steps) == 4:
                    break
    ckpt_steps = sorted(ckpt_steps[:4])

    # 1. Precompute exact frozen m4 reference logprobs in parallel across 4 GPUs
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa'
    ).eval().to(dev)

    my_idx = list(range(rank, len(encoded), world))
    ref_local = {}
    with torch.no_grad():
        for i in my_idx:
            rw, _ = seq_logp_sum(base, encoded[i]['p_ids'], encoded[i]['w_ids'], dev)
            rl, _ = seq_logp_sum(base, encoded[i]['p_ids'], encoded[i]['l_ids'], dev)
            ref_local[i] = (float(rw.item()), float(rl.item()))
    gathered = [None] * world
    dist.all_gather_object(gathered, ref_local)
    ref_map = {}
    for d in gathered:
        ref_map.update(d)
    for i in range(len(encoded)):
        encoded[i]['ref_w'], encoded[i]['ref_l'] = ref_map[i]
    if rank == 0:
        print(now(), f'Precomputed frozen m4 ref logprobs for {len(encoded)} DPO pairs ({total_steps} steps, ckpts={ckpt_steps}).', flush=True)

    # 2. Wrap with fresh r=16 LoRA for DDP DPO training
    base.config.use_cache = False
    model = PeftModel.from_pretrained(
        base, INIT_ADAPTER, is_trainable=True, autocast_adapter_dtype=True, local_files_only=True
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train().to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    net = DDP(model, device_ids=[rank], output_device=rank, broadcast_buffers=False, find_unused_parameters=False, gradient_as_bucket_view=True)

    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01, foreach=False)
    warmup = max(2, total_steps // 10)

    def lr_fn(t):
        if t < warmup:
            return (t + 1) / warmup
        prog = min(1.0, (t - warmup + 1) / max(1, total_steps - warmup + 1))
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    norms = {}
    t_start = time.monotonic()

    per_gpu = BATCH_SIZE // world
    for step in range(1, total_steps + 1):
        t0 = time.monotonic()
        batch = encoded[(step - 1) * BATCH_SIZE : step * BATCH_SIZE]
        shard = batch[rank * per_gpu : (rank + 1) * per_gpu]
        opt.zero_grad(set_to_none=True)

        loss_acc = torch.zeros((), device=dev)
        acc_acc = torch.zeros((), device=dev)
        margin_acc = torch.zeros((), device=dev)

        for j, x in enumerate(shard):
            is_last = (j + 1 == len(shard))
            with net.no_sync() if not is_last else nullcontext():
                pw, nw = seq_logp_sum(net, x['p_ids'], x['w_ids'], dev)
                pl, _ = seq_logp_sum(net, x['p_ids'], x['l_ids'], dev)
                pi_diff = pw - pl
                ref_diff = x['ref_w'] - x['ref_l']
                logits = BETA * (pi_diff - ref_diff)
                dpo_loss = -F.logsigmoid(logits)
                nll_loss = -pw / nw
                loss = (dpo_loss + NLL_WEIGHT * nll_loss) / per_gpu
                loss.backward()

                loss_acc += (dpo_loss + NLL_WEIGHT * nll_loss).detach() / BATCH_SIZE
                acc_acc += (logits > 0).float().detach() / BATCH_SIZE
                margin_acc += logits.detach() / BATCH_SIZE

        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
        opt.step()
        sched.step()
        torch.cuda.synchronize()

        stats = torch.stack([loss_acc, acc_acc, margin_acc])
        dist.all_reduce(stats)
        g_loss, g_acc, g_margin = stats.tolist()

        if step in ckpt_steps:
            if rank == 0:
                croot = TRAIN_DIR / 'checkpoints'
                croot.mkdir(parents=True, exist_ok=True)
                dest = croot / f'checkpoint-{step}'
                net.module.save_pretrained(dest, safe_serialization=True, save_embedding_layers=False)
                ts = load_file(str(dest / 'adapter_model.safetensors'))
                fn = frob_norm(ts)
                norms[f'checkpoint-{step}'] = round(fn, 4)
                print(now(), f'[CKPT] saved checkpoint-{step} | ||DeltaW_inc||_F={fn:.4f} | reward_acc={g_acc:.3f} | margin={g_margin:.3f}', flush=True)
            dist.barrier()

        if rank == 0 and (step <= 3 or step % 5 == 0 or step == total_steps):
            rec = dict(
                step=step, total_steps=total_steps, loss=round(g_loss, 4),
                reward_acc=round(g_acc, 4), reward_margin=round(g_margin, 4),
                grad_norm=round(grad_norm, 4), lr=opt.param_groups[0]['lr'],
                sec=round(time.monotonic() - t0, 2), time=now(),
            )
            save_json(TRAIN_DIR / 'runtime_state.json', rec)
            print(rec, flush=True)

    if rank == 0:
        done = dict(
            status='complete',
            total_pairs=len(encoded),
            total_steps=total_steps,
            checkpoints=ckpt_steps,
            checkpoint_norms=norms,
            training_seconds=round(time.monotonic() - t_start, 1),
            finished=now(),
        )
        save_json(TRAIN_DIR / 'complete.json', done)
        print(now(), 'ON-POLICY DPO TRAINING COMPLETE:', json.dumps(done), flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
