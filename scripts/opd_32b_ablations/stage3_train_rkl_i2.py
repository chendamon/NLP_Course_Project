"""Stage 3 of Qwen3-32B Top-32 Reverse-KL OPD:
4-GPU DDP LoRA training on Qwen3-1.7B-M4-merged minimizing segmented Top-32 Reverse-KL
against cached Qwen3-32B teacher distributions + gentle 0.05 m4 reference anchor.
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
from peft import PeftModel
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM, set_seed

ROOT = Path(os.environ.get('PROJECT_ROOT', '.'))
OPD_DIR = ROOT / 'experiments/qwen3-lora-sft/opd_32b_rkl_iter2'
TRAIN_DIR = OPD_DIR / 'train_run'
BASE_MODEL = os.path.join(os.environ.get('PROJECT_ROOT', '.'), 'models/Qwen3-1.7B-M4-RKL32B-iter1')
INIT_ADAPTER = str(ROOT / 'experiments/qwen3-lora-sft/toolmind-sft-02/step06/adapter-init')

SEED = 20261221
LR = 6e-6
REF_KL_WEIGHT = 0.08
GLOBAL_BATCH_SIZE = 64
MAX_STEPS = 30
SAVE_STEPS = [10, 15, 20, 30]


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')


def save_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(p)


def adapter_frob_norm(peft_model):
    sq = 0.0
    for name, mod in peft_model.named_modules():
        if hasattr(mod, 'lora_A') and hasattr(mod, 'lora_B') and 'default' in mod.lora_A:
            A = mod.lora_A['default'].weight.detach().float()
            B = mod.lora_B['default'].weight.detach().float()
            sc = mod.scaling['default']
            dw = (B @ A) * sc
            sq += float((dw * dw).sum().item())
    return math.sqrt(sq)


def main():
    dist.init_process_group('nccl')
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')
    set_seed(SEED + rank)

    raw_data = []
    for sh in [0, 1]:
        raw_data.extend(torch.load(OPD_DIR / f'teacher_topk_shard{sh}.pt', map_location='cpu', weights_only=False))
    # Teacher-PPL quality filtering: keep cleanest 80% lowest teacher_act_nll trajectories
    raw_data.sort(key=lambda x: x.get('teacher_act_nll', 0.0))
    keep_n = int(len(raw_data) * 0.80)
    cut_nll = raw_data[keep_n - 1].get('teacher_act_nll', 0.0) if keep_n > 0 else 0.0
    data = raw_data[:keep_n]
    if not data:
        raise ValueError(f'Empty training dataset after 80% Teacher-PPL filter (raw={len(raw_data)})')
    if rank == 0:
        print(now(), f'Teacher-PPL filter: kept {len(data)}/{len(raw_data)} (80%) trajectories with teacher_act_nll <= {cut_nll:.3f}', flush=True)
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
        print(now(), f'Loaded {len(data)} training items for {MAX_STEPS} steps (GBS={GLOBAL_BATCH_SIZE}, lr={LR})', flush=True)

    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, local_files_only=True)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model = PeftModel.from_pretrained(base, INIT_ADAPTER, is_trainable=True)
    model.to(device)
    ddp = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    opt = torch.optim.AdamW([p for p in ddp.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
    warmup = max(2, int(MAX_STEPS * 0.1))

    def get_lr(step):
        if step <= warmup:
            return LR * step / warmup
        prog = (step - warmup) / max(1, MAX_STEPS - warmup)
        return LR * 0.1 + 0.9 * LR * 0.5 * (1.0 + math.cos(math.pi * prog))

    per_rank_bs = GLOBAL_BATCH_SIZE // world
    t0 = time.time()
    metrics = []

    for step in range(1, MAX_STEPS + 1):
        cur_lr = get_lr(step)
        for pg in opt.param_groups:
            pg['lr'] = cur_lr
        opt.zero_grad(set_to_none=True)

        batch_start = (step - 1) * GLOBAL_BATCH_SIZE
        my_items = data[batch_start + rank * per_rank_bs : batch_start + (rank + 1) * per_rank_bs]

        step_rkl = 0.0
        step_ref = 0.0
        for i, item in enumerate(my_items):
            inp = item['input_ids'].unsqueeze(0).to(device=device, dtype=torch.long)
            p_len = item['p_len']
            c_len = item['c_len']
            t_ids = item['topk_ids'].to(device=device, dtype=torch.long)      # [c_len, 32]
            t_logp = item['topk_logp'].to(device=device, dtype=torch.float32)  # [c_len, 32]
            seg_w = item['seg_w'].to(device=device, dtype=torch.float32)       # [c_len]

            # Teacher Top-32 renormalized log-probs
            q_log = F.log_softmax(t_logp, dim=-1)

            # Frozen m4 reference logits on Top-32 support (no grad, zero extra VRAM)
            with torch.no_grad():
                with ddp.module.disable_adapter():
                    ref_h = ddp.module.base_model.model.model(input_ids=inp, use_cache=False).last_hidden_state
                    ref_logits = ddp.module.base_model.model.lm_head(ref_h[:, p_len - 1 : p_len + c_len - 1, :])[0].float()
                    ref_gather = ref_logits.gather(-1, t_ids)
                    ref_log = F.log_softmax(ref_gather, dim=-1)

            ctx = ddp.no_sync() if i < len(my_items) - 1 else torch.enable_grad()
            with ctx:
                stu_h = ddp(input_ids=inp, use_cache=False, output_hidden_states=False).logits
                stu_resp = stu_h[0, p_len - 1 : p_len + c_len - 1, :].float()  # [c_len, V]
                stu_gather = stu_resp.gather(-1, t_ids)                        # [c_len, 32]
                p_log = F.log_softmax(stu_gather, dim=-1)
                p_prob = p_log.exp()

                # Top-32 Reverse-KL: sum_j p(j) * (log p(j) - log q_32B(j))
                tok_rkl = (p_prob * (p_log - q_log)).sum(dim=-1)
                # Reference Reverse-KL anchor: sum_j p(j) * (log p(j) - log p_m4(j))
                tok_ref = (p_prob * (p_log - ref_log)).sum(dim=-1)

                w_sum = seg_w.sum().clamp_min(1.0)
                loss_rkl = (tok_rkl * seg_w).sum() / w_sum
                loss_ref = (tok_ref * seg_w).sum() / w_sum
                loss = (loss_rkl + REF_KL_WEIGHT * loss_ref) / len(my_items)
                loss.backward()

            step_rkl += float(loss_rkl.detach().item()) / len(my_items)
            step_ref += float(loss_ref.detach().item()) / len(my_items)

        torch.nn.utils.clip_grad_norm_(ddp.parameters(), 1.0)
        opt.step()

        t_stats = torch.tensor([step_rkl, step_ref], device=device)
        dist.all_reduce(t_stats, op=dist.ReduceOp.AVG)
        avg_rkl, avg_ref = float(t_stats[0].item()), float(t_stats[1].item())

        if rank == 0 and (step % 5 == 0 or step in SAVE_STEPS):
            nrm = adapter_frob_norm(ddp.module)
            print(now(), f'step {step:02d}/{MAX_STEPS} | lr={cur_lr:.2e} | rkl={avg_rkl:.4f} | ref_kl={avg_ref:.4f} | ||dW||_F={nrm:.4f} | {time.time()-t0:.1f}s', flush=True)
            metrics.append(dict(step=step, lr=cur_lr, rkl=avg_rkl, ref_kl=avg_ref, frob_norm=nrm))

        if step in SAVE_STEPS:
            dist.barrier()
            if rank == 0:
                ck_dir = TRAIN_DIR / f'checkpoints/checkpoint-{step}'
                ck_dir.mkdir(parents=True, exist_ok=True)
                ddp.module.save_pretrained(str(ck_dir))
                print(now(), f'Saved {ck_dir}', flush=True)
            dist.barrier()

    if rank == 0:
        save_json(TRAIN_DIR / 'complete.json', dict(
            finished=now(), checkpoints=SAVE_STEPS, elapsed_s=round(time.time() - t0, 1), metrics=metrics
        ))
        print(now(), 'STAGE 3 TRAINING COMPLETE!', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
