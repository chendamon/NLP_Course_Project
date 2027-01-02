"""V9-R1 2-GPU DDP worker with global segment-weighted causal loss (thinking masked on external ToolMind)."""
import collections
import datetime
import json
import math
import os
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM, set_seed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from launch_v9 import D, DATA, now, read, save, sha  # noqa: E402

c = read(D / 'config.json')
assert sha(HERE / 'train_v9.py') == c['worker_sha256'] and sha(DATA / 'segmented_v9.py') == c['supervision_sha256']
sys.path.insert(0, str(DATA))
from segmented_v9 import SegmentedData, TICKS, causal_loss  # noqa: E402

rank = int(os.environ['LOCAL_RANK'])
world = c['world_size']
dev = torch.device('cuda', rank)


def report(status, step=0, **kw):
    if rank == 0:
        obj = dict(status=status, time=now(), step=step, total_steps=c['steps'], **kw)
        save(D / 'runtime_state.json', obj)
        if step < 3 or step % 10 == 0 or status != 'training':
            print(obj, flush=True)


def gather(x):
    a = [None] * world
    dist.all_gather_object(a, x)
    return a


def schedule(ds, batch):
    cost = [0] * world
    shards = [[] for _ in cost]

    def size(i):
        return ds.rows[i]['total']

    for i in sorted(batch, key=size, reverse=True):
        n = size(i)
        r = min(range(world), key=lambda x: cost[x])
        shards[r].append(i)
        cost[r] += n * (1 + n / 16384) + ds.rows[i]['target']
    assert all(shards) and sorted(sum(shards, [])) == sorted(batch)

    def micros(shard):
        out = []
        part = []
        for i in shard:
            more = part + [i]
            n = max(map(size, more))
            start = min(ds.rows[j]['prompt'] for j in more) - 1
            if part and (
                len(more) > c['max_examples_per_microbatch']
                or n * len(more) > c['padded_tokens_per_microbatch']
                or (n - start) * len(more) > c['logit_tokens_per_microbatch']
            ):
                out.append(part)
                part = []
            part.append(i)
        return out + [part]

    return [micros(s) for s in shards]


def trainable():
    base = AutoModelForCausalLM.from_pretrained(
        c['base'], local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa'
    )
    base.config.use_cache = False
    path = Path(c['adapter'])
    assert sha(path / 'adapter_model.safetensors') == c['adapter_sha256']
    model = PeftModel.from_pretrained(
        base, str(path), is_trainable=True, autocast_adapter_dtype=True, local_files_only=True
    )
    state = load_file(str(path / 'adapter_model.safetensors'))
    live = get_peft_model_state_dict(model)
    assert len(live) == 392 and state.keys() == live.keys() and all(torch.equal(v, live[k]) for k, v in state.items())
    assert all(torch.count_nonzero(v) == 0 for k, v in state.items() if 'lora_B' in k)
    assert all(
        ('lora_' in k and p.dtype == torch.float32) if p.requires_grad else p.dtype == torch.bfloat16
        for k, p in model.named_parameters()
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train().to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == 17432576
    return (
        DDP(
            model,
            device_ids=[rank],
            output_device=rank,
            broadcast_buffers=False,
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
        ),
        params,
    )


def backward(model, ds, parts, denom):
    acc = torch.zeros((), device=dev)
    for j, part in enumerate(parts):
        xs = [ds[i] for i in part]

        def pad(k, v):
            return torch.nn.utils.rnn.pad_sequence([x[k] for x in xs], batch_first=True, padding_value=v).to(dev)

        ids = pad('input_ids', 151643)
        labels = pad('labels', -100)
        ticks = pad('weight_ticks', 0)
        lens = torch.tensor([ds.rows[i]['total'] for i in part], device=dev)
        mask = (torch.arange(ids.size(1), device=dev)[None, :] < lens[:, None]).long()
        start = min(ds.rows[i]['prompt'] for i in part) - 1
        assert start >= 0 and ids.size(1) <= c['max_seq_length']
        with model.no_sync() if j + 1 < len(parts) else nullcontext():
            out = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=ids.size(1) - start)
            loss = causal_loss(out.logits, labels[:, start:], ticks[:, start:], denom, world)
            acc += loss.detach()
            loss.backward()
            del loss, out
    dist.all_reduce(acc)
    val = acc.item() / world
    assert math.isfinite(val)
    return val


def frob_norm_from_state(ts, scale=2.0):
    # Compute ||Delta W||_F = sqrt(sum_l ||(alpha/r) * B_l @ A_l||_F^2)
    a_keys = sorted(k for k in ts if '.lora_A.' in k)
    tot_sq = 0.0
    for ak in a_keys:
        bk = ak.replace('.lora_A.', '.lora_B.')
        A = ts[ak].float()
        B = ts[bk].float()
        # ||B @ A||_F^2 = tr((B^T B) (A A^T)) -> O(r^2 * d)
        btb = B.T @ B
        aat = A @ A.T
        tot_sq += (scale ** 2) * float((btb * aat).sum().item())
    return math.sqrt(max(0.0, tot_sq))


def checkpoint(net, opt, sched, step, n, norms_dict):
    states = gather(dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(dev)))
    if rank == 0:
        root = D / 'checkpoints'
        root.mkdir(exist_ok=True)
        dest = root / f'checkpoint-{step}'
        tmp = root / f'.partial-{step}'
        tmp.mkdir()
        net.module.save_pretrained(tmp, safe_serialization=True, save_embedding_layers=False)
        ts = load_file(str(tmp / 'adapter_model.safetensors'))
        assert len(ts) == 392 and all(v.isfinite().all() for v in ts.values())
        assert any(v.count_nonzero() > 0 for k, v in ts.items() if 'lora_B' in k)
        fnorm = frob_norm_from_state(ts, scale=c['alpha'] / c['rank'])
        norms_dict[f'checkpoint-{step}'] = round(fnorm, 4)
        save(D / 'checkpoint_norms.json', norms_dict)
        torch.save(
            dict(optimizer=opt.state_dict(), scheduler=sched.state_dict(), step=step, examples=n, rng=states),
            tmp / 'training_state.pt',
        )
        save(
            tmp / 'trainer_state.json',
            dict(
                global_step=step,
                epoch=n / c['rows'],
                examples=n,
                delta_w_frob=round(fnorm, 4),
                config_sha256=sha(D / 'config.json'),
                time=now(),
            ),
        )
        save(tmp / 'hashes.json', {p.name: sha(p) for p in tmp.iterdir() if p.is_file()})
        tmp.rename(dest)
        print(f'[CKPT] saved checkpoint-{step} | ||Delta W||_F = {fnorm:.4f}', flush=True)
    dist.barrier()


def run():
    set_seed(c['seed'])
    assert list(TICKS) == c['weight_ticks'] and sha(D / 'batches.json') == c['batches_sha256']
    rows = SegmentedData(DATA)
    batches = read(D / 'batches.json')
    assert len(batches) == c['steps'] and sum(rows.ticks(i) for i in range(len(rows))) == c['global_ticks']
    assert len(rows) == c['rows'] and c['epochs'] == 1
    assert sorted(i for b in batches for i in b) == list(range(len(rows)))
    assert sum(r['total'] for r in rows.rows) == c['input_tokens']
    assert sum(r['target'] for r in rows.rows) == c['supervised_tokens']

    layouts = [schedule(rows, b) for b in batches]
    report('loading_adapter')
    net, params = trainable()

    report('preflight')
    set_seed(c['seed'] + rank)
    probe = [max(range(len(rows)), key=lambda i: rows.rows[i][key]) for key in ('total', 'target')]
    torch.cuda.reset_peak_memory_stats()
    loss = backward(net, rows, [[i] for i in probe], world * sum(rows.ticks(i) for i in probe))
    flat = torch.cat([p.grad.reshape(-1) for p in params])
    norm = flat.norm().item()
    assert 0 < norm < math.inf
    peer = flat.clone()
    dist.broadcast(peer, 0)
    assert torch.equal(flat, peer)
    del flat, peer
    net.zero_grad(set_to_none=True)
    probes = gather(
        dict(
            rank=rank,
            gpu=c['gpu_indices'][rank],
            uuid=str(torch.cuda.get_device_properties(rank).uuid),
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            grad_norm=norm,
        )
    )
    if rank == 0:
        save(
            D / 'preflight.json',
            dict(
                passed=True,
                devices=probes,
                identical_gradients=True,
                loss=loss,
                optimizer_steps=0,
                probe_lengths=[(rows.rows[i]['total'], rows.rows[i]['target']) for i in probe],
                adapter_tensors_verified=392,
                microbatch_histogram=collections.Counter(len(p) for layout in layouts for shard in layout for p in shard),
                config_sha256=sha(D / 'config.json'),
                time=now(),
            ),
        )
        print('PRECHECK PASSED', probes, flush=True)
    dist.barrier()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    set_seed(c['seed'] + rank)
    opt = torch.optim.AdamW(params, lr=c['learning_rate'], weight_decay=c['weight_decay'], foreach=False)

    def lr_factor(t):
        if t < c['warmup_steps']:
            return (t + 1) / c['warmup_steps']
        progress = min(1.0, (t - c['warmup_steps'] + 1) / (c['steps'] - c['warmup_steps'] + 1))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    start = time.monotonic()
    n = inp = targets = weights = 0
    step_times = []
    saved = []
    norms_dict = {}
    report('training', started=now(), examples=0)

    for step, (batch, layout) in enumerate(zip(batches, layouts), 1):
        t0 = time.monotonic()
        denom = sum(rows.ticks(i) for i in batch)
        opt.zero_grad(set_to_none=True)
        lr = opt.param_groups[0]['lr']
        loss = backward(net, rows, layout[rank], denom)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, c['clip_grad_norm'], error_if_nonfinite=True))
        opt.step()
        sched.step()
        torch.cuda.synchronize()
        perf = torch.tensor(
            [
                time.monotonic() - t0,
                torch.cuda.max_memory_allocated() / 2**30,
                torch.cuda.max_memory_reserved() / 2**30,
            ],
            device=dev,
        )
        dist.all_reduce(perf, op=dist.ReduceOp.MAX)
        seconds, peak, reserved = perf.tolist()
        n += len(batch)
        weights += denom
        inp += sum(rows.rows[i]['total'] for i in batch)
        targets += sum(rows.rows[i]['target'] for i in batch)
        if step == 1:
            delta = sum(p.detach().float().norm().item() for k, p in net.module.named_parameters() if 'lora_B' in k)
            assert 0 < delta < math.inf
            if rank == 0:
                save(D / 'first_update.json', dict(step=1, lr=lr, gradient_norm=grad_norm, lora_B_norm_sum=delta))
        if step in c['checkpoints']:
            checkpoint(net, opt, sched, step, n, norms_dict)
            saved.append(step)
        if rank == 0:
            step_times.append(seconds)
            with (D / 'metrics.jsonl').open('a') as f:
                f.write(
                    json.dumps(
                        dict(
                            step=step,
                            time=now(),
                            examples=len(batch),
                            loss=loss,
                            grad_norm=grad_norm,
                            lr=lr,
                            seconds=seconds,
                            ticks=denom,
                            peak_gib=peak,
                            tokens=sum(rows.rows[i]['total'] for i in batch),
                        ),
                        allow_nan=False,
                    )
                    + '\n'
                )
            report(
                'training',
                step,
                examples=n,
                input_tokens=inp,
                supervised_tokens=targets,
                weight_ticks=weights,
                loss=loss,
                grad_norm=grad_norm,
                lr=lr,
                epoch=n / len(rows),
                elapsed_s=time.monotonic() - start,
                seconds_per_step_recent=sum(step_times[-20:]) / len(step_times[-20:]),
                peak_allocated_gib=peak,
                peak_reserved_gib=reserved,
                checkpoints=saved,
                checkpoint_norms=norms_dict,
            )

    assert (n, inp, targets, weights, saved) == (
        c['rows'],
        c['input_tokens'],
        c['supervised_tokens'],
        c['global_ticks'],
        c['checkpoints'],
    )
    if rank == 0:
        done = dict(
            step=step,
            examples=n,
            input_tokens=inp,
            supervised_tokens=targets,
            weight_ticks=weights,
            checkpoints=saved,
            checkpoint_norms=norms_dict,
            finished=now(),
            training_seconds=time.monotonic() - start,
            config_sha256=sha(D / 'config.json'),
            metrics_sha256=sha(D / 'metrics.jsonl'),
        )
        save(D / 'complete.json', done)
        report('completed', **done)
    dist.barrier()


if __name__ == '__main__':
    try:
        assert int(os.environ['WORLD_SIZE']) == world == torch.cuda.device_count() and int(os.environ['RANK']) == rank
        torch.cuda.set_device(rank)
        uuid = str(torch.cuda.get_device_properties(rank).uuid)
        assert uuid.lower().removeprefix('gpu-') == c['gpu_uuids'][rank].lower().removeprefix('gpu-'), uuid
        assert torch.cuda.is_bf16_supported()
        torch.cuda.set_per_process_memory_fraction(0.95, rank)
        dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=12), device_id=dev)
        run()
    except BaseException:
        save(D / f'error-{rank}.json', dict(time=now(), error=traceback.format_exc()))
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
