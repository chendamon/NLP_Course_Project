#!/usr/bin/env python3
"""SFT and window-based GRPO with real tool execution and synchronous data parallel updates.
Uses verl's GRPO advantage and KL implementations; does not flatten rewritten histories.
"""

import argparse
import contextlib
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time
import uuid
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer
from core import (
    ROOT,
    SRC,
    HFSampler,
    collect,
    grpo_advantages,
    window_objective,
    token_logprobs,
    sft_indices,
    render,
)
from policy import buckets, schedule, validation_set, metrics as score_validation
from sft_dataset import DecisionSFTDataset

STOP = False


def stop_handler(*_):
    global STOP
    STOP = True


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def append_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(value, ensure_ascii=False) + "\n")
        f.flush()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).open() if line.strip()]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def gather_objects(obj, world):
    if world == 1:
        return [obj]
    result = [None] * world
    dist.all_gather_object(result, obj)
    return result


def any_stop(device, world):
    t = torch.tensor(int(STOP), device=device)
    if world > 1:
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


def sync_grads(model, world):
    # Variable episode/window counts across ranks prohibit per-window DDP collectives.
    # Exactly one ordered reduction per parameter after local accumulation.
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        if world > 1:
            dist.all_reduce(p.grad)
            p.grad.div_(world)


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(),
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])


def save_checkpoint(model, tokenizer, optimizer, cfg, step, rank, world, best):
    output = Path(cfg["output"])
    final = output / "checkpoints" / f"step_{step:06d}"
    states = gather_objects(rng_state(), world)
    if rank == 0:
        if not final.exists():
            tmp = final.with_name(final.name + ".tmp-" + uuid.uuid4().hex)
            (tmp / "hf").mkdir(parents=True)
            # Keep full precision master weights for exact optimizer continuation.
            model.save_pretrained(tmp / "hf", safe_serialization=True, max_shard_size="2GB")
            tokenizer.save_pretrained(tmp / "hf")
            torch.save(
                {
                    "optimizer": optimizer.state_dict(),
                    "rng_states": states,
                    "step": step,
                    "world_size": world,
                    "fingerprint": cfg["fingerprint"],
                    "best_validation": best,
                    "reference_model": cfg.get("reference_model"),
                },
                tmp / "trainer.pt",
            )
            atomic_json(
                tmp / "complete.json",
                {
                    "step": step,
                    "stage": cfg["stage"],
                    "fingerprint": cfg["fingerprint"],
                    "utc": datetime.now(timezone.utc).isoformat(),
                },
            )
            tmp.rename(final)
        atomic_json(
            output / "latest.json", {"step": step, "checkpoint": str(final), "hf_model": str(final / "hf")}
        )
        print(f"Checkpoint committed: {final}", flush=True)
    if world > 1:
        dist.barrier()
    return final


def update_status(cfg, step, state, **extra):
    atomic_json(
        Path(cfg["output"]) / "status.json",
        {
            "stage": cfg["stage"],
            "status": state,
            "completed_steps": step,
            "utc": datetime.now(timezone.utc).isoformat(),
            **extra,
        },
    )


def validate(model, tok, sampler, tasks, cfg, step, rank, world):
    saved = rng_state()
    local = []
    model.eval()
    try:
        for i in range(rank, len(tasks), world):
            if STOP:
                break
            seed_all(cfg["seed"] + 700000 + i)
            result = collect(tasks[i], tok, sampler, cfg, greedy=True, stop=lambda: STOP)
            result["outputs"] = [w["text"] for w in result.pop("windows")]
            append_json(Path(cfg["output"]) / "validation" / f"step_{step:06d}_rank{rank}.jsonl", result)
            local.append({k: v for k, v in result.items() if k not in ["outputs", "trace"]})
    finally:
        restore_rng(saved)
    rows = [r for part in gather_objects(local, world) for r in part]
    if any_stop(sampler.device, world):
        return None
    assert len(rows) == len(tasks) == len({r["task_id"] for r in rows})
    scores = score_validation(rows, step, cfg["smoke"])
    if rank == 0:
        append_json(Path(cfg["output"]) / "validation_metrics.jsonl", scores)
        print("VALIDATION " + json.dumps(scores), flush=True)
    return scores


def summarize_training(results, world):
    brief = [
        {k: r[k] for k in ["kind", "reward", "success", "steps", "failure"]}
        | {"tokens": sum(len(w["response_ids"]) for w in r["windows"])}
        for r in results
    ]
    rows = [r for part in gather_objects(brief, world) for r in part]
    return {
        "episodes": len(rows),
        "reward_mean": float(np.mean([r["reward"] for r in rows])),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "assistant_tokens": sum(r["tokens"] for r in rows),
        "mean_steps": float(np.mean([r["steps"] for r in rows])),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(minutes=60))
    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)
    seed_all(cfg["seed"] + rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    output = Path(cfg["output"])
    output.mkdir(parents=True, exist_ok=True)
    resume = Path(cfg["resume_checkpoint"]) if cfg.get("resume_checkpoint") else None
    actor_path = str(resume / "hf") if resume else cfg["model"]
    tok = AutoTokenizer.from_pretrained(actor_path, local_files_only=True)
    actor = AutoModelForCausalLM.from_pretrained(
        actor_path, torch_dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    ).to(device)
    if actor.config.model_type != "qwen3" or actor.config.attention_dropout != 0:
        raise ValueError("This exact-context implementation requires Qwen3 with dropout=0")
    actor.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    actor.config.use_cache = False
    optimizer = torch.optim.AdamW(actor.parameters(), lr=cfg["lr"], weight_decay=0, foreach=False)
    step = 0
    best = None
    resume_rng = None
    if resume:
        state = torch.load(resume / "trainer.pt", map_location="cpu", weights_only=False)
        if state["world_size"] != world or state["fingerprint"] != cfg["fingerprint"]:
            raise ValueError("Resume configuration/data/code/world size mismatch")
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        best = state["best_validation"]
        resume_rng = state["rng_states"][rank]
        del state
    ref = None
    dataset = None
    data = Path(cfg["data"])
    if cfg["stage"] == "rl":
        ref = (
            AutoModelForCausalLM.from_pretrained(
                cfg["reference_model"],
                torch_dtype=torch.float32,
                attn_implementation="sdpa",
                local_files_only=True,
            )
            .to(device)
            .eval()
        )
        ref.requires_grad_(False)
        pool = buckets(read_jsonl(data / "rl/tasks.jsonl"))
    else:
        dataset = DecisionSFTDataset(str(data / "sft/train.parquet"), tok, {"max_length": 14336})
    sampler = HFSampler(actor, tok, device, cfg["max_new_tokens"])
    tasks = validation_set(read_jsonl(data / "dev/tasks.jsonl"), cfg["smoke"])
    evaluate = lambda n: validate(actor, tok, sampler, tasks, cfg, n, rank, world)
    if resume_rng is not None:
        restore_rng(resume_rng)
    if rank == 0:
        update_status(cfg, step, "running", world_size=world)
    if cfg["val_before_train"] and not resume:
        baseline = evaluate(step)
        if baseline and cfg["stage"] == "sft":
            best = {"step": 0, "score": baseline["selection_score"], "metrics": baseline}
            if rank == 0:
                atomic_json(output / "best.json", {**best, "hf_model": cfg["model"]})
    if any_stop(device, world):
        if rank == 0:
            update_status(cfg, step, "interrupted")
        return
    while step < cfg["steps"]:
        if any_stop(device, world):
            break
        start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        for g in optimizer.param_groups:
            g["lr"] = cfg["lr"] * min(1.0, (step + 1) / max(1, cfg["warmup_steps"]))
        diagnostics = {"policy_loss": 0.0, "kl": 0.0, "clip_fraction": 0.0, "old_recompute_max_abs": 0.0}
        if cfg["stage"] == "sft":
            actor.train()
            local_batch = cfg["batch_size"] // world
            indices = sft_indices(len(dataset), step, world, rank, local_batch, cfg["seed"])
            if cfg["smoke"]:
                modes = [
                    "parallel",
                    "semantic",
                    "long_context",
                    "clarify",
                    "tool_restore",
                    "repair",
                    "no_call",
                    "batch",
                ]
                indices = []
                for j0 in range(local_batch):
                    mode = modes[(step * world + rank + j0) % len(modes)]
                    candidates = [
                        i for i, j in enumerate(dataset.indices) if dataset.rows[j]["mode"] == mode
                    ]
                    indices.append(
                        max(candidates, key=lambda i: dataset.rows[dataset.indices[i]]["prompt_tokens"])
                        if mode == "long_context"
                        else candidates[0]
                    )
            rows = [dataset.rows[dataset.indices[i]] for i in indices]
            prepared = [
                (
                    tok.encode(render(tok, r["prompt_messages"]), add_special_tokens=False),
                    tok.encode(r["response"] + tok.eos_token, add_special_tokens=False),
                )
                for r in rows
            ]
            token_total = sum(len(b) for a, b in prepared)
            total = torch.tensor(token_total, dtype=torch.float64, device=device)
            if world > 1:
                dist.all_reduce(total)
            for a, b in prepared:
                if len(a) + len(b) > 14336:
                    raise ValueError("SFT sequence exceeds configured bound")
                nll = -token_logprobs(actor, a, b, device).mean()
                loss = nll / local_batch
                diagnostics["policy_loss"] += float(loss.detach())
                loss.backward()
            longest = torch.tensor(max(len(a) + len(b) for a, b in prepared), device=device)
            if world > 1:
                dist.all_reduce(longest, op=dist.ReduceOp.MAX)
            metrics = {
                "sft_windows": cfg["batch_size"],
                "assistant_tokens": int(total),
                "max_sequence_tokens": int(longest),
            }
        else:
            results = []
            group_ids = []
            attempts = []
            for g in range(cfg["groups_per_rank"]):
                gid = f"{step}:{rank}:{g}"
                for attempt in range(cfg["resample"] + 1):
                    row = schedule(pool, cfg, step, rank, g, attempt)
                    candidates = []
                    for k in range(cfg["rollouts"]):
                        if STOP:
                            break
                        seed_all(cfg["seed"] + step * 1000003 + rank * 10007 + g * 101 + attempt * 7919 + k)
                        r = collect(row, tok, sampler, cfg, stop=lambda: STOP)
                        r.update(group_id=gid, rollout_index=k, optimizer_step=step + 1, attempt=attempt)
                        candidates.append(r)
                    if STOP:
                        break
                    rewards = [r["reward"] for r in candidates]
                    flat = len(set(rewards)) == 1
                    attempts.append(flat)
                    append_json(
                        output / "sampling" / f"rank{rank}.jsonl",
                        dict(
                            step=step + 1,
                            group=gid,
                            task=row["id"],
                            mode=row["mode"],
                            attempt=attempt,
                            rewards=rewards,
                            selected=not flat or attempt == cfg["resample"],
                        ),
                    )
                    if not flat or attempt == cfg["resample"]:
                        results.extend(candidates)
                        group_ids.extend([gid] * len(candidates))
                        break
            if any_stop(device, world):
                break
            assert len(results) == cfg["groups_per_rank"] * cfg["rollouts"]
            advantages = grpo_advantages([r["reward"] for r in results], group_ids)
            for r, adv in zip(results, advantages):
                r["advantage"] = adv
                append_json(output / "rollouts" / f"step_{step+1:06d}_rank{rank}.jsonl", r)
            actor.train()
            for r, adv in zip(results, advantages):
                count = sum(len(w["response_ids"]) for w in r["windows"])
                for w in r["windows"]:
                    if not w["response_ids"]:
                        continue
                    old = torch.tensor(w["old_logprobs"], device=device, dtype=torch.float32)
                    with torch.no_grad():
                        reference = token_logprobs(ref, w["prompt_ids"], w["response_ids"], device)
                    current = token_logprobs(actor, w["prompt_ids"], w["response_ids"], device)
                    loss, details = window_objective(
                        current,
                        old,
                        reference,
                        adv,
                        count,
                        1 / len(results),
                        cfg["clip_ratio"],
                        cfg["kl_coef"],
                    )
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite GRPO objective")
                    loss.backward()
                    for key, value in details.items():
                        diagnostics[key] = (
                            max(diagnostics[key], value)
                            if key == "old_recompute_max_abs"
                            else diagnostics[key] + value
                        )
            metrics = summarize_training(results, world)
            trials = [x for a in gather_objects(attempts, world) for x in a]
            metrics.update(sampled_groups=len(trials), raw_zero_variance_fraction=sum(trials) / len(trials))
            zero_groups = sum(
                len({r["reward"] for r in results if r["group_id"] == gid}) == 1 for gid in set(group_ids)
            )
            zs = torch.tensor(zero_groups, device=device)
            if world > 1:
                dist.all_reduce(zs)
            metrics["zero_variance_group_fraction"] = float(zs) / (world * cfg["groups_per_rank"])
        sync_grads(actor, world)
        norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg["grad_clip"])
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite gradients")
        probe = dict(actor.named_parameters())["model.norm.weight"]
        before = probe.detach().clone()
        optimizer.step()
        delta = float((probe.detach() - before).abs().max())
        step += 1
        probes = gather_objects(hashlib.sha256(probe.detach().cpu().numpy().tobytes()).hexdigest(), world)
        if len(set(probes)) != 1:
            raise RuntimeError("Ranks diverged after synchronized optimizer update")
        metrics["ranks_synchronized"] = True
        ds = gather_objects(diagnostics, world)
        merged = {
            k: (max(d[k] for d in ds) if k == "old_recompute_max_abs" else sum(d[k] for d in ds) / world)
            for k in diagnostics
        }
        metrics.update(
            step=step,
            lr=optimizer.param_groups[0]["lr"],
            grad_norm=float(norm),
            norm_weight_delta=delta,
            update_seconds=time.monotonic() - start,
            **merged,
        )
        peaks = gather_objects(torch.cuda.max_memory_allocated(device) / 1024**3, world)
        metrics["peak_allocated_gib"] = max(peaks)
        if rank == 0:
            append_json(output / "metrics.jsonl", metrics)
            print("TRAIN " + json.dumps(metrics), flush=True)
            update_status(cfg, step, "running", last_metrics=metrics)
        validation = None
        milestone = step in cfg["milestones"]
        if cfg["val_every"] > 0 and (milestone or step % cfg["val_every"] == 0 or step == cfg["steps"]):
            validation = evaluate(step)
        if validation is not None:
            score = validation["selection_score"]
            if best is None or score > best["score"]:
                best = {"step": step, "score": score, "metrics": validation}
                cp = save_checkpoint(actor, tok, optimizer, cfg, step, rank, world, best)
                if rank == 0:
                    atomic_json(output / "best.json", {"checkpoint": str(cp), **best})
        if step == 1 or milestone or step % cfg["save_every"] == 0 or step == cfg["steps"]:
            save_checkpoint(actor, tok, optimizer, cfg, step, rank, world, best)
        if any_stop(device, world):
            break
    if any_stop(device, world):
        # A committed checkpoint, never partial rollouts/gradients, is the resume boundary.
        if step:
            save_checkpoint(actor, tok, optimizer, cfg, step, rank, world, best)
        if rank == 0:
            update_status(cfg, step, "interrupted")
    else:
        if step:
            save_checkpoint(actor, tok, optimizer, cfg, step, rank, world, best)
        if rank == 0:
            update_status(cfg, step, "complete", best_validation=best)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
