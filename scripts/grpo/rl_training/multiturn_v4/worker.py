"""V4 GRPO worker. Reuse the historical optimizer checkpoint format and token loss."""

import argparse, hashlib, json, os, signal, time
from pathlib import Path
from datetime import timedelta
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer
from learning import collect, assign, priority, needs_retry, validation as score_validation, rates
from schedule_v4 import schedule, phase, pools
from core import HFSampler, token_logprobs, window_objective
import train as shared
from train import (
    seed_all,
    atomic_json,
    append_json,
    read_jsonl,
    save_checkpoint,
    rng_state,
    restore_rng,
    stop_handler,
    gather_objects,
    any_stop,
    sync_grads,
    summarize_training,
    update_status,
)
from policy import validation_set


def validate(model, tok, sampler, tasks, cfg, step, rank, world):
    saved = rng_state()
    local = []
    model.eval()
    try:
        for i in range(rank, len(tasks), world):
            if shared.STOP:
                break
            seed_all(cfg["seed"] + 700000 + i)
            result = collect(tasks[i], tok, sampler, cfg, greedy=True, stop=lambda: shared.STOP)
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


def sample_group(pool, cfg, step, rank, tok, sampler):
    gid = f"{step}:{rank}:0"
    trials = []
    best = None
    for attempt in range(cfg["resample"] + 1):
        row = schedule(pool, cfg, step, rank, attempt)
        candidates = []
        for k in range(cfg["rollouts"]):
            if shared.STOP:
                return [], {}
            seed_all(cfg["seed"] + step * 1000003 + rank * 10007 + attempt * 7919 + k)
            r = collect(row, tok, sampler, cfg, stop=lambda: shared.STOP)
            r.update(group_id=gid, rollout_index=k, optimizer_step=step + 1, attempt=attempt)
            candidates.append(r)
        stats = assign(candidates, cfg["reward"])
        trials.append(
            dict(
                step=step + 1,
                group=gid,
                task=row["id"],
                mode=row["mode"],
                attempt=attempt,
                phase=phase(cfg, step) + 1,
                rewards=[r["reward"] for r in candidates],
                **stats,
            )
        )
        if (
            best is None
            or stats["kind"] == "single"
            or cfg["reward"] == "outcome"
            or priority(stats) > priority(best[0])
        ):
            best = stats, candidates, attempt
        if not needs_retry(stats, cfg):
            break
    for item in trials:
        append_json(
            Path(cfg["output"]) / "sampling" / f"rank{rank}.jsonl",
            dict(item, selected=item["attempt"] == best[2]),
        )
    return best[1], dict(best[0], attempts=len(trials), flat_attempts=sum(t["flat"] for t in trials))


def accumulate(r, actor, ref, device, cfg, diagnostics):
    windows = [w for w in r["windows"] if w["response_ids"]]
    # Equal decision weights keep verbose deliberation from drowning out a short correct call.
    count = sum(len(w["response_ids"]) for w in windows)
    staged = r["kind"] == "multi" and cfg["reward"] == "staged"
    for w in windows:
        old = torch.tensor(w["old_logprobs"], device=device, dtype=torch.float32)
        with torch.no_grad():
            reference = token_logprobs(ref, w["prompt_ids"], w["response_ids"], device)
        current = token_logprobs(actor, w["prompt_ids"], w["response_ids"], device)
        denom = len(w["response_ids"]) * len(windows) if staged else count
        loss, details = window_objective(
            current,
            old,
            reference,
            w["advantage"],
            denom,
            1 / cfg["rollouts"],
            cfg["clip_ratio"],
            cfg["kl_coef"],
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite objective")
        loss.backward()
        for k, v in details.items():
            diagnostics[k] = (
                max(diagnostics[k], v) if k == "old_recompute_max_abs" else diagnostics[k] + v
            )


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
    data = Path(cfg["data"])
    pool = pools(read_jsonl(data / "rl/tasks.jsonl"))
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
    sampler = HFSampler(actor, tok, device, cfg["max_new_tokens"])
    dev = read_jsonl(data / "dev/tasks.jsonl")
    tasks = validation_set(dev, cfg["smoke"])
    if cfg["smoke"]:
        tasks += [
            next(r for r in dev if r["mode"] == m)
            for m in (
                "serial",
                "independent",
                "restore_booking",
                "ask_quantity",
                "cursor_pair",
                "remember_id",
            )
        ]
    evaluate = lambda n: validate(actor, tok, sampler, tasks, cfg, n, rank, world)
    if resume_rng is not None:
        restore_rng(resume_rng)
    if rank == 0:
        update_status(cfg, step, "running", world_size=world)
    if cfg["val_before_train"] and not resume:
        evaluate(step)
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
        results, info = sample_group(pool, cfg, step, rank, tok, sampler)
        if any_stop(device, world):
            break
        assert len(results) == cfg["rollouts"]
        for r in results:
            append_json(output / "rollouts" / f"step_{step+1:06d}_rank{rank}.jsonl", r)
        actor.train()
        for r in results:
            accumulate(r, actor, ref, device, cfg, diagnostics)
        metrics = summarize_training(results, world)
        group_stats = gather_objects(info, world)
        multi = [s for s in group_stats if s["kind"] == "multi"]
        metrics.update(
            phase=phase(cfg, step) + 1,
            sampled_groups=sum(s["attempts"] for s in group_stats),
            raw_zero_variance_fraction=sum(s["flat_attempts"] for s in group_stats)
            / sum(s["attempts"] for s in group_stats),
            zero_variance_group_fraction=sum(s["flat"] for s in group_stats) / world,
            multi_groups=len(multi),
            multi={
                k: sum(s[k] for s in multi)
                for k in [
                    "mixed",
                    "all_failed",
                    "active",
                    "wins",
                    "positive",
                    "positive_unverified",
                    "positive_no_progress",
                    "truncated",
                    "dependency_errors",
                ]
            },
            multi_reward_mean=sum(s["mean_reward"] for s in multi) / len(multi) if multi else None,
        )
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
