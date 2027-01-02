"""Stratified task scheduling and end-to-end checkpoint selection."""

import math
import random
from collections import Counter, defaultdict


def bucket(row):
    if row["kind"] == "multi":
        return "multi"
    if row["mode"].startswith("parallel"):
        return "parallel"
    if row["mode"] in ("semantic", "no_call"):
        return row["mode"]
    return "ordinary"


def buckets(tasks):
    out = defaultdict(list)
    for task in tasks:
        out[bucket(task)].append(task)
    if set(out) != {"multi", "parallel", "semantic", "no_call", "ordinary"}:
        raise ValueError("Missing validation or training ability")
    return out


def schedule(pool, cfg, step, rank, g, retry):
    ordinal = (step * cfg["world_size"] + rank) * cfg["groups_per_rank"] + g
    ratio = cfg["retention_ratio"]
    count = math.floor(ordinal * ratio + 1e-9)
    if math.floor((ordinal + 1) * ratio + 1e-9) > count:
        name = ["parallel", "semantic", "no_call", "ordinary"][count % 4]
        offset = count // 4
    else:
        name = "multi"
        offset = ordinal - count
    tasks = pool[name]
    # Each attempt has its own deterministic permutation, including on resume.
    epoch, i = divmod(offset, len(tasks))
    order = list(range(len(tasks)))
    random.Random(f"{cfg['seed']}:{name}:{epoch}").shuffle(order)
    return tasks[order[(i + retry * 37) % len(tasks)]]


def validation_set(tasks, smoke=False):
    if not smoke:
        return tasks
    seen = set()
    subset = []
    for t in tasks:
        if bucket(t) in seen:
            continue
        subset.append(t)
        seen.add(bucket(t))
    return subset


def metrics(rows, step, smoke):
    pool = buckets(rows)
    rates = {name: sum(r["success"] for r in part) / len(part) for name, part in pool.items()}
    multi = pool["multi"]
    repeat = sum(r["repeats"] > 0 for r in multi) / len(multi)
    loops = sum(r["failure"] in ("repeat_loop", "step_limit") for r in multi) / len(multi)
    false_calls = sum(r["failure"] == "false_call" for r in pool["no_call"]) / len(pool["no_call"])
    # Score all skills, with a penalty for collapse in any single one.
    weights = dict(multi=0.4, parallel=0.2, semantic=0.15, ordinary=0.10, no_call=0.15)
    score = (
        0.8 * sum(weights[k] * v for k, v in rates.items())
        + 0.2 * min(rates.values())
        - 0.05 * repeat
        - 0.05 * loops
    )
    groups = defaultdict(list)
    for r in rows:
        groups[r.get("skill") or r["mode"]].append(r["success"])
    return dict(
        step=step,
        selection_score=score,
        success_rates=rates,
        repeat_rate=repeat,
        loop_rate=loops,
        false_call_rate=false_calls,
        passed=sum(r["success"] for r in rows),
        mode_success={k: sum(v) / len(v) for k, v in sorted(groups.items())},
        failure_counts=Counter(r["failure"] for r in rows if r["failure"]),
        tasks=len(rows),
        full_horizon=not smoke,
    )
