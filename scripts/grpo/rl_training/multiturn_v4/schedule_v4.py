"""Seeded group plan indexed by optimizer step, independent of rank timing or retry counts."""

import random
from collections import Counter, defaultdict
from functools import lru_cache
import policy

PHASES = ((14, 5, 1), (8, 7, 5), (4, 6, 10))
TIERS = ("bridge", "standard", "advanced")


def tier(row):
    if row["kind"] == "single":
        return policy.bucket(row)
    return {"chain": "advanced", "long": "advanced", "bridge": "bridge"}.get(row["family"], "standard")


def pools(rows):
    out = defaultdict(list)
    for row in rows:
        out[tier(row)].append(row)
    # Keep the same two neighboring task indices for every matched world.
    for i in range(0, len(out["bridge"]), 6):
        pair = out["bridge"][i : i + 6]
        assert len({t["group_id"] for t in pair}) == 1 and [t["mode"] for t in pair[:2]] == [
            "serial",
            "independent",
        ]
    return out


def phase(cfg, step):
    return min(2, (3 * step) // cfg["course_steps"])


@lru_cache(None)
def cycle(weights):
    used = Counter()
    order = []
    for j in range(1, sum(weights) + 1):
        name = max(range(3), key=lambda i: j * weights[i] - sum(weights) * used[i])
        order.append(TIERS[name])
        used[name] += 1
    return order


@lru_cache(None)
def plan(steps, world, course, profile):
    counts = Counter()
    arr = []
    # Same 50% retention positions and single-task order as experiment A.
    for i in range(steps * world):
        block = min(2, 3 * (i // world) // course)
        if i % 2:
            name = ("parallel", "semantic", "no_call", "ordinary")[(i // 2) % 4]
        else:
            if profile == "fixed":
                name = cycle((26, 18, 16))[(i // 2) % 60]
            else:
                name = cycle(PHASES[block])[counts[block] % 20]
            counts[block] += 1
        arr.append((name, counts[name]))
        counts[name] += 1
    return arr


@lru_cache(None)
def perm(seed, name, epoch, size):
    order = list(range(size))
    rng = random.Random(f"{seed}:{name}:{epoch}")
    if name == "bridge":
        # Keep serial/parallel pairs adjacent and rotate the other four modes across sites.
        sites = list(range(size // 6))
        rng.shuffle(sites)
        return [
            6 * sites[(i + (0 if mode < 2 else 9 * (mode - 1))) % len(sites)] + mode
            for i in range(len(sites))
            for mode in range(6)
        ]
    rng.shuffle(order)
    return order


def schedule(pool, cfg, step, rank, retry=0):
    n = cfg["world_size"]
    name, offset = plan(cfg["steps"], n, cfg["course_steps"], cfg["sampling"])[step * n + rank]
    source = pool[name]
    epoch, i = divmod(offset, len(source))
    order = perm(cfg["seed"], name, epoch, len(source))
    # Use the opposite part of the permutation on backfill, not the next scheduled question.
    return source[order[(i + (len(source) // 2) * retry) % len(source)]]
