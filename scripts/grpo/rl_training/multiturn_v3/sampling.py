"""Two deterministic schedules. The control delegates entirely to the historical policy."""

from collections import Counter
import random
import policy

WEIGHTS = {"multi": 65, "parallel": 12, "semantic": 9, "ordinary": 8, "no_call": 6}


def cycle():
    counts = Counter()
    order = []
    for n in range(1, 101):
        b = max(WEIGHTS, key=lambda k: n * WEIGHTS[k] - 100 * counts[k])
        order.append((b, counts[b]))
        counts[b] += 1
    assert counts == WEIGHTS
    return order


CYCLE = cycle()


def schedule(pool, cfg, step, rank, g, retry):
    if cfg["sampling"] == "control":
        return policy.schedule(pool, cfg, step, rank, g, retry)
    if cfg["sampling"] != "focus":
        raise ValueError("Unknown schedule")
    ordinal = (step * cfg["world_size"] + rank) * cfg["groups_per_rank"] + g
    block, pos = divmod(ordinal, 100)
    name, index = CYCLE[pos]
    tasks = pool[name]
    epoch, i = divmod(block * WEIGHTS[name] + index, len(tasks))
    order = list(range(len(tasks)))
    random.Random(f"{cfg['seed']}:{name}:{epoch}").shuffle(order)
    return tasks[order[(i + 37 * retry) % len(tasks)]]
