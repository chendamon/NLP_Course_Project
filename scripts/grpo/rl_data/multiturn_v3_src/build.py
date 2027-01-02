"""Build the single_v3 retention mix and independent multi-turn worlds."""

import json, random, hashlib
from collections import Counter
from pathlib import Path
from world import SRC, ROOT, DATA, shown, Session, show
from scenes import make
from protocol import parse_output

FAMILIES = dict(basic=120, chain=240, information=160, tools=120, repair=90, long=80)


def bucket(t):
    if t["kind"] == "multi":
        return "multi"
    if t["mode"].startswith("parallel"):
        return "parallel"
    return t["mode"] if t["mode"] in ["semantic", "no_call"] else "ordinary"


def singles(split):
    src = SRC.parent / "tool_multiturn_v2"
    name = split + "/tasks.jsonl"
    assert (
        hashlib.sha256((src / name).read_bytes()).hexdigest()
        == json.loads((src / "protocol_validation.json").read_text())["data_sha256"][name]
    )
    allrows = [x for x in map(json.loads, (src / name).open()) if x["kind"] == "single"]
    if split == "dev":
        # Exclude natural examples inherited from single_v3 dev and all their descendants.
        old = {t["id"] for t in allrows if "source_id" in t}
        return [t for t in allrows if t["id"] not in old and not old.intersection(t.get("parents", []))]
    rng = random.Random(1042)
    rng.shuffle(allrows)
    neg = [t for t in allrows if t["mode"] == "no_call" and t.get("parents")][:10]
    ids = {t["parents"][0] for t in neg}
    selected = [
        t
        for t in allrows
        if t["mode"] == "paired_call"
        or bucket(t) == "parallel"
        or (t["mode"] == "no_call" and not t.get("parents"))
        or t["id"] in ids
    ]
    selected += (
        neg + [t for t in allrows if t["mode"] == "natural" and t["id"] not in ids][: 80 - len(ids)]
    )
    for skill, n in dict(
        city_alias=30, literal_code=20, boolean=25, unit=25, date=25, nested=25, literal=25, enum=25
    ).items():
        selected += [t for t in allrows if t.get("skill") == skill][:n]
    assert Counter(map(bucket, selected)) == dict(ordinary=220, parallel=240, semantic=200, no_call=150)
    return selected


def distribution(nums):
    return dict(sorted(Counter(nums).items()))


def generate(split):
    rng = random.Random("v3/lengths/" + split)
    for family, count in (FAMILIES.items() if split == "rl" else [("heldout", 128), ("dev_history", 32)]):
        lengths = [rng.choices([3, 4, 5, 6, 7], weights=[29, 34, 24, 9, 4])[0] for _ in range(count)]
        if family == "heldout":
            lengths = [rng.choice([4, 4, 5, 5, 6, 7]) for _ in range(count)]
        if family == "dev_history":
            lengths = [6, 7] * 16
        if family == "long":
            lengths = [5, 6, 7, 6, 5, 7, 6, 5, 6, 7] * (count // 10)
        if family in ("information", "tools"):
            # Match lengths across the four branches of each world.
            lengths = [lengths[i // 4] for i in range(count)]
        quota = dict(chain=100, basic=20, repair=26, long=14).get(family, 0)
        recovery = set(
            random.Random("v3/resume/" + family).sample(
                [i for i, n in enumerate(lengths) if n >= 4], quota
            )
        )
        if family == "heldout":
            for variant in (1, 2):
                recovery.update(
                    random.Random(f"v3/dev/middle/{variant}").sample(
                        [i for i, n in enumerate(lengths) if i % 4 == variant and n >= 5], 16
                    )
                )
        for i, n in enumerate(lengths):
            yield make(split, family, i, n, i in recovery)


def emit(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main():
    report = dict(
        version="multiturn_v3",
        revision="20261223-linked",
        benchmark_tasks_used=False,
        source="v2 screened retention subset and original simulated environments",
        splits={},
    )
    prev = set()
    for split in ("rl", "dev"):
        single = singles(split)
        multi, ref = map(list, zip(*generate(split)))
        rows = single + multi
        random.Random("v3/order/" + split).shuffle(rows)
        keys = {(k, x[k]) for x in rows for k in ("id", "group_id")} | {
            ("tool", z["name"].lower()) for x in rows for z in x["tools"]
        }
        assert prev.isdisjoint(keys), prev.intersection(keys)
        prev.update(keys)
        assert len(rows) == len({t["id"] for t in rows})
        starts = Counter(len(shown(t, 0)) for t in multi)
        turns = [len(t["turns"]) for t in multi]
        modes = Counter(t["mode"] for t in multi)
        peak = [max(len(seq) - 1 for seq in r["turns"]) for r in ref]
        pauses = Counter(n + 1 for t in multi for n, u in enumerate(t["turns"]) if u.get("pause"))
        resumed = Counter()
        for t, r in zip(multi, ref):
            for j, g in enumerate(t["turns"][:-1]):
                if g.get("pause") and len(r["turns"][j + 1]) > 1:
                    resumed[g["pause"]] += 1
                    break
        if split == "rl":
            assert sum(resumed.values()) == 320
            assert Counter(x["family"] for x in multi) == FAMILIES
            assert Counter(min(p, 3) for p in peak) == {1: 162, 2: 324, 3: 324}
            assert (min(starts), max(starts)) == (16, 35)
        stats = report["splits"][split] = dict(
            tasks=len(rows),
            groups=Counter(map(bucket, rows)),
            multi=len(multi),
            families=Counter(t["family"] for t in multi),
            modes=modes,
            domains=Counter(t["domain"] for t in multi),
            turns=distribution(turns),
            tools=starts,
            peak=distribution(peak),
            pauses=pauses,
            resumed_tasks=resumed,
            linked_tail_turns=sum(t.get("linked_tail", 0) for t in multi),
            linked_tail_tasks=sum(bool(t.get("linked_tail")) for t in multi),
            repeated_pauses=sum(
                any(g.get("pause") and y.get("pause") for g, y in zip(t["turns"], t["turns"][1:]))
                for t in multi
            ),
            mid_dialogue_recovery=sum(
                any(g.get("pause") and not y.get("pause") for g, y in zip(t["turns"][1:], t["turns"][2:]))
                for t in multi
            ),
            terminal_pauses=sum(bool(t["turns"][-1].get("pause")) for t in multi),
            alternative_paths=sum(bool(x["alternatives"]) for x in ref),
            calls=sum(t["budget"] for t in multi),
        )
        emit(DATA / split / "tasks.jsonl", rows)
        emit(DATA / split / "reference.jsonl", ref)
        print(split, stats)
    (DATA / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
