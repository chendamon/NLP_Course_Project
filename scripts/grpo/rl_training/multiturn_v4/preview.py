"""Export replayed tool observations, including alternative plans, and a local sample viewer."""

import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "rl_data/multiturn_v4_src"))
from environment import Session, DATA, shown
from build_v4 import bucket


def file_rows(path):
    with path.open() as f:
        yield from map(json.loads, f)


def trace(t, r, other=False):
    # Record uncompressed service responses. This is never used as rollout input.
    ep = Session(t, None)
    rounds = []
    for j, seq in enumerate(r["turns"]):
        if other:
            seq = r["alternatives"].get(str(j), seq)
        turn = dict(request=t["turns"][j]["user"], exchanges=[], reply=seq[-1])
        if t["turns"][j].get("pause"):
            turn["pause"] = t["turns"][j]["pause"]
        elif j and t["turns"][j - 1].get("pause"):
            turn["resume"] = t["turns"][j - 1]["pause"]
        if j >= len(t["turns"]) - t.get("linked_tail", 0):
            turn["linked"] = True
        for text in seq:
            before = len(ep.log)
            ep.respond(text)
            for row in ep.log[before:]:
                turn["exchanges"].append(dict(call=row["call"], result=row["result"]))
        turn["changes"] = {k: ep.state[k] for k in t["turns"][j]["changed"]}
        rounds.append(turn)
    assert ep.success and ep.score() == 1
    return rounds


def build():
    cards = []
    for split in ["rl", "dev"]:
        refs = {r["id"]: r for r in file_rows(DATA / split / "reference.jsonl")}
        with (DATA / split / "trajectories.jsonl").open("w") as out:
            for t in file_rows(DATA / split / "tasks.jsonl"):
                m = t["kind"] == "multi"
                item = dict(
                    id=t["id"],
                    split=split,
                    domain=t.get("domain", ""),
                    mode=t["mode"],
                    family=t.get("family", bucket(t)),
                    tools=shown(t, 0),
                    group=t["group_id"],
                )
                if m:
                    r = refs[t["id"]]
                    item["path"] = trace(t, r)
                    if r["alternatives"]:
                        item["alt"] = trace(t, r, True)
                    out.write(
                        json.dumps(
                            {k: item[k] for k in ("id", "path", "alt") if k in item}, ensure_ascii=False
                        )
                        + "\n"
                    )
                else:
                    item["path"] = [
                        dict(
                            request=t["user"],
                            exchanges=[dict(call=c) for c in t["calls"]],
                            reply=t["answer"],
                        )
                    ]
                cards.append(item)
    cards.sort(
        key=lambda x: (
            x["split"] != "rl",
            x["family"] != "bridge",
            -max(len(e["exchanges"]) for e in x["path"]),
            x["mode"],
            x["id"],
        )
    )
    template = Path(__file__).with_suffix(".html").read_text()
    js = json.dumps(cards, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")
    (DATA / "preview.html").write_text(template.replace("/*DATA*/", js))
    print("Generated", len(cards), "cards")


if __name__ == "__main__":
    build()
