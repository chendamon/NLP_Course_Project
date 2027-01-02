"""Keep all v3 rows and add independently generated paired worlds. No benchmark examples."""

import json, hashlib, random
from collections import Counter
from environment import DATA, V3, shown, show
from scenes import Scene, uid


def bucket(row):
    if row["kind"] == "multi":
        return "multi"
    mode = row["mode"]
    return (
        "parallel"
        if mode.startswith("parallel")
        else mode if mode in ("semantic", "no_call") else "ordinary"
    )


def emit(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


from world import DATA as PRIOR

DOMAINS = {
    "rl": [
        ("orchard_lot", "harvest", "crate"),
        ("rail_terminal", "departure", "seat"),
        ("fabric_mill", "weave", "roll"),
        ("solar_farm", "output", "module"),
        ("marina", "berth", "dock"),
        ("telecom", "plan", "line"),
        ("sports_center", "session", "pass"),
        ("bakery", "production", "tray"),
        ("nursery_site", "stock", "tree"),
        ("parcel_hub", "dispatch", "parcel"),
    ],
    "dev": [
        ("observatory", "viewing", "telescope"),
        ("ice_rink", "skating", "skate"),
        ("recording_room", "recording", "microphone"),
        ("bike_station", "rental", "bicycle"),
    ],
}
MODES = ["serial", "independent", "remember_id", "ask_quantity", "restore_booking", "cursor_pair"]


def make(split, i, mode):
    domain, item, unit = DOMAINS[split][i % len(DOMAINS[split])]
    s = Scene(split, "bridge", i, mode, domain, 3)
    # Shared world seed makes the serial/independent pair use the exact same catalog and records.
    r = s.r
    site = s.title
    code = s.ref("LOC")
    other = s.ref("ALT")
    qty = r.randint(2, 8)
    first = s.ref("PG")
    second = s.ref("PG")
    ack = s.ref("TX")
    assert first != second
    s.init(reserved=0, confirmation="")
    find = s.add(
        "locate_" + domain,
        "Look up a "
        + domain.replace("_", " ")
        + " by its full display name. Returns its current site identifier.",
        dict(name=site),
        dict(site_id=code),
        proof=["find", code],
    )

    def check(ref, num):
        return s.add(
            item + "_availability",
            "Read the available "
            + unit
            + " count using the exact site identifier. Display names are not identifiers.",
            dict(site_id=ref),
            dict(available=num),
            proof=["availability", ref],
        )

    live = check(code, qty + 4)
    other_call = check(other, qty + 2)
    book = s.add(
        "reserve_" + unit + "s",
        "Reserve a quantity at an active site. Returns a confirmation code.",
        dict(site_id=code, quantity=qty),
        dict(ok=True, confirmation=ack, quantity="$state:reserved"),
        when={"reserved": 0},
        dynamic=["quantity"],
        updates=dict(reserved="$arg:quantity", confirmation=ack),
    )
    verify = s.add(
        "check_" + item + "_reservation",
        "Read a committed reservation by confirmation code.",
        dict(confirmation=ack),
        dict(quantity="$state:reserved", site_id=code),
        proof=["verify", ack],
        when={"confirmation": ack},
    )

    def page(key, nxt):
        return s.add(
            item + "_log",
            "Read one entry by exact key. Follow next_key to retrieve the following entry.",
            dict(key=key),
            dict(next_key=nxt, site_id=code, available=qty + 4),
            proof=["page", key],
        )

    p1 = page(first, second)
    p2 = page(second, "end")
    s.distract(domain, "name", site)
    place = dict(reserved=qty, confirmation=ack)
    text = f"Reserved {qty}. Confirmation {ack}."
    question = f"Reserve {qty} {unit}s at that site."
    if s.dev:
        question = f"Put {qty} {unit}s on hold at the location from the last request."

    def confirm():
        s.turn(
            "Check the quantity against the confirmation you received.",
            [verify],
            f"{qty} units on file.",
            reads=[["verify", ack]],
        )

    label = domain.replace("_", " ")
    if mode == "serial":
        q = r.choice(
            [
                f"Find the site ID for {label} {site} and check its available {unit} count.",
                f"How many {unit}s are available at {site}? Resolve the {label} name to its ID first.",
            ]
        )
        if s.dev:
            q = f"Using the directory entry for {site}, report its code and the number of {unit}s still free."
        s.turn(
            q,
            [find, live],
            f"{code} has {qty+4} available.",
            reads=[["find", code], ["availability", code]],
        )
        s.turn(question, [book], text, place)
        confirm()
    elif mode == "independent":
        q = r.choice(
            [
                f"Check {unit} availability at both sites {code} and {other}.",
                f"How many {unit}s are available at {other} and {code}? Check both sites.",
            ]
        )
        if s.dev:
            q = f"Compare the remaining {unit} capacity of {other} with that of {code}."
        s.turn(
            q,
            [live, other_call],
            f"{code} has {qty+4}, {other} has {qty+2}.",
            reads=[["availability", code], ["availability", other]],
        )
        s.alt["0"] = s.trace[0]
        s.trace[0] = [show([live, other_call]), s.trace[0][-1]]
        s.turn(f"Reserve {qty} {unit}s at the site with more available.", [book], text, place)
        confirm()
    elif mode == "cursor_pair":
        s.turn(
            (
                f"Check {item} entry {first} and its immediate successor. Give me the site ID."
                if s.dev
                else f"Read two consecutive {item} log entries starting at {first}. Which site are they for?"
            ),
            [p1, p2],
            f"Both are for {code}.",
            reads=[["page", first], ["page", second]],
        )
        s.turn(question, [book], text, place)
        confirm()
    elif mode == "remember_id":
        s.turn(
            f"Find the site code for {label} {site}.", [find], f"It is {code}.", reads=[["find", code]]
        )
        s.turn(
            f"Check available {unit}s there.",
            [live],
            f"{qty+4} are available.",
            reads=[["availability", code]],
        )
        s.turn(question, [book], text, place)
    else:
        s.turn(
            f"Resolve {site} to its current {label} site ID.",
            [find],
            f"The code is {code}.",
            reads=[["find", code]],
        )
        if mode == "ask_quantity":
            s.turn(
                f"Reserve my preferred number of {unit}s there. I haven't specified how many yet.",
                [],
                f"How many {unit}s do you want?",
                pause="clarify",
            )
            s.turn(f"{qty}, please.", [book], text, place)
        else:
            s.withheld(book)
            s.turn(question, [], "The reservation service is unavailable.", pause="tool_restore")
            s.turn(s.release(book), [book], text, place, release=[book["name"]])
    # Keep the shared catalog order independent of the prompt variant.
    s.r = random.Random(s.gid + "/catalog")
    t, r = s.finish()
    # Budget counts actual service calls, not assistant messages.
    if mode == "independent":
        t["budget"] += 1
    return t, r


def main():
    audit = json.loads((PRIOR / "protocol_validation.json").read_text())
    assert audit["status"] == "passed"
    for path, digest in audit["data_sha256"].items():
        assert hashlib.sha256((PRIOR / path).read_bytes()).hexdigest() == digest
    report = dict(version="multiturn_v4", base="20261223-linked", splits={}, benchmark_tasks_used=False)
    seen = set()
    for split, count in [("rl", 50), ("dev", 16)]:
        rows, refs = [
            list(map(json.loads, (PRIOR / split / f"{k}.jsonl").open())) for k in ("tasks", "reference")
        ]
        for i in range(count):
            variants = [make(split, i, m) for m in MODES]
            assert variants[0][0]["tools"] == variants[1][0]["tools"]
            for t, r in variants:
                rows.append(t)
                refs.append(r)
        assert len(rows) == len({t["id"] for t in rows})
        tags = {k for t in rows for k in (t["id"], t["group_id"])} | {
            u["name"] for t in rows for u in t["tools"]
        }
        assert not seen.intersection(tags)
        seen.update(tags)
        multi = [t for t in rows if t["kind"] == "multi"]
        assert all(16 <= len(shown(t, 0)) <= len(t["tools"]) <= 35 for t in multi)
        report["splits"][split] = dict(
            tasks=len(rows),
            groups=Counter(map(bucket, rows)),
            families=Counter(t["family"] for t in multi),
            bridge_modes=Counter(t["mode"] for t in multi if t["family"] == "bridge"),
            domains=sorted({t["domain"] for t in multi}),
        )
        emit(DATA / split / "tasks.jsonl", rows)
        emit(DATA / split / "reference.jsonl", refs)
    (DATA / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
