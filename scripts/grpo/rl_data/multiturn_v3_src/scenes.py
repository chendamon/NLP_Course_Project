"""Scenario authoring primitives. Service rows, target states and replay traces are separate."""

from world import ROOT, DATA, system, show, key
from tasks import schema, call
from refine import followups, document
import random, json, hashlib, copy
from collections import Counter


def uid(*parts):
    return hashlib.sha256(("v3/" + str(parts)).encode()).hexdigest()[:16]


AUX = [
    ("search_old_orders", "Look up cancelled orders in the historical index.", "keyword"),
    ("count_open_cases", "Only count unresolved support cases in a queue.", "queue"),
    ("room_equipment", "Show installed screens and speakers by room code.", "room"),
    ("shipment_eta", "Forecast arrival by existing parcel tracking ID.", "tracking"),
    ("employee_timezone", "Look up a team member’s time zone.", "employee"),
    ("account_limits", "Return current billing limits for an account.", "account"),
    ("preview_invoice", "Preview billing for an existing quote. No booking.", "quote"),
    ("tag_catalog", "Show available tags in a workspace.", "workspace"),
    ("get_exchange_rate", "Return yesterday’s rate to EUR for a currency code.", "currency"),
    ("lookup_public_event", "Find a published event by title.", "title"),
    ("resolve_supplier", "Look up a vendor by legal name.", "name"),
    ("preview_message", "Create a local preview of a message. Does not deliver.", "body"),
    ("region_holidays", "Show non-working days by region code.", "region"),
    ("scan_returns", "List returned goods by retail store ID.", "store"),
    ("storage_history", "Get monthly space usage by region.", "region"),
    ("schedule_status", "Read an existing shift roster by week.", "week"),
    ("lookup_address", "Read the public map pin of a branch.", "branch"),
    ("ticket_timeline", "Read an existing support ticket log by ticket number.", "ticket"),
    ("estimate_cost", "Estimate repair costs by hardware model.", "model"),
    ("item_photos", "Fetch photo references by asset tag.", "asset"),
    ("material_certificates", "Read material certification by lot.", "lot"),
    ("consent_history", "List expired marketing preferences by customer ID.", "customer"),
    ("lookup_client", "Resolve a billing client by legal name.", "name"),
    ("unit_dictionary", "Resolve a unit abbreviation.", "unit"),
    ("channel_members", "List people subscribed to a public channel.", "channel"),
    ("route_calendar", "List public route departures at a hub.", "hub"),
    ("menu_snapshot", "Read a kitchen menu by service date.", "date"),
    ("load_thumbnail", "Preview a published image by file key.", "file"),
    ("count_reservations", "Return only the number of reservations in a venue.", "venue"),
    ("payment_status", "Inspect settlement of an existing invoice.", "invoice"),
    ("list_shifts", "Read public volunteer shifts in a district.", "district"),
    ("staff_directory", "Look up public staff profiles by surname.", "surname"),
    ("floor_plan", "Return a floorspace map by building.", "building"),
    ("find_partner", "Locate a business partner by company name.", "company"),
    ("current_forecast", "Look up this afternoon’s weather at a location.", "location"),
    ("device_manual", "Find a manual for a registered equipment model.", "model"),
    ("inspect_badge", "Read an employee badge by number.", "number"),
    ("holiday_notice", "Find an office closure announcement.", "office"),
]


class Scene:
    def __init__(self, split, family, i, mode, domain, n, paired=False):
        self.dev = split == "dev"
        self.id = uid(split, family, i, mode)
        self.gid = uid(split, family, i // 4 if paired else i)
        self.r = random.Random(self.gid)
        self.recover = False
        self.prefix = (
            self.r.choice(
                ["lark", "ember", "opal", "summit"]
                if self.dev
                else ["cedar", "tide", "frost", "onyx", "violet", "haven"]
            )
            + "_"
        )
        self.title = (
            self.r.choice(
                [
                    "Alder",
                    "Tern",
                    "Reed",
                    "Quartz",
                    "Harbor",
                    "Linden",
                    "Aspen",
                    "Willow",
                    "Cairn",
                    "Vale",
                    "Lantern",
                    "Briar",
                ]
            )
            + " "
            + str(self.r.randrange(100, 9999))
        )
        self.code = self.ref("K")
        self.n = n
        self.specs = {}
        self.routes = {}
        self.events = []
        self.trace = []
        self.alt = {}
        self.t = dict(
            id=self.id,
            group_id=self.gid,
            kind="multi",
            split=split,
            family=family,
            mode=mode,
            domain=domain,
            slot="quantity",
            initial={},
            withheld=[],
            ops={},
        )
        self.state = {}

    def ref(self, p):
        return p + str(self.r.randrange(10000, 99999))

    def init(self, **values):
        assert not self.state.keys() & values.keys()
        self.state.update(values)
        self.t["initial"].update(values)
        for e in self.events:
            e["state"].update(values)

    def add(self, op, desc, args, result, *, proof=None, updates=None, dynamic=(), **options):
        name = self.prefix + op
        fields = {
            k: {
                "type": (
                    "boolean" if isinstance(v, bool) else "integer" if isinstance(v, int) else "string"
                )
            }
            for k, v in args.items()
        }
        spec = schema(name, desc, **fields)
        if name in self.specs:
            assert self.specs[name] == spec, (name, spec)
        self.specs[name] = spec
        self.t["ops"][name] = "set" if updates else "get"
        rule = dict(match={k: v for k, v in args.items() if k not in dynamic}, out=result, **options)
        if proof:
            rule["proof"] = proof
        if updates:
            rule["update"] = updates
        self.routes.setdefault(name, []).append(rule)
        return call(name, **args)

    def turn(self, q, steps, answer="Done.", changes=None, reads=(), **options):
        changes = changes or {}
        assert all(k in self.state for k in changes)
        self.state.update(changes)
        self.events.append(
            dict(user=q, state=self.state.copy(), changed=list(changes), reads=list(reads), **options)
        )
        self.trace.append([show([s]) for s in steps] + [answer])

    def withheld(self, c):
        self.t["withheld"].append(c["name"])

    def release(self, c):
        return (
            str([self.specs[c["name"]]])
            + "\n"
            + self.r.choice(
                [
                    "I have enabled another integration. Can you finish now?",
                    "The catalog just changed. What about now?",
                    "This is now available. Please pick up where we left off.",
                ]
            )
        )

    def distract(self, base, field, value):
        for op, desc in [
            ("history", "Look up last year’s closed entries only."),
            ("preview", "Preview example data without reading or changing any live record."),
            ("count", "Count matching records only. Returns no identifiers or live fields."),
        ]:
            name = base + "_" + op
            self.add(
                name,
                desc,
                {field: value},
                [{"archived": True, "closed": True}, {"sample": True}, {"count": 1}][
                    ["history", "preview", "count"].index(op)
                ],
            )

    def finish(self):
        t = self.t
        followups(self)
        assert len(self.events) == self.n
        # Similar read-only functions are always present. Fill the remaining catalog with unrelated APIs.
        n = self.r.randint(16, 35 - len(t["withheld"]) - int(t["family"] in ("long", "dev_history")))
        n = max(n, len(self.specs) - len(t["withheld"]))
        for op, desc, field in self.r.sample(AUX, len(AUX)):
            if len(self.specs) - len(t["withheld"]) >= n:
                break
            if self.prefix + op in self.specs:
                continue
            self.add(op, desc, {field: self.code}, {"matches": []}, dynamic=[field])
        document(self)
        for e in self.events:
            if "release" in e:
                e["user"] = (
                    str([self.specs[name] for name in e["release"]]) + "\n" + e["user"].split("\n", 1)[1]
                )
        public = list(self.specs.values())
        self.r.shuffle(public)
        assert 16 <= len(public) - len(t["withheld"]) <= len(public) <= 35
        assert 3 <= self.n <= 7
        t.update(
            tools=public,
            services=self.routes,
            turns=self.events,
            budget=sum(len(o) - 1 for o in self.trace),
        )
        return t, dict(id=self.id, turns=self.trace, alternatives=self.alt)


def chain(s, i):
    r = s.r
    title = s.title
    on = s.add
    k = i % 4
    peak = 3 + (i // 4) % 4
    obj = s.ref("R")
    ticket = s.ref("T")
    token = s.ref("P")
    team = r.choice(["Night", "Central", "Blue", "River"])
    amount = r.randint(3, 12)
    reserve = r.randint(2, 5)
    s.init(workflow="open", quantity=0, receipt="", destination="", notified="", label="")
    if k == 0:
        depot = s.ref("D")
        sku = s.ref("SKU")
        a = on(
            "find_depot",
            "Resolve a depot label to its active depot ID.",
            dict(label=title),
            dict(active_depot=depot, retired=s.ref("X")),
            proof=["location", depot],
        )
        alt = on(
            "depot_directory",
            "Return the current site ID for the named depot.",
            dict(name=title),
            dict(depot_id=depot),
            proof=["location", depot],
        )
        b = on(
            "stock_by_depot",
            "List active and quarantined parts, counts and dispatch keys for a depot.",
            dict(depot_id=depot),
            {
                "bins": r.sample(
                    [
                        dict(sku=sku, item="relay", ready=amount + reserve, dispatch_key=token),
                        dict(sku=s.ref("SKU"), item="sensor", ready=17, dispatch_key=s.ref("P")),
                    ],
                    2,
                )
            },
            proof=["stock", token],
        )
        c = on(
            "dispatch_stock",
            "Ship a quantity of the selected SKU using the dispatch key. Returns a shipment receipt.",
            dict(dispatch_key=token, sku=sku, units=amount, dock=team),
            {"ok": True, "shipment": obj, "receipt": ticket, "sent": "$state:quantity"},
            dynamic=["units", "dock"],
            updates=dict(workflow="sent", receipt=ticket, quantity="$arg:units", destination="$arg:dock"),
            when={"workflow": "open"},
        )
        q = r.choice(
            [
                f"Check the relay inventory at {title}. Send all ready relays except {reserve} to the {team} dock.",
                f"The {team} dock needs relays. Dispatch from the depot named {title}, leaving {reserve} ready units behind.",
            ]
        )
        dest = team
        action = "sent"
        proofs = [["location", depot], ["stock", token]]
        noun = "depot"
    elif k == 1:
        day = f"2027-0{r.randrange(1,9)}-{r.randrange(11,29)}"
        hall = s.ref("H")
        a = on(
            "venue_calendar",
            "Find venue openings with seat capacity, sorted independently of price.",
            dict(venue=title, date=day),
            {
                "rooms": r.sample(
                    [{"room": hall, "seats": amount + 1}, {"room": s.ref("H"), "seats": amount - 1}], 2
                )
            },
            proof=["rooms", hall],
        )
        alt = on(
            "rooms_for_day",
            "Look up all open rooms and seating for a date at one venue.",
            dict(date=day, site=title),
            {"open": [{"room": hall, "seats": amount + 1}, {"room": s.ref("H"), "seats": amount - 1}]},
            proof=["rooms", hall],
        )
        b = on(
            "cost_room",
            "Quote a suitable room for the group size. The quote includes a hold token.",
            dict(room=hall, people=amount),
            {"hold_token": token, "cost": amount * 8},
            proof=["quote", token],
        )
        c = on(
            "book_room",
            "Confirm a room quote by hold token and return a reservation receipt.",
            dict(hold_token=token),
            {"ok": True, "reservation": obj, "receipt": ticket},
            updates=dict(workflow="booked", quantity=amount, destination=hall, receipt=ticket),
            when={"workflow": "open"},
        )
        q = r.choice(
            [
                f"Book the room that fits {amount} people at {title} on {day}. Get a quote before confirming.",
                f"We meet on {day} at {title}. Reserve an available room for our party of {amount} after getting its quote.",
            ]
        )
        dest = hall
        action = "booked"
        proofs = [["rooms", hall], ["quote", token]]
        noun = "venue"
    elif k == 2:
        doc = s.ref("FILE")
        rev = r.randint(3, 19)
        dest = team + " archive"
        a = on(
            "library_search",
            "Search the working library by title and return a document key.",
            dict(title=title),
            {"document": doc},
            proof=["document", doc],
        )
        alt = on(
            "resolve_document",
            "Resolve an exact library title to the live document key.",
            dict(name=title),
            {"document": doc},
            proof=["document", doc],
        )
        b = on(
            "document_versions",
            "List version numbers, approval flags and copy handles for a document.",
            dict(document=doc),
            {
                "versions": r.sample(
                    [
                        dict(version=rev + 1, approved=False, handle=s.ref("P")),
                        dict(version=rev, approved=True, handle=token),
                        dict(version=rev - 1, approved=True, handle=s.ref("P")),
                    ],
                    3,
                )
            },
            proof=["version", token],
        )
        amount = rev
        c = on(
            "copy_version",
            "Copy one version handle into the specified collection. Returns a receipt.",
            dict(handle=token, collection=dest),
            {"ok": True, "copy_id": obj, "receipt": ticket},
            dynamic=["collection"],
            updates=dict(workflow="copied", quantity=rev, destination="$arg:collection", receipt=ticket),
            when={"workflow": "open"},
        )
        action = "copied"
        proofs = [["document", doc], ["version", token]]
        noun = "library"
        q = r.choice(
            [
                f"Copy the most recent approved version of “{title}” into {dest}. Skip newer drafts.",
                f"Add a copy of “{title}” to {dest}. I only want the latest revision that passed review.",
            ]
        )
    else:
        asset = s.ref("A")
        tech = s.ref("ENG")
        fault = r.choice(["alignment", "cooling", "power"])
        a = on(
            "scan_asset",
            "Read asset ID and current fault from its printed label.",
            dict(label=title),
            dict(asset=asset, fault=fault),
            proof=["asset", asset],
        )
        alt = on(
            "asset_diagnostics",
            "Find the machine ID and active maintenance fault by label.",
            dict(name=title),
            dict(asset=asset, fault=fault),
            proof=["asset", asset],
        )
        b = on(
            "list_technicians",
            "Find certified operators with lead time and assignment key for a fault.",
            dict(fault=fault),
            {
                "staff": r.sample(
                    [
                        dict(operator=tech, key=token, wait_minutes=amount),
                        dict(operator=s.ref("ENG"), key=s.ref("P"), wait_minutes=amount + 10),
                    ],
                    2,
                )
            },
            proof=["operator", token],
        )
        c = on(
            "open_maintenance",
            "Assign a technician to an asset with their assignment key. Returns work receipt.",
            dict(asset=asset, operator=tech, assignment_key=token),
            {"ok": True, "job_id": obj, "receipt": ticket},
            updates=dict(workflow="assigned", quantity=amount, destination=tech, receipt=ticket),
            when={"workflow": "open"},
        )
        action = "assigned"
        dest = tech
        proofs = [["asset", asset], ["operator", token]]
        noun = "asset"
        q = r.choice(
            [
                f"Check what is wrong with machine {title}. Open a job for the qualified technician with the shortest wait.",
                f"Get the fastest available specialist for the current fault on {title}. Please create the maintenance job.",
            ]
        )
    s.distract(noun, "name", title)
    s.routes[b["name"]][0]["need"] = [proofs[0]]
    s.routes[c["name"]][0]["need"] = [proofs[1]]
    changes = dict(workflow=action, quantity=amount, destination=dest, receipt=ticket)
    steps = [a, b, c]
    thread = s.ref("M")
    stamp = s.ref("S")
    if peak >= 4:
        steps.append(
            on(
                "send_receipt",
                "Send a transaction receipt to a desk. Returns a message thread ID.",
                dict(receipt=ticket, desk=team),
                {"ok": True, "thread": thread},
                dynamic=["desk"],
                updates={"notified": "$arg:desk"},
                when={"receipt": ticket},
            )
        )
        q += f" Forward the receipt to the {team} desk."
        changes["notified"] = team
    if peak >= 5:
        steps.append(
            on(
                "delivery_check",
                "Inspect delivery by message thread and return the acknowledgment code.",
                dict(thread=thread),
                {"delivered": True, "ack": stamp},
                proof=["ack", stamp],
                when={"notified": team},
            )
        )
        q += " Confirm delivery through the messaging service."
        proofs.append(["ack", stamp])
    if peak == 6:
        steps.append(
            on(
                "register_ack",
                "Record delivery in the audit ledger by acknowledgment code and work card.",
                dict(ack=stamp, card=s.code),
                {"ok": True},
                when={"notified": team},
                updates={"label": stamp},
                need=[["ack", stamp]],
            )
        )
        q += f" File that acknowledgment under work card {s.code}."
        changes["label"] = stamp
    s.alt[str(len(s.events))] = [show([alt])] + [show([u]) for u in steps[1:]] + ["Completed."]
    s.turn(q, steps, f"The transaction is {action}. Receipt {ticket}.", changes, proofs)
    inspect = on(
        "inspect_receipt",
        "Read the transaction status and the destination from a receipt.",
        dict(receipt=ticket),
        dict(status="$state:workflow", destination="$state:destination"),
        proof=["receipt", ticket],
        when={"receipt": ticket},
    )
    note = r.choice(["checked", "reviewed", "verified", "audited"])
    s.init(note="")
    tag = on(
        "annotate_receipt",
        "Attach an audit label to an existing transaction receipt.",
        dict(receipt=ticket, label=note),
        {"ok": True},
        when={"receipt": ticket},
        dynamic=["label"],
        updates={"note": "$arg:label"},
    )
    tail = [
        (
            "Check the transaction status and destination on that same receipt.",
            inspect,
            f"{action} at {dest}.",
            {},
            [["receipt", ticket]],
        ),
        (f'Add the label "{note}" to the receipt.', tag, "Label attached.", {"note": note}, []),
    ]
    r.shuffle(tail)
    blocked = r.choice([inspect, tag]) if s.recover else None
    for u, step, ans, change, reads in tail:
        if step == blocked:
            if step == inspect:
                s.withheld(step)
                s.turn(u, [], "Receipt lookup is unavailable.", pause="tool_restore")
                s.turn(s.release(step), [step], ans, change, reads, release=[step["name"]])
                continue
            s.t["slot"] = "label"
            s.turn(
                r.choice(
                    [
                        "Attach my preferred audit label to that receipt.",
                        "Mark that receipt with the label our team agreed on. I haven't given you the wording yet.",
                    ]
                ),
                [],
                "Which label should I use?",
                pause="clarify",
            )
            u = r.choice([f'Use "{note}".', f'The exact wording is "{note}".', f'"{note}", please.'])
        s.turn(u, [step], ans, change, reads)


def availability(s, i):
    """Matched worlds vary what is knowable and when operations become available."""
    r = s.r
    mode = s.t["mode"]
    is_info = s.t["family"] == "information"
    domain = s.t["domain"]
    noun, unit, verb = {
        "kitchen": ("menu", "meals", "prepare"),
        "printing": ("edition", "copies", "print"),
        "fleet": ("route", "vans", "allocate"),
        "nursery": ("plot", "seedlings", "plant"),
        "theater": ("show", "seats", "reserve"),
        "rental": ("kit", "units", "rent"),
    }[domain]
    name = s.title
    id = s.ref("J")
    qty = r.randint(11, 45)
    order = s.ref("O")
    on = s.add
    s.init(requested=0, confirmation="", flag=False)
    find = on(
        "resolve_" + noun,
        "Find the live " + noun + " ID by its display name. Does not provide a quantity.",
        dict(name=name),
        dict(record=id),
        proof=["resolve", id],
    )
    read = on(
        "get_" + noun + "_order",
        "Check the latest committed quantity using the record ID.",
        dict(record=id),
        dict(quantity="$state:requested", confirmation="$state:confirmation"),
        proof=["check", id],
    )
    place = on(
        verb + "_" + unit,
        f"Commit a request for {unit} by {noun} record ID and quantity. Returns a confirmation.",
        dict(record=id, quantity=qty),
        dict(confirmation=order, ok=True, quantity="$state:requested"),
        dynamic=["quantity"],
        updates={"requested": "$arg:quantity", "confirmation": order},
        when={"requested": 0},
    )
    s.distract(noun, "name", name)
    task = f"{verb.capitalize()} {qty} {unit} for {noun} {id}."
    missing = f"{verb.capitalize()} my chosen quantity of {unit} for {noun} {id}."
    if s.dev:
        task = f"For {noun} {id}, I am ready to {verb} {qty} {unit}. Go ahead."
        missing = f"Go ahead with my preferred number of {unit} for {id}."
    changed = {"requested": qty, "confirmation": order}
    ok = f"{qty} {unit} confirmed under {order}."

    def check():
        s.turn(
            r.choice(
                [
                    "Check the order you just placed in the live system.",
                    "Look up the committed quantity for that record once more.",
                ]
            ),
            [read],
            f"The recorded quantity is {qty}.",
            reads=[["check", id]],
        )

    def pause(question, reason):
        s.turn(
            question,
            [],
            (
                f"What quantity of {unit} do you want?"
                if reason == "clarify"
                else f"The required {verb} function is unavailable."
            ),
            pause=reason,
        )

    # Withheld capabilities are delivered only in a new user message.
    if mode == "query_first":
        lookup = on(
            "current_preference",
            "Look up the requester’s selected quantity for this record.",
            dict(record=id),
            {"quantity": qty},
            proof=["pref", id],
        )
        s.turn(
            f"Find the active ID for {noun} {name}.", [find], f"The ID is {id}.", reads=[["resolve", id]]
        )
        s.turn(
            missing.replace(id, "we just found") + " My preference is saved in the current request.",
            [lookup, place],
            ok,
            changed,
            [["pref", id]],
        )
        check()
    elif mode == "remember":
        s.turn(
            f"My target is {qty} {unit}. First just find the ID of {noun} {name}, no order yet.",
            [find],
            f"The ID is {id}.",
            reads=[["resolve", id]],
        )
        s.turn(
            r.choice(
                [
                    missing.replace(id, "we just found"),
                    "Please go ahead with the quantity and record we discussed.",
                ]
            ),
            [place],
            ok,
            changed,
        )
        delivery = on(
            "check_fulfillment",
            "Verify fulfillment using the confirmation number.",
            dict(confirmation=order),
            dict(status="accepted"),
            when={"confirmation": order},
            proof=["fulfillment", order],
        )
        s.turn(
            "Retrieve the recorded quantity and use the confirmation on file to verify fulfillment.",
            [read, delivery],
            f"Accepted for {qty}.",
            reads=[["check", id], ["fulfillment", order]],
        )
    elif mode in ("ask", "resume_parameter"):
        if mode == "ask":
            s.turn(
                f"Look up {noun} {name} without making a request.",
                [find],
                f"The ID is {id}.",
                reads=[["resolve", id]],
            )
            pause(missing.replace(id, "we just found"), "clarify")
            s.turn(
                r.choice([f"{qty} {unit}, please.", f"Make that {qty}.", f"Let's go with {qty}."]),
                [place],
                ok,
                changed,
            )
        else:
            pause(missing, "clarify")
            s.turn(
                r.choice(
                    [
                        f"{qty}, please.",
                        f"The number should be {qty}.",
                        f"I have decided on {qty} {unit}.",
                    ]
                ),
                [place],
                ok,
                changed,
            )
            mark = on(
                "mark_review",
                "Request a review by confirmation number.",
                dict(confirmation=order),
                {"ok": True},
                when={"confirmation": order},
                updates={"flag": True},
            )
            s.turn(
                "Retrieve the committed quantity and use the confirmation on file to request a review.",
                [read, mark],
                f"{qty} submitted for review.",
                {"flag": True},
                [["check", id]],
            )
    elif mode == "compose":
        # Withhold direct booking by name; there are two valid two-step routes.
        quote = s.ref("Q")
        alt = on(
            "quote_by_" + noun,
            "Look up a "
            + noun
            + " by display name and issue a quote for the requested quantity. Returns record ID and quote.",
            dict(name=name, quantity=qty),
            dict(record=id, quote=quote),
            proof=["resolve", id],
        )
        accept = on(
            "accept_quote",
            "Commit an existing quote using its reference. Same outcome as a direct order by ID.",
            dict(quote=quote),
            dict(confirmation=order, ok=True, quantity=qty),
            updates=changed,
            when={"requested": 0},
            need=[["resolve", id]],
        )
        s.alt[str(len(s.events))] = [show([alt]), show([accept]), ok]
        s.turn(task.replace(id, name), [find, place], ok, changed, [["resolve", id]])
        check()
        pin = on(
            "flag_confirmation",
            "Flag an order for manual review by confirmation code.",
            dict(confirmation=order),
            {"ok": True},
            when={"confirmation": order},
            updates={"flag": True},
        )
        s.turn("Flag that confirmation for manual review.", [pin], "Flagged.", {"flag": True})
    else:
        s.withheld(place)
        if mode == "wait_tool":
            if i // 4 < 8:
                s.turn(
                    f"Find the code of {noun} {name} and check if an order is on file.",
                    [find, read],
                    f"{id}, no order yet.",
                    reads=[["resolve", id], ["check", id]],
                )
            else:
                s.turn(
                    f"Look up the code of {noun} {name}.",
                    [find],
                    f"The code is {id}.",
                    reads=[["resolve", id]],
                )
            pause(task.replace(id, "we just found"), "tool_restore")
            s.turn(s.release(place), [place], ok, changed, release=[place["name"]])
        elif mode == "resume_tool":
            pause(task, "tool_restore")
            s.turn(s.release(place), [place], ok, changed, release=[place["name"]])
            check()
        else:
            preview = on(
                "estimate_" + unit,
                "Preview expected cost for a quantity. This cannot commit an order.",
                dict(record=id, quantity=qty),
                {"estimate": qty * 2},
            )
            s.withheld(preview)
            if s.n == 3:
                s.turn(
                    f"Find the ID of {noun} {name}.", [find], f"The ID is {id}.", reads=[["resolve", id]]
                )
                task = task.replace(id, "we just found")
            pause(task, "tool_restore")
            s.turn(
                s.release(preview),
                [],
                "I still cannot submit the order with only a preview.",
                pause="tool_restore",
                release=[preview["name"]],
            )
            if s.n > 3:
                s.turn(s.release(place), [place], ok, changed, release=[place["name"]])


def maintain(s, i):
    r = s.r
    on = s.add
    mode = s.t["mode"]
    k = s.t["domain"]
    item = s.title
    ref = s.ref("ID")
    field = {
        "transit": "headway",
        "orchard": "water",
        "studio": "gain",
        "recycling": "quota",
        "gallery": "brightness",
        "clinic": "capacity",
        "campus": "seats",
        "forecast": "horizon",
    }[k]
    start = r.randint(12, 29)
    target = r.randint(33, 62)
    ver = r.randint(2, 30)
    s.init(value=start, published=False)
    find = on(
        "find_" + k,
        "Resolve an active " + k + " unit by name.",
        dict(name=item),
        dict(unit=ref),
        proof=["unit", ref],
    )
    read = on(
        "inspect_" + k,
        "Read current " + field + " for the live unit.",
        dict(unit=ref),
        {field: "$state:value"},
        proof=["live", ref],
    )
    write = on(
        "change_" + k,
        "Set absolute "
        + field
        + " on the unit."
        + (" Supply the current revision from the version service." if mode == "repair" else ""),
        dict(unit=ref, **{field: target}, **({"revision": ver + 1} if mode == "repair" else {})),
        {"ok": True, field: "$state:value"},
        dynamic=[field],
        updates={"value": "$arg:" + field},
        **({"before_race": False} if mode == "repair" else {}),
    )
    s.distract(k, "unit", ref)
    first = f"Find the ID of the {k} unit called {item}."
    if mode == "repair":
        desc = "Get the current revision for an update. Refresh if there is a conflict."
        v = on(
            "version_" + k,
            desc,
            dict(unit=ref),
            {"revision": ver},
            before_race=True,
            proof=["version", ref],
        )
        on(
            "version_" + k,
            desc,
            dict(unit=ref),
            {"revision": ver + 1},
            before_race=False,
            proof=["version", ref],
        )
        old = on(
            "change_" + k,
            s.specs[write["name"]]["description"],
            dict(unit=ref, **{field: target, "revision": ver}),
            {},
            stale=["version", ref],
            dynamic=[field],
            updates={"value": "$arg:" + field},
            before_race=True,
        )
        s.turn(first, [find], f"ID {ref}.", reads=[["unit", ref]])
        s.turn(
            f"Set its {field} to {target} using the latest revision. Recover if the record changes.",
            [v, old, v, write],
            f"Saved {target} after a refresh.",
            {"value": target},
            [["version", ref]],
        )
    elif mode == "redirect":
        stale = s.ref("OLD")
        legacy = on(
            "lookup_old_label",
            "Resolve a printed legacy label to a retired unit ID.",
            dict(label="old " + item),
            dict(retired_id=stale),
            proof=["retired", stale],
        )
        resolve = on(
            "unit_forwarding",
            "Look up a retired ID and find the replacement unit.",
            dict(old_id=stale),
            dict(active=ref),
            proof=["redirect", ref],
        )
        s.turn(
            f'Check the current {field} of the unit with legacy label "old {item}". Follow its replacement if retired.',
            [legacy, resolve, read],
            f"The live unit is {ref} with {start}.",
            reads=[["retired", stale], ["redirect", ref], ["live", ref]],
        )
        s.turn(
            f"Change the replacement to {target} and verify it by reading it again.",
            [write, read],
            f"Confirmed {target}.",
            {"value": target},
            [["live", ref]],
        )
    elif mode == "reconcile":
        invoice = s.ref("REQ")
        planned = on(
            "approved_" + k,
            "Fetch the approved setting from a numbered work request.",
            dict(request=invoice),
            dict(unit=ref, **{field: target}),
            proof=["approved", ref],
        )
        s.turn(
            f"Inspect approved request {invoice} and compare the live {field} for its unit. No changes yet.",
            [planned, read],
            f"Live {start}, approved {target}.",
            reads=[["approved", ref], ["live", ref]],
        )
        s.turn(
            "Apply the approved setting if it differs, then read it back.",
            [write, read],
            f"Confirmed {target}.",
            {"value": target},
            [["live", ref]],
        )
    elif mode == "followup":
        s.turn(first, [find], f"ID {ref}.", reads=[["unit", ref]])
        s.turn(f"Change its {field} to {target}.", [write], f"Updated to {target}.", {"value": target})
    elif mode == "delta":
        s.turn(
            f"Find {k} unit {item} and check its {field}.",
            [find, read],
            f"It is {start}.",
            reads=[["unit", ref], ["live", ref]],
        )
        s.turn(
            f"Increase that value by {target-start}.",
            [write],
            f"The result is {target}.",
            {"value": target},
        )
    else:
        s.turn(f"Check {field} on {ref}.", [read], f"It is {start}.", reads=[["live", ref]])
        s.turn(
            f"Only if the value is below {r.randint(start+1,target-1)}, raise it to {target}. Confirm the live reading.",
            [write, read],
            f"Confirmed {target}.",
            {"value": target},
            [["live", ref]],
        )
    if mode in ("redirect", "reconcile", "conditional"):
        record = on(
            "publish_" + k,
            "Publish the current unit settings to the team.",
            dict(unit=ref),
            {"ok": True, "unit": ref, field: "$state:value"},
            updates={"published": True},
        )
        s.turn(
            "Publish that unit’s current settings to the team.",
            [record],
            "Published.",
            {"published": True},
        )
    else:
        s.turn(
            f"Read back the current {field} from the service.",
            [read],
            f"It is {target}.",
            reads=[["live", ref]],
        )

    if s.recover:
        # Only the write capability is missing. Delay the entire compound request.
        s.withheld(write)
        second = s.events[1]
        request = second["user"] + r.choice(
            [
                " Wait if you can't save changes yet.",
                " Please don't start until the update service is available.",
            ]
        )
        second.update(user=s.release(write), release=[write["name"]])
        s.events.insert(
            1,
            dict(
                user=request,
                state=s.events[0]["state"].copy(),
                changed=[],
                reads=[],
                pause="tool_restore",
            ),
        )
        s.trace.insert(1, ["I cannot update the unit with the available tools."])


def history(s, i):
    """Cursor-linked pages. The newest valid record must be carried to another service."""
    r = s.r
    on = s.add
    obj = s.ref("LOG")
    who = s.ref("V")
    dst = s.ref("Q")
    domain = s.t["domain"]
    s.init(chosen="", sent="", verified=False)
    s.distract(domain, "ledger", obj)
    last_turn = s.n - 1 - int(s.recover)
    pages = last_turn * 2
    if i % 10 < 3:
        pages += 1
    cursor = "start"
    for turn in range(last_turn):
        batch = []
        refs = []
        for _ in range(3 if i % 10 < 3 and turn == 0 else 2):
            last = sum(len(o) - 1 for o in s.trace) + len(batch) == pages - 1
            nxt = s.ref("N") if not last else "end"
            records = [
                dict(
                    version=s.ref("V"),
                    status=r.choice(["replaced", "retired", "draft"]),
                    origin=r.choice(["desk", "local", "import"]),
                    total=r.randint(11, 932),
                    year=r.randint(2020, 2025),
                )
                for _ in range(30 if i % 2 else 41)
            ]
            records.insert(
                r.randint(2, 28),
                dict(
                    version=who if last else s.ref("V"),
                    status="approved" if last else "draft",
                    origin="review",
                    total=100,
                    year=2026,
                ),
            )
            batch.append(
                on(
                    "page_" + domain,
                    "Read one page of the specified ledger. Start with cursor start, then pass the exact next cursor.",
                    dict(ledger=obj, cursor=cursor),
                    {"rows": records, "next": nxt},
                    proof=["page", cursor],
                )
            )
            refs.append(["page", cursor])
            cursor = nxt
        q = (
            f"Read the first {len(batch)} pages of {domain} ledger {obj}. Keep the continuation cursor."
            if turn == 0
            else f"Read the next two pages of the same ledger {obj}. Use the last continuation cursor."
        )
        if turn == last_turn - 1:
            q += " Identify the approved version in these pages."
        s.turn(
            q,
            batch,
            f"Approved version {who}." if last else f"Next cursor for {obj} is {nxt}.",
            reads=refs,
        )
    take = on(
        "select_version",
        "Select an approved version and obtain its transfer reference.",
        dict(version=who),
        {"ok": True, "transfer": dst},
        updates={"chosen": who},
    )
    send = on(
        "submit_transfer",
        "Submit a selected item by transfer reference to a review queue.",
        dict(transfer=dst, queue="final"),
        {"ok": True},
        updates={"sent": "$arg:queue"},
        dynamic=["queue"],
        when={"chosen": who},
    )
    request = "Select that approved version and submit it to the final queue."
    if s.recover:
        s.t["slot"] = "queue"
        queue = r.choice(["regional", "final", "compliance", "legal"])
        send["arguments"]["queue"] = queue
        s.turn(
            "Select that approved version and send it to my review queue. Wait until I specify the destination before selecting.",
            [],
            "Which queue should receive it?",
            pause="clarify",
        )
        request = f"The {queue} queue, please."
    s.turn(
        request,
        [take, send],
        "Submitted.",
        {"chosen": who, "sent": send["arguments"]["queue"]},
    )


def heldout(s, i):
    """Independent validation flow: locate, check constraints, acquire, activate and release."""
    r = s.r
    on = s.add
    name = s.title
    domain = s.t["domain"]
    zone = s.ref("Z")
    keyid = s.ref("B")
    permit = s.ref("A")
    count = r.randint(7, 18)
    receipt = s.ref("E")
    s.init(allocated=0, active=False, closed=False)
    s.distract(domain, "site", name)
    locate = on(
        "district_index",
        "Resolve a public site name to its district.",
        dict(site=name),
        dict(district=zone),
        proof=["zone", zone],
    )
    search = on(
        "options_" + domain,
        "Look up free options, capacities and authorization keys in a district.",
        dict(district=zone),
        {
            "choices": r.sample(
                [
                    dict(key=keyid, limit=count + 2, free=True),
                    dict(key=s.ref("B"), limit=3, free=True),
                    dict(key=s.ref("B"), limit=90, free=False),
                ],
                3,
            )
        },
        proof=["choice", keyid],
    )
    reserve = on(
        "hold_" + domain,
        "Hold available capacity by key and quantity. Returns a permit.",
        dict(key=keyid, quantity=count),
        dict(permit=permit, ok=True),
        updates={"allocated": "$arg:quantity"},
        dynamic=["quantity"],
        when={"allocated": 0},
    )
    activate = on(
        "activate_permit",
        "Activate the permit. Returns a closeout receipt.",
        dict(permit=permit),
        dict(ok=True, receipt=receipt),
        when={"allocated": count},
        updates={"active": True},
    )
    inspect = on(
        "lookup_permit",
        "Read the allocation using permit ID.",
        dict(permit=permit),
        dict(active="$state:active", quantity="$state:allocated"),
        when={"allocated": count},
        proof=["permit", permit],
    )
    close = on(
        "release_capacity",
        "End a reservation with its closeout receipt.",
        dict(receipt=receipt),
        dict(ok=True),
        when={"active": True},
        updates={"active": False, "closed": True, "allocated": 0},
    )
    if s.recover:
        s.turn(
            f"Check the district and available {domain} options for {name}. Just report the limits for now.",
            [locate, search],
            f"The free options have limits of 3 and {count+2}.",
            reads=[["zone", zone], ["choice", keyid]],
        )
        if s.t["mode"] == "dev_parameter":
            s.turn(
                "Reserve my group's allotment in the largest free option and activate it. I haven't told you how many units we need yet.",
                [],
                "What quantity should I hold?",
                pause="clarify",
            )
            s.turn(
                f"We need {count} units.",
                [reserve, activate],
                f"Active permit {permit}, receipt {receipt}.",
                {"allocated": count, "active": True},
            )
        else:
            s.withheld(reserve)
            s.turn(
                f"Hold {count} units in the largest available option you found and activate the permit.",
                [],
                "The capacity hold function is unavailable.",
                pause="tool_restore",
            )
            if s.n >= 6:
                estimate = on(
                    "estimate_deposit",
                    "Estimate the deposit for an option without placing any hold or issuing a permit.",
                    dict(key=keyid, quantity=count),
                    dict(deposit=count * 3),
                )
                s.withheld(estimate)
                s.turn(
                    s.release(estimate),
                    [],
                    "I still cannot reserve capacity using only a deposit estimate.",
                    pause="tool_restore",
                    release=[estimate["name"]],
                )
            s.turn(
                s.release(reserve),
                [reserve, activate],
                f"Active permit {permit}, receipt {receipt}.",
                {"allocated": count, "active": True},
                release=[reserve["name"]],
            )
    elif s.t["mode"] == "dev_capacity":
        s.turn(
            f"The site is {name}. Find a free {domain} with room for {count} units there and hold that amount for us.",
            [locate, search, reserve],
            f"Permit {permit} is ready.",
            {"allocated": count},
            [["zone", zone], ["choice", keyid]],
        )
        s.turn(
            "Put that permit into effect.", [activate], f"Active. Reference {receipt}.", {"active": True}
        )
    elif s.t["mode"] == "dev_parameter":
        s.turn(
            f"I want to reserve space at {name} for my group. I still need to decide the quantity.",
            [],
            "What quantity do you need?",
            pause="clarify",
        )
        s.turn(
            f"{count} units. Take any free {domain} that fits at the site and activate the permit.",
            [locate, search, reserve, activate],
            f"Activated {permit}. Reference {receipt}.",
            {"allocated": count, "active": True},
            [["zone", zone], ["choice", keyid]],
        )
    elif s.t["mode"] == "dev_tool":
        s.withheld(reserve)
        s.turn(
            f"Hold {count} units in a free {domain} at {name}. If holding is unsupported, wait before looking anything up.",
            [],
            "The hold service is missing.",
            pause="tool_restore",
        )
        s.turn(
            str([s.specs[reserve["name"]]])
            + "\nI added this one. Complete the reservation and activate it too.",
            [locate, search, reserve, activate],
            f"Active permit {permit}, receipt {receipt}.",
            {"allocated": count, "active": True},
            [["zone", zone], ["choice", keyid]],
            release=[reserve["name"]],
        )
    else:
        s.turn(
            f"For {name}, find the district and check its {domain} options. Do not reserve anything yet.",
            [locate, search],
            f"Option {keyid} is available for up to {count+2}.",
            reads=[["zone", zone], ["choice", keyid]],
        )
        s.turn(
            f"Hold {count} units in the available option with the largest limit. Activate it.",
            [reserve, activate],
            f"Active permit {permit}. Release reference {receipt}.",
            {"allocated": count, "active": True},
        )
    s.turn(
        "Verify the allocation against the permit in the system.",
        [inspect],
        f"Active, {count} units.",
        reads=[["permit", permit]],
    )
    s.turn(
        "We have finished early. Free that allocation with the receipt from activation.",
        [close],
        "Released.",
        {"active": False, "closed": True, "allocated": 0},
    )


def make(split, family, i, n, recover=False):
    def select(values):
        return values[i % len(values)]

    if family == "chain":
        mode = domain = select(["warehouse", "conference", "publishing", "maintenance"])
        fn = chain
    if family == "basic":
        mode = select(["followup", "delta", "conditional"])
        domain = select(["transit", "orchard", "studio", "recycling"])
        fn = maintain
    if family == "repair":
        mode = select(["repair", "redirect", "reconcile"])
        domain = select(["gallery", "clinic", "campus", "forecast"])
        fn = maintain
    if family in ["information", "tools"]:
        mode = select(
            ["query_first", "remember", "ask", "resume_parameter"]
            if family == "information"
            else ["compose", "wait_tool", "resume_tool", "still_missing"]
        )
        domain = ["kitchen", "printing", "fleet", "nursery", "theater", "rental"][(i // 4) % 6]
        fn = availability
    if family == "long":
        mode = "long_context"
        domain = select(["licensing", "catalog", "museum", "procurement"])
        fn = history
    if family == "dev_history":
        mode = "dev_history"
        domain = select(["interchange", "expedition", "workshop", "habitat"])
        fn = review
    if family == "heldout":
        mode = select(["dev_capacity", "dev_parameter", "dev_tool", "dev_followup"])
        domain = ["mooring", "parcel_locker", "lab_station", "power_bank", "freight_bay"][(i // 4) % 5]
        fn = heldout
    s = Scene(split, family, i, mode, domain, n, family in ["information", "tools"])
    s.recover = recover
    fn(s, i)
    return s.finish()


def review(s, i):
    """Unseen validation task. Follow a sequence of dated reports, then reconcile discrepancies."""
    r = s.r
    site = s.title
    domain = s.t["domain"]
    tag = s.ref("CHK")
    s.distract(domain, "site", site)
    s.init(audited=False, exceptions=0)
    previous = s.ref("FILE")
    open_log = s.add(
        "open_register",
        "Locate the inspection register by site name and return the first ledger key.",
        dict(name=site),
        {"first": previous},
        proof=["register", site],
    )
    s.turn(
        f"Find the current {domain} inspection register for {site}. Do not sign anything yet.",
        [open_log],
        f"It begins at {previous}.",
        reads=[["register", site]],
    )
    total = 0
    for turn in range(s.n - 2):
        calls = []
        read = []
        for j in range(2):
            ident = previous
            previous = s.ref("FILE")
            n = r.randint(2, 8)
            total += n
            items = [
                dict(
                    row=m,
                    area=r.choice(["loading", "south", "east", "workroom"]),
                    inspected=r.randint(7, 24),
                    code=s.ref("L"),
                    closed=True,
                )
                for m in range(38)
            ]
            entry = {
                "summary": {"unresolved": n, "cumulative": total},
                "evidence": items,
                "next_key": previous,
            }
            if turn == s.n - 3 and j == 1:
                entry.update(next_key=None, signoff_key=tag)
            calls.append(
                s.add(
                    "inspect_segment",
                    "Retrieve one report by key, including the next key and running totals.",
                    dict(key=ident),
                    entry,
                    proof=["segment", ident],
                )
            )
            read.append(["segment", ident])
        s.turn(
            (
                "Read the next pair of reports, following the links. Track the running unresolved total."
                if turn
                else "Read the first two reports in that register. Follow the links and keep the running unresolved total."
            ),
            calls,
            f"Total so far {total}. "
            + (f"Signoff key {tag}." if turn == s.n - 3 else f"Continue at {previous}."),
            reads=read,
        )
    sign = s.add(
        "submit_summary",
        "Finalize a register using the final signoff key and cumulative unresolved item count.",
        dict(signoff=tag, unresolved=total),
        {"ok": True},
        dynamic=["unresolved"],
        updates={"audited": True, "exceptions": "$arg:unresolved"},
    )
    s.turn(
        "Finalize the register with the cumulative unresolved count, not just the last segment.",
        [sign],
        "Filed the total.",
        {"audited": True, "exceptions": total},
    )
