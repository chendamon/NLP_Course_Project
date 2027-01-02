"""Data-only extensions. Keep reward, execution and prompt rendering in their shared modules."""

# Product, action, identifier and downstream service for each transaction type.
FLOWS = {
    "warehouse": ("shipment", "schedule a pickup", "parcel", "pickup"),
    "conference": ("reservation", "issue a guest pass", "booking", "guest_pass"),
    "publishing": ("archived copy", "create a review link", "copy", "review_link"),
    "maintenance": ("maintenance job", "schedule a visit", "job", "visit"),
    "kitchen": ("meal order", "reserve a collection window", "batch", "collection"),
    "printing": ("print order", "request a proof", "edition", "proof"),
    "fleet": ("vehicle allocation", "book a driver", "allocation", "driver_booking"),
    "nursery": ("planting order", "schedule an inspection", "plot", "inspection"),
    "theater": ("seat reservation", "issue a ticket bundle", "seating", "ticket_bundle"),
    "rental": ("rental", "arrange a handover", "contract", "handover"),
}


def followups(s):
    """Use the remaining turn budget on the same entity. Each turn consumes a previous result."""
    n = s.n - len(s.events)
    if not n:
        return
    assert 1 <= n <= 4
    domain = s.t["domain"]
    family = s.t["family"]
    r = s.r
    s.t["linked_tail"] = n
    ref = s.ref("L")
    proof = ["details", ref]
    if family in ("basic", "repair"):
        unit = s.routes[s.prefix + "inspect_" + domain][0]["match"]["unit"]
        value = s.state["value"]
        field = next(iter(s.routes[s.prefix + "inspect_" + domain][0]["out"]))
        code = "profile"
        service = "alert"
        change = r.randint(2, 8)
        target = value + change
        detail = s.add(
            "monitor_" + domain,
            f"Get the monitoring profile for a live {domain} unit and its last measured {field}.",
            dict(unit=unit),
            dict(profile=ref, reading="$state:value"),
            proof=proof,
            when={"value": value},
        )
        q = f"Which monitoring profile tracks that unit? Check its current {field} reading too."
        a = f"Profile {ref} is at {value}."
        args = dict(profile=ref, threshold=target)
        desc = f"Set an upper alert for {field} on a monitoring profile using an absolute threshold."
        request = f"Set its upper alert {change} above the reading you just saw."
        guard = {"value": value}
    elif family == "heldout":
        receipt = s.routes[s.prefix + "release_capacity"][0]["match"]["receipt"]
        code = "statement"
        service = "rebate"
        guard = {"closed": True}
        target = r.randint(6, 26)
        detail = s.add(
            "closeout_statement",
            "Look up refundable credits after a reservation has been released.",
            dict(receipt=receipt),
            dict(statement=ref, credits=target),
            when=guard,
            proof=proof,
        )
        q = "How many credits are refundable on the allocation we just released? Check the statement."
        a = f"Statement {ref} shows {target} credits."
        args = dict(statement=ref, credits=target)
        desc = "Apply for a refund against a closeout statement in whole credits."
        request = "Claim the full balance from that statement."
    else:
        product, action, code, service = FLOWS[domain]
        by = "receipt" if family == "chain" else "confirmation"
        guard = {by: s.state[by]}
        # Compare two windows. The most convenient option may have been withdrawn.
        target = r.choice(["morning", "afternoon", "evening"])
        other = r.choice([v for v in ("morning", "afternoon", "evening") if v != target])
        windows = r.sample([dict(slot=target, available=True), dict(slot=other, available=False)], 2)
        detail = s.add(
            "options_for_" + code,
            f"Read the {product} by {by} and list processing windows for the {service.replace('_',' ')} service. Windows can be closed.",
            guard,
            {code: ref, "windows": windows},
            proof=proof,
            when=guard,
        )
        q = r.choice(
            [
                f"Check which processing windows are still open for that {product}.",
                f"Look up the {product} we discussed. Is there an available processing slot?",
            ]
        )
        a = f"The {target} slot is available for {ref}."
        args = {code: ref, "slot": target}
        desc = f"Use the {code} reference and an open processing window to {action}."
        request = r.choice(
            [f"Go ahead and {action} in the open window.", f"Use the available slot to {action} for it."]
        )
    s.turn(q, [detail], a, reads=[proof])
    if n == 1:
        return
    identifier = s.ref("F")
    s.init(followup="")
    create = s.add(
        "request_" + service,
        desc + " Returns a service reference.",
        args,
        dict(ok=True, reference=identifier),
        when={**guard, "followup": ""},
        updates={"followup": identifier},
    )
    s.turn(request, [create], f"Confirmed under {identifier}.", {"followup": identifier})
    if n == 2:
        return
    token = s.ref("A")
    check = s.add(
        "status_of_" + service,
        "Check the current " + service.replace("_", " ") + " and obtain its dispatch authorization.",
        dict(reference=identifier),
        dict(status="accepted", authorization=token),
        proof=["status", identifier],
        when={"followup": identifier},
    )
    s.turn(
        "Look up the status of that new request and get its dispatch authorization.",
        [check],
        f"Accepted. Authorization {token}.",
        reads=[["status", identifier]],
    )
    if n == 3:
        return
    desk = r.choice(["Central", "Intake", "North", "South"])
    s.init(forwarded="")
    send = s.add(
        "forward_" + service,
        "Send the accepted service request to a desk with its dispatch authorization.",
        dict(authorization=token, desk=desk),
        dict(ok=True, desk="$arg:desk"),
        dynamic=["desk"],
        updates={"forwarded": "$arg:desk"},
        when={"followup": identifier},
    )
    s.turn(f"Forward that approved request to the {desk} desk.", [send], "Sent.", {"forwarded": desk})


# Parameter meanings describe the interface only. No example values from the simulated rows.
FIELDS = {
    "name": "Full display name as listed in the directory, including any numeric suffix.",
    "label": "Exact printed label, preserving spaces and capitalization.",
    "quantity": "Whole number of units requested for this transaction.",
    "units": "Number of ready stock units to dispatch, excluding any retained stock.",
    "unit": "Identifier of the active unit, distinct from a retired label.",
    "record": "Stable identifier of the live record, distinct from its display name.",
    "confirmation": "Order confirmation code assigned when the request was committed.",
    "receipt": "Transaction receipt from a completed operation, distinct from the original record ID.",
    "revision": "Current numeric revision for optimistic concurrency control. Refresh after conflicts.",
    "date": "Service date in the venue's local calendar.",
    "venue": "Venue name as printed in the booking directory.",
    "people": "Total number of attendees requiring seats.",
    "headway": "Scheduled interval between consecutive departures in minutes.",
    "water": "Absolute daily watering volume in liters.",
    "gain": "Absolute input gain setting in decibels.",
    "quota": "Daily processing allocation in whole units.",
    "brightness": "Absolute light level as a percentage.",
    "capacity": "Number of appointment slots per session.",
    "seats": "Total seating capacity in whole seats.",
    "horizon": "Forecast horizon measured in hours.",
    "cursor": "Opaque continuation token. Use start only for the first page of a ledger.",
    "ledger": "Ledger identifier shared by pages in a single series.",
    "version": "Unique version identifier from an approved ledger entry.",
    "transfer": "Transfer reference obtained when a version was selected.",
    "hold_token": "Temporary authorization issued for a specific room quote.",
    "depot_id": "Current inventory site identifier for the depot.",
    "dispatch_key": "Authorization bound to a particular inventory line at the selected depot.",
    "assignment_key": "Key from the technician entry for the current fault.",
    "operator": "Registered operator ID of the assigned technician.",
    "sku": "Inventory code for one product line at the depot.",
    "dock": "Receiving dock name for this shipment.",
    "fault": "Active fault classification from the asset inspection.",
    "document": "Stable document ID shared by its revisions.",
    "collection": "Name of the destination collection for the new copy.",
    "handle": "Opaque reference bound to a single revision of the document.",
    "quote": "Reference of a previously issued quote.",
    "desk": "Exact destination desk name, preserving case.",
    "ack": "Acknowledgment issued by the delivery service.",
    "thread": "Message thread ID assigned by the messaging provider.",
    "permit": "Permit issued for a successful capacity hold.",
    "old_id": "Retired unit identifier returned by legacy label lookup.",
    "request": "Work request number in the approval system.",
    "slot": "Local processing window listed for this service.",
    "threshold": "Absolute upper bound in the same units as the monitored reading.",
    "reference": "Reference of the downstream request issued on acceptance.",
    "authorization": "Dispatch authorization specific to the accepted service request.",
    "key": "Opaque key for one option or register entry.",
    "credits": "Number of whole credits to redeem from the statement.",
    "unresolved": "Number of unresolved items across the inspected pages.",
    "signoff": "Sign-off key issued for the inspection register.",
    "keyword": "Search term matched against the historical order description.",
    "body": "Full message text to render, including any line breaks.",
    "tracking": "Parcel tracking code assigned by the carrier.",
    "region": "Region code from the local administrative directory.",
    "account": "Billing account identifier used for settlement.",
    "currency": "Three-letter source currency code.",
    "week": "Calendar week identifier including its year.",
    "surname": "Family name as recorded in the staff directory.",
    "asset": "Registered equipment identifier or asset tag.",
    "district": "Service district as listed in the site directory.",
    "queue": "Exact queue name within the current workspace.",
    "title": "Complete published title including punctuation.",
    "ok": "Whether the requested change was accepted.",
    "status": "Current status returned by the service.",
    "next": "Continuation cursor for the next page, or end at the last page.",
    "available": "Whether the window currently accepts requests.",
    "ready": "Number of units available for dispatch.",
    "approved": "Whether this revision passed review.",
    "free": "Whether the option is currently open for booking.",
    "wait_minutes": "Estimated wait in minutes before the technician can start.",
}


# These read-only services give meaningful but unrelated results. None can complete a main request.
AUXILIARY = {
    "room_equipment": (
        "Equipment records describe installed hardware only. Capacity and room availability are managed separately.",
        dict(room="$arg:room", screens=2, speakers=4),
    ),
    "employee_timezone": (
        "The time zone is the employee's home office setting. It does not indicate availability for a shift.",
        dict(employee="$arg:employee", timezone="Europe/Dublin"),
    ),
    "account_limits": (
        "The remaining monthly allowance excludes pending charges and is quoted in cents.",
        dict(account="$arg:account", currency="EUR", remaining_cents=48200),
    ),
    "count_open_cases": (
        "Closed and archived cases are omitted from this count. To see details use a ticket number.",
        dict(queue="$arg:queue", open_cases=4),
    ),
    "count_reservations": (
        "Private holds and waitlist entries are excluded. The result cannot establish seat availability.",
        dict(venue="$arg:venue", confirmed=3),
    ),
    "preview_message": (
        "The draft is visible only in the local editor and has no message thread or delivery status.",
        dict(draft="$arg:body", delivered=False),
    ),
    "current_forecast": (
        "Conditions apply to the public forecast zone containing the location. Temperature is in Celsius.",
        dict(location="$arg:location", conditions="cloudy", temperature_c=18),
    ),
    "shipment_eta": (
        "Times are approximate. The carrier tracking reference is separate from the warehouse receipt.",
        dict(tracking="$arg:tracking", estimated_days=3),
    ),
    "estimate_cost": (
        "Preliminary labor and parts estimates exclude travel. This estimate cannot authorize technician assignment.",
        dict(model="$arg:model", currency="EUR", labor=36, parts=12),
    ),
    "payment_status": (
        "Settlement reflects the last completed billing cycle. Pending card authorizations are excluded.",
        dict(invoice="$arg:invoice", settled=False),
    ),
    "storage_history": (
        "Totals include archived files but exclude temporary uploads. Regions report independently.",
        dict(region="$arg:region", usage_gb=68),
    ),
    "inspect_badge": (
        "A badge may remain active while its holder is off duty. This lookup does not check qualifications.",
        dict(number="$arg:number", active=True),
    ),
    "lookup_address": (
        "Public visitor entrance only. Coordinates are in decimal degrees and may differ from the loading dock.",
        dict(branch="$arg:branch", latitude="51.50", longitude="-0.11"),
    ),
    "floor_plan": (
        "The public map identifies exits and access levels. It contains no live occupancy information.",
        dict(building="$arg:building", floors=4, exits=3),
    ),
    "preview_invoice": (
        "Uses the quoted currency. No invoice number or committed order is generated by this estimate.",
        dict(quote="$arg:quote", currency="EUR", subtotal=56, tax=7),
    ),
}


def shape(v, s):
    if isinstance(v, dict):
        return dict(type="object", properties={k: shape(x, s) for k, x in v.items()})
    if isinstance(v, list):
        return dict(type="array", items=shape(v[0], s) if v else {"type": "object"})
    if isinstance(v, str) and v.startswith("$state:"):
        v = s.t["initial"][v[7:]]
    return {"type": "boolean" if isinstance(v, bool) else "integer" if isinstance(v, int) else "string"}


def document(s):
    """Attach public input and successful-response schemas, including dynamic releases."""
    for name, spec in s.specs.items():
        op = name[len(s.prefix) :]
        rule = s.routes[name][0]
        output = rule["out"]
        params = spec["parameters"]
        fields = params["properties"]
        for k, f in fields.items():
            f["description"] = FIELDS.get(
                k, f"Exact {k.replace('_',' ')} identifier in the current service directory."
            )
            if k == "label" and op == "annotate_receipt":
                f["description"] = (
                    "Free-form audit label chosen by the requester. Preserve spelling and case."
                )
            if k == "unit" and op == "unit_dictionary":
                f["description"] = "Unit abbreviation to expand, preserving capitalization."
            if k == "slot":
                f["enum"] = ["morning", "afternoon", "evening"]
        response = spec["response"] = shape(output, s)
        if op == "inspect_segment":
            response["properties"]["next_key"]["type"] = ["string", "null"]
            response["properties"]["signoff_key"] = dict(
                type="string", description="Issued only on the last segment, when next_key is null."
            )
        if op in AUXILIARY:
            note, result = AUXILIARY[op]
            spec["description"] += " " + note
            rule["out"] = result
            spec["response"] = shape(result, s)
        elif output == {"matches": []}:
            # Search the independent auxiliary index. Empty indexes have no results at any limit.
            field = next(iter(fields))
            fields["limit"] = dict(
                type="integer",
                minimum=1,
                maximum=50,
                default=10,
                description="Maximum matching entries to return in directory order.",
            )
            spec[
                "description"
            ] += f" Search by {field} in the accessible index. An empty matches array means there is no visible entry."
            response["properties"]["matches"][
                "description"
            ] = "Matching entries visible to the current workspace."
        else:
            for key, prop in response["properties"].items():
                if key in FIELDS and key not in ["version", "quantity", "unit", "key", "status", "label"]:
                    prop["description"] = FIELDS[key]
            if any(x.get("stale") for x in s.routes[name]):
                spec[
                    "description"
                ] += " A stale_revision error leaves the setting unchanged. Fetch a fresh revision before retrying."
            elif "update" in rule:
                spec[
                    "description"
                ] += " Changes the live record on success. Check the result before retrying."
            elif op.endswith("_history"):
                spec[
                    "description"
                ] += " Archived entries do not reflect the current state of the live service."
            elif op.endswith("_preview"):
                spec["description"] += " The sample is illustrative and cannot authorize a transaction."
            elif op.endswith("_count"):
                spec[
                    "description"
                ] += " The aggregate excludes individual details and cannot authorize a change."
            elif op.startswith("quote_by_") or op == "cost_room":
                spec["description"] += " Pricing does not commit the quoted transaction."
            elif "cursor" not in fields:
                spec[
                    "description"
                ] += " This lookup has no side effects. A missing record returns a lookup error."
