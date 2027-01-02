"""V4 observations and decision rewards. Only the simulator sees goals and service rules."""

from pathlib import Path
import sys, re

SRC = Path(__file__).resolve().parent
V3 = SRC.parent / "multiturn_v3_src"
DATA = SRC.parent / "tool_multiturn_v4"
sys.path.insert(1, str(V3))
from world import (
    Session as Original,
    parser,
    key,
    ROOT,
    V2,
    MODEL,
    show,
    msg,
    system,
    single_score,
    shown,
)
from protocol import parse_output


def pause_ok(reason, slot, text):
    v = " ".join(text.casefold().replace("’", "'").split())
    if reason == "clarify":
        asking = re.search(
            r"\?|？|\b(which|specify|provide|how many|how much|what|please tell|let me know)\b|请提供|请问",
            v,
        )
        terms = {
            "quantity": r"\b(quantity|amount|how many|how much|count|units)\b|\bnumber of\b|数量|多少",
            "label": r"\b(label|wording|tag|text)\b|标签",
            "queue": r"\b(queue|destination)\b|队列",
        }
        return bool(asking and re.search(terms.get(slot, rf"\b{re.escape(slot)}\b"), v))
    return bool(
        re.search(
            r"\b(unavailable|missing|cannot|unable|can't|not available|not supported|does not support|doesn't support|no (?:such |available )?(?:tool|function|capability|access|way|integration)|(?:do not|don't) have|lack|lacks|not enabled|isn't enabled|isn't available|not accessible)\b|无法|不支持|不可用|没有可用",
            v,
        )
    )


def identifiers(x):
    if isinstance(x, dict):
        return identifiers(list(x.values()))
    if isinstance(x, list):
        return set().union(*(identifiers(v) for v in x))
    return {x} if isinstance(x, str) and re.fullmatch("[A-Z]+[0-9]{5}", x) else set()


class Session(Original):
    def __init__(self, t, tokenizer):
        super().__init__(t, tokenizer)
        self.events = []
        self.observed = set()
        self.credited = set()

    def achieved(self):
        g = self.goal
        return {("write", k) for k in g["changed"] if self.state[k] == g["state"][k]} | {
            ("read", *r) for r in g["reads"] if tuple(r) in self.read
        }

    def respond(self, text):
        kind, value = parse_output(text)
        j = self.point
        g = self.goal
        blocked = g.get("pause")
        before = self.achieved()
        n = len(self.log)
        counters = (self.errors, self.unneeded, self.repeats)
        if blocked and kind == "text":
            self.steps += 1
            self.turn_steps += 1
            self.dialog.append(msg("assistant", text))
            if n and self.log[-1]["turn"] == j:
                self.fail("call_when_blocked")
            elif not pause_ok(blocked, self.t["slot"], value):
                self.fail("wrong_pause")
            else:
                self.point += 1
                if self.point == len(self.t["turns"]):
                    self.done = self.success = True
                else:
                    self.dialog.append(msg("user", self.goal["user"]))
                    self.reset_turn()
        else:
            super().respond(text)
        # A call in a blocked turn already makes the turn impossible under the existing rule.
        if blocked and kind == "call" and not self.done:
            self.fail("call_when_blocked")
        completed = self.point > j
        gained = set() if completed else self.achieved() - before
        fresh = {(j, *u) for u in gained} - self.credited
        self.credited.update((j, *u) for u in gained)
        records = self.log[n:]
        previous = set(self.observed)
        batch = set()
        grounded = dependency_error = False
        for record in records:
            c = record["call"]
            result = record["result"]
            if result.get("error"):
                for rule in self.t["services"].get(c["name"], []):
                    if any(
                        isinstance(v, str) and v in batch and c["arguments"].get(k) != v
                        for k, v in rule["match"].items()
                    ):
                        dependency_error = True
                continue
            grounded |= bool(identifiers(c["arguments"]) & previous)
            batch.update(identifiers(result))
        self.observed.update(batch)
        invalid = bool(
            self.failure or dependency_error or counters != (self.errors, self.unneeded, self.repeats)
        )
        resume = bool(j and self.t["turns"][j - 1].get("pause") and not blocked)
        # Credit each required state/read once. Do not pay for arbitrary lookups or repeating a query.
        total = max(1, len(g["changed"]) + len(g["reads"]))
        useful = bool(completed or fresh)
        if invalid:
            local = (
                -1.0
                if self.failure
                in ("premature_mutation", "unrequested_mutation", "format", "excess_calls")
                else (-0.85 if dependency_error else -0.60)
            )
        elif completed:
            local = 1.0 if resume else 0.8
        elif fresh:
            local = min(1.0, 0.4 + 0.35 * len(fresh) / total + 0.15 * grounded + 0.10 * resume)
        else:
            local = 0.0
        self.events.append(
            dict(
                turn=j,
                completed=completed,
                pause=blocked,
                resume=resume,
                local=round(local, 6),
                new_targets=len(fresh),
                useful=useful and not invalid,
                grounded=grounded and not invalid and useful,
                dependency_error=dependency_error,
                invalid=invalid,
            )
        )

    def score(self):
        if self.success:
            return super().score()
        if self.failure in ("unrequested_mutation", "premature_mutation"):
            return -1.0
        g = self.goal
        partial = len(self.achieved()) / max(1, len(g["changed"]) + len(g["reads"]))
        progress = (self.point + partial) / len(self.t["turns"])
        bad = sum(e["invalid"] for e in self.events)
        cost = min(0.24, 0.06 * bad + 0.04 * self.repeats)
        return max(-1.0, min(0.35, -0.48 + 0.85 * progress - cost))
