"""Replayable local services. Agent sees only public schemas, user messages and executed results."""

import copy, sys, json, re
from pathlib import Path
from functools import lru_cache
import jsonschema

SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[1]
V2 = SRC.parent / "multiturn_v2_src"
DATA = SRC.parent / "tool_multiturn_v3"
MODEL = ROOT / "rl_models/qwen3_1_7b_single_v3_step60"
sys.path.insert(1, str(V2))
from tasks import Session as Parent, system, msg, show, single_score, key
from context import CONTEXT_TOOL


def shown(t, n):
    return [s for s in t["tools"] if s["name"] not in t.get("withheld", [])]


@lru_cache(maxsize=2048)
def parser(spec):
    return jsonschema.Draft202012Validator(json.loads(spec))


class Session(Parent):
    """Keep the original respond(), score(), history management and stopping rules."""

    def tools(self):
        return shown(self.t, self.point) + ([CONTEXT_TOOL] if self.ctx.archive.data else [])

    def enabled(self):
        return self.tools() + [
            s
            for s in self.t["tools"]
            if s["name"] in self.t["withheld"]
            and any(s["name"] in t.get("release", []) for t in self.t["turns"][: self.point + 1])
        ]

    def execute(self, c):
        name, a = c["name"], c["arguments"]
        schema = next((x for x in self.enabled() if x["name"] == name), None)
        if schema is None:
            return {"error": "unknown_tool"}
        if not parser(key(schema["parameters"])).is_valid(a):
            return {"error": "invalid_parameters"}
        if name == "context_read":
            return self.ctx.archive.read(**a)
        # Services are tables over a bounded sandbox, with typed parameters and mutable fields.
        for rule in self.t["services"][name]:
            if any(a.get(k) != v for k, v in rule["match"].items()):
                continue
            if any(self.state[k] != v for k, v in rule.get("when", {}).items()):
                continue
            if any(tuple(r) not in self.read for r in rule.get("need", [])):
                continue
            if rule.get("stale") and self.race:
                self.race = False
                self.read.discard(tuple(rule["stale"]))
                self.rev[next(iter(self.rev))] += 1
                return {
                    "error": "stale_revision",
                    "hint": "Read the live revision again. Retry with the fresh revision.",
                }
            if rule.get("before_race") is not None and self.race != rule["before_race"]:
                continue

            def materialize(v):
                if isinstance(v, dict):
                    return {k: materialize(u) for k, u in v.items()}
                if isinstance(v, list):
                    return [materialize(u) for u in v]
                if isinstance(v, str):
                    if v.startswith("$arg:"):
                        return a[v[5:]]
                    if v.startswith("$state:"):
                        return self.state[v[7:]]
                return v

            updates = materialize(rule.get("update", {}))
            if updates:
                if self.goal.get("pause"):
                    self.fail("premature_mutation")
                    return {"error": "not_authorized"}
                for k, v in updates.items():
                    self.state[k] = v
                    self.rev[k] += 1
                    self.writes.add(k)
                # Invalidate pre-update observations of a changed live value.
                if "value" in updates:
                    self.read.difference_update([q for q in self.read if q[0] == "live"])
                self.changes += 1
                if any(self.state[k] != self.goal["state"][k] for k in updates):
                    self.fail("unrequested_mutation")
            if "proof" in rule:
                self.read.add(tuple(rule["proof"]))
            return materialize(rule["out"])
        return {
            "error": "no_match",
            "message": "No matching record or prerequisites not met in the current workspace.",
        }
