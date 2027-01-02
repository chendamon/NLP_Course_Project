"""CPU checks. Exercise the actual collect loop and inherited scoring without training a model."""

from pathlib import Path
import unittest, json, itertools
from collections import Counter
from types import SimpleNamespace
import worker
import policy, sampling, run_v3
from world import DATA, MODEL, Parent, Session
from tasks import show
from transformers import AutoTokenizer
from protocol import parse_output


def load(split, name):
    with (DATA / split / (name + ".jsonl")).open() as f:
        return list(map(json.loads, f))


class Replay:
    def __init__(self, seq):
        self.seq = iter(seq)

    def generate(self, ids, limit, greedy=False):
        return dict(text=next(self.seq), truncated=False)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        worker.install()
        cls.tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
        cls.train = load("rl", "tasks")
        cls.dev = load("dev", "tasks")
        cls.refs = {t["id"]: t["turns"] for s in ("rl", "dev") for t in load(s, "reference")}

    def test_schedule(self):
        pool = policy.buckets(self.train)
        cfg = dict(world_size=8, groups_per_rank=1, seed=42, retention_ratio=0.5, sampling="control")

        def plan(n):
            return Counter(
                policy.bucket(worker.train.schedule(pool, cfg, i // 8, i % 8, 0, 0)) for i in range(n)
            )

        self.assertEqual(plan(480), dict(multi=240, no_call=60, semantic=60, ordinary=60, parallel=60))
        cfg.update(retention_ratio=0.35, sampling="focus")
        self.assertEqual(plan(100), sampling.WEIGHTS)
        self.assertEqual(plan(480)["multi"], 312)
        for i in range(480):
            a, b = [worker.train.schedule(pool, cfg, i // 8, i % 8, 0, z) for z in [0, 1]]
            self.assertEqual(policy.bucket(a), policy.bucket(b))
            self.assertNotEqual(a["id"], b["id"])

    def test_separation(self):
        def tags(rows):
            return {
                v
                for t in rows
                for v in (t["group_id"], t["id"], *[x["name"].lower() for x in t["tools"]])
            }

        self.assertFalse(tags(self.train) & tags(self.dev))
        self.assertFalse(any("source_id" in t for t in self.dev))
        for rows in (self.train, self.dev):
            for t in rows:
                if t["kind"] == "multi":
                    self.assertTrue(16 <= len(t["tools"]) - len(t["withheld"]) <= len(t["tools"]) <= 35)
                    self.assertTrue(3 <= len(t["turns"]) <= 7)

    def test_worker(self):
        self.assertIs(Session.score, Parent.score)
        self.assertIs(Session.respond, Parent.respond)
        cfg = dict(episode_steps=48, turn_steps=12, max_new_tokens=1024)
        modes = {}
        for t in self.train + self.dev:
            modes.setdefault(t["mode"], t)
        for mode, t in modes.items():
            with self.subTest(mode=mode):
                answers = (
                    itertools.chain.from_iterable(self.refs[t["id"]])
                    if t["kind"] == "multi"
                    else [show(t["calls"]) or t["answer"]]
                )
                r = worker.train.collect(t, self.tok, Replay(answers), cfg)
                self.assertTrue(r["success"])
                self.assertEqual(r["reward"], 1.0)

    def at(self, t, j):
        e = Session(t, self.tok)
        for turn in self.refs[t["id"]][:j]:
            for a in turn:
                e.respond(a)
        return e

    def test_unavailable(self):
        t = next(t for t in self.train if t["mode"] == "resume_tool")
        j = next(j for j, g in enumerate(t["turns"]) if g.get("release"))
        action = self.refs[t["id"]][j][0]
        ep = self.at(t, j - 1)
        self.assertEqual(ep.execute(parse_output(action)[1][0])["error"], "unknown_tool")
        ep = self.at(t, j)
        self.assertFalse(any(x["name"] == t["withheld"][0] for x in ep.tools()))
        self.assertIn(t["withheld"][0], ep.dialog[-1]["content"])
        ep.respond("Done.")
        self.assertEqual(ep.failure, "premature_stop_or_state")

    def test_wrong_quantity(self):
        t = next(t for t in self.train if t["mode"] == "resume_parameter")
        j = next(j for j, g in enumerate(t["turns"]) if g.get("pause")) + 1
        ep = self.at(t, j)
        c = parse_output(self.refs[t["id"]][j][0])[1][0]
        c["arguments"]["quantity"] += 1
        ep.respond(show([c]))
        self.assertEqual(ep.failure, "unrequested_mutation")
        self.assertEqual(ep.score(), -1.0)

    def test_read_after_write(self):
        t = next(t for t in self.train if t["mode"] == "conditional")
        j = next(j for j, g in enumerate(t["turns"]) if "value" in g["changed"])
        ep = self.at(t, j)
        write, read, end = self.refs[t["id"]][j]
        for x in (read, write, end):
            ep.respond(x)
        self.assertEqual(ep.failure, "premature_stop_or_state")

    def test_incomplete_restore(self):
        cases = [t for t in self.train if t["mode"] == "still_missing"]
        self.assertEqual(len(cases), 30)
        self.assertEqual(sum(bool(t["turns"][-1].get("pause")) for t in cases), 10)
        for t in cases:
            j = next(j for j, g in enumerate(t["turns"]) if g.get("release"))
            self.assertEqual(t["turns"][j].get("pause"), "tool_restore")
            ep = self.at(t, j)
            place, preview = t["withheld"]
            self.assertNotIn(place, {x["name"] for x in ep.enabled()})
            self.assertIn(preview, {x["name"] for x in ep.enabled()})
            ep.respond(show([dict(name=preview, arguments=t["services"][preview][0]["match"])]))
            ep.respond("I cannot submit it.")
            self.assertEqual(ep.failure, "call_when_blocked")
            if j + 1 < len(t["turns"]):
                ep = self.at(t, j + 1)
                self.assertIn(place, {x["name"] for x in ep.enabled()})
                ep.respond("I still cannot submit it.")
                self.assertEqual(ep.failure, "premature_stop_or_state")

    def test_linked_identifiers(self):
        for family in ("basic", "repair", "chain", "information", "tools", "heldout"):
            t = next(
                t
                for t in self.train + self.dev
                if t.get("family") == family and t.get("linked_tail", 0) >= 2
            )
            j = len(t["turns"]) - t["linked_tail"] + 1
            ep = self.at(t, j)
            c = parse_output(self.refs[t["id"]][j][0])[1][0]
            result = ep.log[-1]["result"]
            arg = next(k for k, v in c["arguments"].items() if isinstance(v, str) and result.get(k) == v)
            self.assertNotIn(c["arguments"][arg], t["turns"][j]["user"])
            c["arguments"][arg] = "L00000"
            ep.respond(show([c]))
            self.assertEqual(ep.log[-1]["result"]["error"], "no_match")
            ep.respond("Finished.")
            self.assertEqual(ep.failure, "premature_stop_or_state")

    def test_schema_delivery(self):
        import ast

        for t in self.train + self.dev:
            if t["kind"] != "multi":
                continue
            by_name = {s["name"]: s for s in t["tools"]}
            for spec in by_name.values():
                self.assertTrue(
                    all(p.get("description") for p in spec["parameters"]["properties"].values())
                )
                self.assertIn("response", spec)
            for g in t["turns"]:
                if "release" in g:
                    self.assertEqual(
                        ast.literal_eval(g["user"].splitlines()[0]), [by_name[k] for k in g["release"]]
                    )

    def test_new_clarifications(self):
        for slot in ["label", "queue"]:
            t = next(
                t
                for t in self.train
                if t.get("slot") == slot and any(g.get("pause") == "clarify" for g in t.get("turns", []))
            )
            j = next(j for j, g in enumerate(t["turns"]) if g.get("pause"))
            ep = self.at(t, j)
            for a in self.refs[t["id"]][j + 1]:
                ep.respond(a)
                if ep.done:
                    break
            self.assertEqual(ep.failure, "premature_mutation")

    def test_dependency(self):
        t = next(t for t in self.train if t["mode"] == "warehouse")
        j = next(j for j, g in enumerate(t["turns"]) if "workflow" in g["changed"])
        ep = self.at(t, j)
        ep.respond(self.refs[t["id"]][j][2])
        self.assertEqual(ep.log[-1]["result"]["error"], "no_match")
        ep.respond("Done.")
        self.assertFalse(ep.success)


if __name__ == "__main__":
    unittest.main()
