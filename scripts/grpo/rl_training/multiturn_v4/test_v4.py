"""CPU regression and actual optimizer/backprop tests. No model downloads."""

import argparse, hashlib, json, itertools, tempfile, unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
import run_v4, worker, learning, schedule_v4, post_v4
from environment import Session, MODEL, DATA, pause_ok, parse_output, show
from transformers import AutoTokenizer


def read(split, filename):
    with (DATA / split / (filename + ".jsonl")).open() as f:
        return list(map(json.loads, f))


class Replay:
    def __init__(self, seq, truncate=False):
        self.seq = iter(seq)
        self.truncate = truncate
        self.device = torch.device("cpu")

    def generate(self, ids, limit, greedy=False):
        return dict(
            text=next(self.seq),
            truncated=self.truncate,
            prompt_sha256=hashlib.sha256(str(ids).encode()).hexdigest(),
            response_ids=[1, 2],
            prompt_ids=ids,
            old_logprobs=[-1.0, -2.0],
        )


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
        cls.rows = read("rl", "tasks")
        cls.dev = read("dev", "tasks")
        cls.pool = schedule_v4.pools(cls.rows)
        cls.refs = {r["id"]: r["turns"] for split in ["rl", "dev"] for r in read(split, "reference")}
        cls.modes = {r["mode"]: r for r in cls.rows}
        cls.cfg = run_v4.configuration(
            SimpleNamespace(
                gpus="0,1,2,3,4,5,6,7",
                steps=None,
                resume=None,
                output=None,
                sampling=None,
                smoke=False,
                max_new_tokens=None,
                reward=None,
            ),
            argparse.ArgumentParser(),
        )

    def replay(self, mode, seq=None, method="staged", truncated=False):
        t = self.modes[mode]
        return learning.collect(
            t,
            self.tok,
            Replay(
                seq if seq is not None else itertools.chain.from_iterable(self.refs[t["id"]]), truncated
            ),
            dict(self.cfg, reward=method),
        )

    def test_pair(self):
        serial, parallel = self.modes["serial"], self.modes["independent"]
        self.assertEqual(serial["tools"], parallel["tools"])
        self.assertEqual(serial["group_id"], parallel["group_id"])
        self.assertEqual(self.replay("independent")["reward"], 1.0)
        self.assertTrue(self.replay("independent")["first_batch"])
        r = self.replay("serial")
        self.assertTrue(r["events"][1]["grounded"])
        self.assertFalse(r["first_batch"])
        self.assertEqual(r["reward"], 1.0)

    def test_bad_batch(self):
        first = self.refs[self.modes["serial"]["id"]][0]
        c1, c2 = [parse_output(x)[1][0] for x in first[:2]]
        c2["arguments"]["site_id"] = c1["arguments"]["name"]
        r = self.replay("serial", [show([c1, c2]), "Finished."])
        self.assertTrue(r["events"][0]["dependency_error"])
        self.assertLess(r["events"][0]["local"], 0)
        self.assertFalse(r["success"])

    def test_all_zero_progress(self):
        group = [self.replay("serial", ["done"], truncated=True) for _ in range(3)] + [
            self.replay("serial", ["done"])
        ]
        info = learning.assign(group, "staged")
        self.assertEqual(info["positive"], 0)
        self.assertTrue(learning.needs_retry(info, self.cfg))
        self.assertLessEqual(group[-1]["windows"][0]["advantage"], 0)

    def test_truncated_parseable_call(self):
        cmd = self.refs[self.modes["serial"]["id"]][0][0]
        r = self.replay("serial", [cmd], truncated=True)
        self.assertEqual(r["trace"], [])
        self.assertEqual(r["failure"], "truncated")

    def test_partial_and_complete(self):
        first = self.refs[self.modes["serial"]["id"]][0]
        group = [
            self.replay("serial", first + ["<tool_call>bad"]),
            self.replay("serial"),
            self.replay("serial", ["done"]),
            self.replay("serial", [first[0], "done"]),
        ]
        s = learning.assign(group, "staged")
        self.assertTrue(s["mixed"])
        self.assertGreater(group[1]["reward"], max(x["reward"] for x in group if not x["success"]))
        self.assertGreater(group[0]["reward"], group[2]["reward"])
        self.assertTrue(all(w["advantage"] >= 0 for w in group[0]["windows"][:-1]))
        self.assertLessEqual(group[0]["windows"][-1]["advantage"], 0)
        self.assertEqual(s["positive_unverified"], 0)
        self.assertGreater(s["positive"], 0)

    def test_pause(self):
        self.assertTrue(
            pause_ok("tool_restore", "quantity", "The system does not support holding units.")
        )
        self.assertFalse(pause_ok("clarify", "quantity", "Please provide the permit number?"))
        self.assertFalse(pause_ok("clarify", "queue", "Which number?"))
        self.assertTrue(pause_ok("clarify", "label", "Which audit label?"))
        for m in ["ask_quantity", "restore_booking"]:
            r = self.replay(m)
            self.assertTrue(r["success"])
            self.assertTrue(r["events"][-2]["resume"])
            self.assertTrue(r["events"][-2]["grounded"])
            first, wait, last = self.refs[r["task_id"]]
            early = self.replay(m, first + [last[0]])
            self.assertFalse(early["success"])
            self.assertIn(early["failure"], ["premature_mutation", "call_when_blocked"])

    def test_contrast(self):
        group = [self.replay("serial", ["done"], method="outcome", truncated=True) for _ in range(3)] + [
            self.replay("serial", ["done"], method="outcome")
        ]
        learning.assign(group, "outcome")
        self.assertAlmostEqual(group[-1]["windows"][0]["advantage"], 1.5, places=4)

    def test_curriculum(self):
        def ids(cfg):
            return [schedule_v4.schedule(self.pool, cfg, i // 8, i % 8) for i in range(480)]

        cur = ids(self.cfg)
        self.assertEqual(cur, ids(dict(self.cfg, max_new_tokens=2048)))
        self.assertEqual(
            Counter(t["id"] for t in cur), Counter(t["id"] for t in ids(dict(self.cfg, sampling="fixed")))
        )
        for i, expected in enumerate([(56, 20, 4), (32, 28, 20), (16, 24, 40)]):
            c = Counter(schedule_v4.tier(t) for t in cur[i * 160 : (i + 1) * 160])
            self.assertEqual(tuple(c[k] for k in schedule_v4.TIERS), expected)
        self.assertEqual(
            {t["group_id"] for t in cur if t["mode"] == "serial"},
            {t["group_id"] for t in cur if t["mode"] == "independent"},
        )
        for i, t in enumerate(cur):
            other = schedule_v4.schedule(self.pool, self.cfg, i // 8, i % 8, 1)
            self.assertNotEqual(t["id"], other["id"])
            self.assertEqual(schedule_v4.tier(t), schedule_v4.tier(other))

    def test_validation(self):
        tasks = worker.validation_set(self.dev, True) + [
            next(t for t in self.dev if t["mode"] == m)
            for m in ["independent", "serial", "restore_booking", "ask_quantity", "cursor_pair"]
        ]
        seq = []
        for t in tasks:
            if t["kind"] == "multi":
                seq.extend(itertools.chain.from_iterable(self.refs[t["id"]]))
            else:
                seq.append(show(t["calls"]) or t["answer"])
        # Validation shares a GPU RNG saver with checkpointing. Stub only CUDA RNG on the CPU.
        with tempfile.TemporaryDirectory() as d, patch.object(
            torch.cuda, "get_rng_state", return_value=torch.zeros(1, dtype=torch.uint8)
        ), patch.object(torch.cuda, "set_rng_state"):
            v = worker.validate(
                torch.nn.Identity(),
                self.tok,
                Replay(seq),
                tasks,
                dict(self.cfg, output=d, smoke=True),
                0,
                0,
                1,
            )
            self.assertEqual(v["passed"], len(tasks))
            self.assertEqual(v["diagnostics"]["bridge"]["clarify_resume_pass"], 1)
            self.assertEqual(v["diagnostics"]["bridge"]["tool_restore_resume_pass"], 1)

    def test_retry(self):
        t = self.modes["serial"]
        seq = ["done"] * 4 + list(itertools.chain.from_iterable(self.refs[t["id"]])) + ["done"] * 3
        with tempfile.TemporaryDirectory() as d, patch.object(worker, "schedule", return_value=t):
            group, stats = worker.sample_group(
                self.pool, dict(self.cfg, output=d), 0, 0, self.tok, Replay(seq)
            )
            self.assertEqual(stats["attempts"], 2)
            self.assertEqual(group[0]["attempt"], 1)
            self.assertTrue(stats["mixed"])

    def test_backward(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Embedding(6, 6)

            def forward(self, input_ids, logits_to_keep, **kwargs):
                return SimpleNamespace(logits=self.w(input_ids)[:, -logits_to_keep:, :])

        model = Tiny()
        dev = torch.device("cpu")
        w = dict(prompt_ids=[0, 3], response_ids=[1, 2], advantage=0.75)
        w["old_logprobs"] = (
            worker.token_logprobs(model, w["prompt_ids"], w["response_ids"], dev).detach().tolist()
        )
        stats = {k: 0.0 for k in ["policy_loss", "kl", "old_recompute_max_abs", "clip_fraction"]}
        worker.accumulate(dict(kind="multi", windows=[w]), model, model, dev, self.cfg, stats)
        self.assertTrue(torch.isfinite(model.w.weight.grad).all())
        self.assertGreater(model.w.weight.grad.norm().item(), 0)
        self.assertAlmostEqual(stats["policy_loss"], -0.75 / 4, places=5)

    def test_post(self):
        self.assertEqual(post_v4.launch.HERE, Path(__file__).resolve().parent)
        self.assertTrue((post_v4.post_train.HERE / "export.py").is_file())


if __name__ == "__main__":
    unittest.main()
