import unittest, json, sys
from pathlib import Path
from collections import Counter
from policy import buckets, schedule, metrics, bucket

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "rl_data/multiturn_v2_src"))
from generate import parallel, semantic, contrast
from workflows import workflow, MODES
from tasks import show, call, Session, single_score, parse_output


def tasks(split):
    with (ROOT / "rl_data/tool_multiturn_v2" / split / "tasks.jsonl").open() as f:
        return [json.loads(l) for l in f]


class V2Tests(unittest.TestCase):
    def test_handoff(self):
        import tempfile
        from launch import select_handoff

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = dict(model="base", fingerprint="test")

            def record(i, score, rate):
                return dict(
                    step=i,
                    selection_score=score,
                    success_rates=dict(parallel=rate, ordinary=0.9, semantic=0.8, no_call=0.8),
                )

            for i in (10, 25):
                p = root / "checkpoints" / f"step_{i:06d}"
                p.mkdir(parents=True)
                (p / "complete.json").write_text(json.dumps(cfg))
            f = root / "validation_metrics.jsonl"
            f.write_text(json.dumps(record(0, 0.7, 0.8)) + "\n" + json.dumps(record(10, 0.85, 0.0)) + "\n")
            self.assertEqual(select_handoff(root, cfg)["hf_model"], "base")
            f.write_text(f.read_text() + json.dumps(record(25, 0.79, 0.75)) + "\n")
            self.assertEqual(select_handoff(root, cfg)["step"], 25)

    def test_parallel(self):
        t = parallel("rl", 4, True)
        c = t["calls"]
        self.assertEqual(single_score(t, show(c[::-1]))[0], 1.0)
        self.assertFalse(single_score(t, show(c[:-1]))[1])
        self.assertLess(single_score(t, show(c + [c[0]]))[0], 1.0)
        self.assertLess(single_score(t, show(c) + "<tool_call>{}</tool_call>")[0], 0.0)

    def test_negative_and_counterpart(self):
        for i in range(5):
            bad, good = contrast("sft", i)
            text = show(good["calls"])
            self.assertEqual(single_score(bad, text)[0], -1)
            self.assertEqual(single_score(good, text)[0], 1)
            self.assertEqual(single_score(bad, "Please clarify.")[0], 1)
            self.assertEqual(single_score(bad, "[{}]")[0], -1)

    def test_semantic(self):
        for i in range(6):
            t = semantic("rl", i)
            self.assertEqual(single_score(t, show(t["calls"]))[0], 1)
        self.assertEqual(t["mode"], "semantic")
        t = semantic("sft", 4)
        k, c = parse_output(show(t["calls"]))
        c[0]["arguments"]["options"]["speed"] = "quickest"
        self.assertEqual(single_score(t, show(c))[0], 0.3)

    def test_loop_and_wrong_stop(self):
        t, oracle = workflow("dev", 0)
        ep = Session(t, None)
        for _ in range(3):
            ep.respond(oracle[0][0])
        self.assertEqual(ep.failure, "repeat_loop")
        self.assertLess(ep.score(), 0)
        ep = Session(t, None)
        ep.respond("Done.")
        self.assertEqual(ep.failure, "premature_stop_or_state")

    def test_complete_and_counterfactual(self):
        for idx in range(100):
            t, oracle = workflow("dev", idx)
            ep = Session(t, None)
            for turn in oracle:
                for text in turn:
                    ep.respond(text)
            self.assertTrue(ep.success)
            self.assertEqual(ep.score(), 1)
        t, oracle = workflow("dev", MODES.index("clarify"))
        ep = Session(t, None)
        ep.respond(oracle[1][0])
        self.assertEqual(ep.failure, "premature_mutation")

    def test_schedule(self):
        pool = buckets(tasks("rl"))
        cfg = {"world_size": 8, "groups_per_rank": 1, "retention_ratio": 0.5, "seed": 42}
        ids = set()
        counts = Counter()
        for i in range(60):
            for r in range(8):
                t = schedule(pool, cfg, i, r, 0, 0)
                again = schedule(pool, cfg, i, r, 0, 1)
                self.assertNotEqual(t["id"], again["id"])
                self.assertEqual(bucket(t), bucket(again))
                ids.add(t["id"])
                counts[bucket(t)] += 1
        self.assertEqual(len(ids), 480)
        self.assertEqual(counts, dict(multi=240, parallel=60, no_call=60, semantic=60, ordinary=60))

    def test_checkpoint_selection(self):
        rows = tasks("dev")
        for r in rows:
            r.update(success=True, repeats=0, failure=None)
        perfect = metrics(rows, 0, False)["selection_score"]
        for r in rows:
            if bucket(r) == "parallel":
                r.update(success=False, failure="count")
        self.assertLess(metrics(rows, 1, False)["selection_score"], perfect - 0.25)

    def test_isolation(self):
        seen = set()
        tools = set()
        queries = set()
        for split in ["sft", "rl", "dev"]:
            rows = tasks(split)
            ids = {r["id"] for r in rows}
            self.assertEqual(len(ids), len(rows))
            names = {t["name"].lower() for r in rows for t in r["tools"]}
            text = {r["user"].casefold() if "user" in r else r["turns"][0]["user"].casefold() for r in rows}
            self.assertFalse(ids & seen or names & tools or text & queries)
            seen.update(ids)
            tools.update(names)
            queries.update(text)
            if split == "dev":
                self.assertEqual(len({r["group_id"] for r in rows if r["kind"] == "multi"}), 100)


if __name__ == "__main__":
    unittest.main()
