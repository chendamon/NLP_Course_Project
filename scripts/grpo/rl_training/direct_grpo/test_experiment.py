"""CPU-only checks. Existing runs are read-only fixtures."""

import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import experiment as exp
import compare as analysis


class Experiment(unittest.TestCase):
    def test_controlled_settings(self):
        old = exp.read(exp.CONTROL / "rl/config.json")
        for arm in exp.ARMS:
            cfg = exp.config(arm, Path("/tmp/never-run"))
            self.assertEqual(cfg["stage"], "rl")
            self.assertIsNone(cfg["resume_checkpoint"])
            self.assertEqual(cfg["model"], cfg["reference_model"])
            self.assertNotIn("sft/checkpoints", cfg["model"])
            self.assertEqual(
                {k for k, v in old.items() if cfg.get(k) != v},
                {"model", "reference_model", "output", "fingerprint"},
            )
        self.assertNotEqual(*exp.starts().values())
        self.assertEqual(exp.audit_schedule(old), 480)

    def test_sources(self):
        self.assertEqual(
            exp.sources(exp.config("v3", Path("/tmp"))),
            dict(rl_from_v3_train=320, rl_from_v3_dev=0, dev_from_v3_train=0, dev_from_v3_dev=148),
        )

    def test_preflight_has_no_run(self):
        cmd = exp.baseline_command(Path("/tmp/never-run"), "0,1,2,3,4,5,6,7", 19200, False)
        self.assertNotIn("--run", cmd)
        self.assertIn("--preflight", cmd)
        self.assertIn("--protocol-canary", cmd)
        self.assertIn("four-groups", cmd)
        for path in exp.starts().values():
            self.assertIn(path, cmd)
        json.dumps(cmd)

    def test_paired_and_dev(self):
        ref = exp.read(analysis.CTRL_END / "provenance.json")
        s = analysis.load_model(analysis.CTRL_START, "base", ref)
        r = analysis.load_model(analysis.CTRL_END, "rl", ref)
        self.assertEqual(analysis.paired(s, r), [36, 15, 33, 18])
        self.assertEqual(len(s["ids"]), 4425)
        dev = list(analysis.training_rows(exp.CONTROL / "rl"))
        self.assertEqual(len(dev), 7)
        self.assertEqual(dev[-1][1:3], [443, 306])
        self.assertEqual(sum(v[-1] for v in dev), 217)

    def test_report_on_historical_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "initial").symlink_to(analysis.CTRL_START, target_is_directory=True)
            for arm in exp.ARMS:
                (out / arm).symlink_to(exp.CONTROL / "rl", target_is_directory=True)
            analysis.compare(out)
            self.assertEqual(len((out / "paired.csv").read_text().splitlines()), 4426)
            self.assertIn("comparison.md", [p.name for p in out.iterdir()])

    def test_order_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            info = {"gpus": "0,1,2,3,4,5,6,7"}
            order = []

            def note(stage):
                def f(root, arm, *_):
                    order.append((stage, arm))

                return f

            with patch.object(exp, "baseline"), patch.object(
                exp, "train_one", side_effect=note("train")
            ), patch.object(exp, "evaluate_one", side_effect=note("eval")), patch.object(
                analysis, "compare"
            ) as report:
                exp.execute(root, info)
                self.assertEqual(
                    order, [("train", "raw"), ("eval", "raw"), ("train", "v3"), ("eval", "v3")]
                )
                report.assert_called_once()
            with patch.object(exp, "baseline"), patch.object(
                exp, "train_one", side_effect=RuntimeError("simulation")
            ), patch.object(exp, "evaluate_one") as evaluate:
                with self.assertRaises(RuntimeError):
                    exp.execute(root, info)
                evaluate.assert_not_called()
                self.assertEqual(exp.read(root / "status.json")["status"], "failed")


if __name__ == "__main__":
    unittest.main()
