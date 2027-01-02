"""Direct GRPO ablation. Reuse the completed control's RL configuration and trainer."""

import os
import argparse
import contextlib
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "multiturn_v2"
ROOT = HERE.parents[1]
sys.path.insert(0, str(V2))
import launch
import post_train as post
from policy import buckets, schedule
from post_train import read, write

CONTROL = Path(os.environ.get("GRPO_CONTROL", V2 / "runs/control"))
OLD = ROOT / "bfcl_runs/single_v3_step60_four_groups_v1"
BFCL = ROOT / "bfcl_full"
STEP = "step_000060"
ARMS = ("raw", "v3")


def starts():
    plan = read(OLD / "plan.json")
    return dict(raw=plan["base_model"], v3=plan["rl_model"])


def config(arm, root):
    old = read(CONTROL / "rl/config.json")
    if old["stage"] != "rl" or old["steps"] != 60 or old["world_size"] != 8 or old["smoke"]:
        raise ValueError("Wrong control")
    start = starts()[arm]
    old.pop("fingerprint")
    return dict(old, model=start, reference_model=start, output=str(root / arm), resume_checkpoint=None)


def rows(path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def audit_schedule(cfg):
    pool = buckets(list(rows(Path(cfg["data"]) / "rl/tasks.jsonl")))
    first = {}
    for rank in range(8):
        for t in rows(CONTROL / "rl/sampling" / f"rank{rank}.jsonl"):
            if t["attempt"] == 0:
                first[t["step"], rank] = t["task"]
    if len(first) != 480:
        raise ValueError("Incomplete control schedule")
    for (step, rank), expected in first.items():
        if schedule(pool, cfg, step - 1, rank, 0, 0)["id"] != expected:
            raise ValueError("First-sampled task differs from control")
    return len(first)


def sources(cfg):
    old = list(rows(ROOT / "rl_data/tool_single_v3/manifest.jsonl"))
    counts = {}
    for split in ("rl", "dev"):
        data = list(rows(Path(cfg["data"]) / split / "tasks.jsonl"))
        for source in ("train", "dev"):
            pool = {r["index"] for r in old if r["output_split"] == source}
            shared = {t["id"] for t in data if t.get("source_id") in pool}
            counts[f"{split}_from_v3_{source}"] = sum(
                t["id"] in shared or bool(shared.intersection(t.get("parents", []))) for t in data
            )
    return counts


def available_port(start=19200):
    for port in range(start, start + 800, 10):
        try:
            with contextlib.ExitStack() as stack:
                for i in range(8):
                    stack.enter_context(socket.socket()).bind(("127.0.0.1", port + i))
                return port
        except OSError:
            continue
    raise RuntimeError("No free range of eight local ports")


def baseline_command(out, gpus, port, run):
    opts = SimpleNamespace(gpus=gpus, threads=16, port_base=port)
    models = starts()
    cmd = post.bfcl_command({"best": models["raw"], "final": models["v3"]}, out, opts)
    if not run:
        cmd[-1] = "--preflight"
    return cmd


def baseline(root, gpus):
    out = root / "initial"
    if not (out / "status.json").exists() or read(out / "status.json")["status"] != "complete":
        port = available_port()
        print("BFCL initial models", out, port, flush=True)
        post.checked_call(baseline_command(out, gpus, port, True), root / "initial.log")
    post.checked_call(
        [
            post.BFCL_PYTHON,
            str(BFCL / "report_four_groups.py"),
            str(out),
            "--base-name",
            "raw",
            "--rl-name",
            "single_v3",
        ],
        root / "initial_report.log",
    )


def preflight(root, gpus):
    old_cfg = read(CONTROL / "rl/config.json")
    old_hashes = read(CONTROL / "rl/provenance.json")
    old_plan = read(OLD / "plan.json")
    settings = dict(gpus=gpus, threads=16, port_base=19200, gpu_wait_hours=6)
    launch.preflight_evaluation(settings)
    info = dict(
        control=str(CONTROL),
        gpus=gpus,
        arms={},
        initial_groups=audit_schedule(old_cfg),
        overlap=sources(old_cfg),
    )
    for arm, label in zip(ARMS, ("base", "rl")):
        cfg = config(arm, root)
        fingerprint, hashes = launch.provenance(cfg)
        for f, h in old_hashes.items():
            if not Path(f).is_relative_to(old_cfg["model"]) and hashes.get(f) != h:
                raise ValueError("Changed control input " + f)
        path = Path(cfg["model"])
        for filename, meta in old_plan["model_files"][label].items():
            if filename.endswith(".safetensors"):
                st = (path / filename).stat()
                if (st.st_size, st.st_mtime_ns) != (meta["size"], meta["mtime_ns"]):
                    raise ValueError("Model changed since initial evaluation")
        for model in [path, Path(old_cfg["model"])]:
            f = model / "chat_template.jinja"
            template = (
                f.read_text() if f.exists() else read(model / "tokenizer_config.json")["chat_template"]
            )
            signature = (
                launch.digest(model / "tokenizer.json"),
                template,
                read(model / "generation_config.json")["eos_token_id"],
            )
            if model == path:
                expected = signature
            elif expected != signature:
                raise ValueError("Tokenizer or generation protocol differs from the control")
        info["arms"][arm] = dict(start=str(path), fingerprint=fingerprint)
    subprocess.run(
        baseline_command(root / "initial", gpus, 19200, False), stdout=subprocess.DEVNULL, check=True
    )
    print(json.dumps(info, indent=2), flush=True)
    print("Free space (GiB)", round(shutil.disk_usage(HERE).free / 2**30), flush=True)
    return info


def train_one(root, arm, info):
    cfg = config(arm, root)
    folder = Path(cfg["output"])
    stage = folder / "status.json"
    stored = folder / "config.json"
    if stored.exists():
        previous = read(stored)
        if previous["fingerprint"] != info["arms"][arm]["fingerprint"] or any(
            previous.get(k) != v for k, v in cfg.items() if k != "resume_checkpoint"
        ):
            raise ValueError("Configuration mismatch in " + str(folder))
        if stage.exists() and read(stage)["status"] == "complete":
            post.selected_checkpoints(folder)
            return
        if not (folder / "latest.json").exists():
            raise RuntimeError("No committed checkpoint. Use a fresh --output directory.")
        cfg["resume_checkpoint"] = str(launch.resolve_resume(folder))
    cfg["fingerprint"] = info["arms"][arm]["fingerprint"]
    launch.execute(cfg, info["gpus"], True)
    post.selected_checkpoints(folder)


def evaluate_one(root, arm, gpus):
    folder = root / arm
    out = folder / "post_train" / STEP
    if (out / "status.json").exists() and read(out / "status.json")["status"] == "complete":
        return
    mf = out / "manifest.json"
    port = read(mf)["port_base"] if mf.exists() else available_port()
    settings = dict(gpus=gpus, threads=16, port_base=port, gpu_wait_hours=6)
    write(folder / "post_train_request.json", settings)
    launch.finish_evaluation(config(arm, root), settings, True)


def execute(root, info):
    from compare import compare

    def status(state, **extra):
        print(state, extra, flush=True)
        write(
            root / "status.json", dict(status=state, utc=datetime.now(timezone.utc).isoformat(), **extra)
        )

    root.mkdir(parents=True, exist_ok=True)
    with (root / "experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / "experiment.json"
        if manifest.exists() and read(manifest) != info:
            raise ValueError("Cannot resume a different experiment")
        write(manifest, info)
        try:
            status("initial_bfcl")
            baseline(root, info["gpus"])
            for arm in ARMS:
                status("training", arm=arm)
                train_one(root, arm, info)
                status("bfcl", arm=arm)
                evaluate_one(root, arm, info["gpus"])
            status("reporting")
            compare(root)
            status("complete", report=str(root / "comparison.md"))
        except BaseException as exc:
            previous = read(root / "status.json")
            status(
                "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed",
                during=previous["status"],
                arm=previous.get("arm"),
                reason=str(exc),
            )
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--output", type=Path, default=HERE / "runs" / "seed42")
    p.add_argument(
        "--run", action="store_true", help="Execute both arms sequentially. Default only checks inputs."
    )
    args = p.parse_args()
    ids = args.gpus.split(",")
    if len(ids) != 8 or any(not n.isdigit() for n in ids) or len(set(map(int, ids))) != 8:
        p.error("The matched design requires eight distinct GPU IDs.")
    root = args.output.resolve()
    if root.exists() and any(root.iterdir()) and not (root / "experiment.json").exists():
        p.error("Non-empty output is not a direct GRPO experiment")
    info = preflight(root, args.gpus)
    if args.run:
        execute(root, info)
    else:
        print("Preflight OK. No training or evaluation started. Add --run to execute.", flush=True)


if __name__ == "__main__":
    main()
