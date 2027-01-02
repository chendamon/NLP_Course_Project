#!/usr/bin/env python3
"""Validate completed RL checkpoints, export, and evaluate with the pinned BFCL protocol.
Default is read-only checkpoint inspection. --run enables export/inference;
--wait can attach this pipeline to an already running RL stage.
"""

import argparse, csv, fcntl, hashlib, json, os, signal, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BFCL = ROOT / "bfcl_full"
BFCL_PYTHON = os.path.join(os.environ.get("BFCL_BIN", os.path.dirname(sys.executable)), "python")
PRIOR = ROOT / "bfcl_runs/single_v3_step60_four_groups_v1"
STOP = False
CHILD = None


def read(p):
    return json.loads(Path(p).read_text())


def write(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    t.replace(p)


def digest(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def stop(*_):
    global STOP
    STOP = True
    if CHILD is not None and CHILD.poll() is None:
        try:
            os.killpg(CHILD.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def checked_call(cmd, log, env=None):
    global CHILD
    if STOP:
        raise InterruptedError("Post-training workflow interrupted")
    with Path(log).open("a") as f:
        f.write("\nCOMMAND " + json.dumps(cmd) + "\n")
        f.flush()
        CHILD = subprocess.Popen(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )
        try:
            rc = CHILD.wait()
        finally:
            if CHILD.poll() is None:
                stop()
                CHILD.wait()
            CHILD = None
    if STOP:
        raise InterruptedError("Post-training workflow interrupted")
    if rc:
        raise RuntimeError(f"Command exited {rc}; see {log}")


def selected_checkpoints(run):
    run = Path(run).resolve()
    cfg = read(run / "config.json")
    state = read(run / "status.json")
    if cfg["stage"] != "rl" or state["status"] != "complete" or state["completed_steps"] != cfg["steps"]:
        raise ValueError("Only a normally completed RL stage can trigger BFCL")
    latest = read(run / "latest.json")
    best = read(run / "best.json") if (run / "best.json").exists() else latest
    if latest["step"] != cfg["steps"]:
        raise ValueError("Latest checkpoint does not match the completed step")
    selected = {}
    for label, pointer in [("best", best), ("final", latest)]:
        cp = Path(pointer["checkpoint"]).resolve()
        if cp.parent != run / "checkpoints" or cp.name != f"step_{pointer['step']:06d}":
            raise ValueError("Checkpoint path/step is outside this run or uncommitted")
        commit = read(cp / "complete.json")
        if (
            commit.get("step") != pointer["step"]
            or commit.get("stage") != "rl"
            or commit.get("fingerprint") != cfg["fingerprint"]
        ):
            raise ValueError("Checkpoint commit metadata mismatch")
        if not 0 < pointer["step"] <= cfg["steps"]:
            raise ValueError("Invalid checkpoint step")
        if not (cp / "trainer.pt").is_file() or not (cp / "hf/config.json").is_file():
            raise ValueError("Missing checkpoint contents")
        selected[label] = cp
    return cfg, selected


def inspect_weights(folder, finite=True):
    import torch
    from safetensors import safe_open

    folder = Path(folder)
    paths = sorted(folder.glob("*.safetensors"))
    if not paths:
        raise ValueError("Missing model shards")
    names = {}
    files = {}
    elements = 0
    for path in paths:
        if path.is_symlink():
            raise ValueError("Model shards must be actual local files")
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key in names:
                    raise ValueError("Duplicate tensor across shards")
                tensor = f.get_tensor(key)
                if finite and tensor.is_floating_point():
                    flat = tensor.reshape(-1)
                    for chunk in flat.split(1024 * 1024):
                        if not torch.isfinite(chunk).all():
                            raise ValueError(f"Nonfinite weights: {path.name}/{key}")
                elements += tensor.numel()
                names[key] = path.name
        files[path.name] = {"bytes": path.stat().st_size, "sha256": digest(path)}
    index = folder / "model.safetensors.index.json"
    if index.exists() and read(index)["weight_map"] != names:
        raise ValueError("Shard index differs from actual tensor inventory")
    elif len(paths) > 1 and not index.exists():
        raise ValueError("Multiple shards without a model index")
    for name in ["config.json", "tokenizer_config.json", "tokenizer.json"]:
        if not (folder / name).is_file():
            raise ValueError("Missing " + name)
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.name not in files:
            files[path.name] = {"bytes": path.stat().st_size, "sha256": digest(path)}
    return {"files": files, "tensors": len(names), "elements": elements, "finite_checked": finite}


def inspect_checkpoint(cp, cfg):
    import torch

    torch.set_num_threads(2)
    weights = inspect_weights(cp / "hf")
    state = torch.load(cp / "trainer.pt", map_location="cpu", weights_only=False, mmap=True)
    commit = read(cp / "complete.json")
    if (
        state["step"] != commit["step"]
        or state["fingerprint"] != cfg["fingerprint"]
        or state["world_size"] != cfg["world_size"]
    ):
        raise ValueError("Optimizer checkpoint metadata mismatch")
    if state["reference_model"] != cfg["reference_model"] or len(state["rng_states"]) != cfg["world_size"]:
        raise ValueError("Reference/RNG state mismatch")
    optimizer_steps = {int(s["step"]) for s in state["optimizer"]["state"].values() if "step" in s}
    if optimizer_steps != {commit["step"]}:
        raise ValueError("Optimizer steps are missing or inconsistent")
    result = {
        "checkpoint": str(cp),
        "step": commit["step"],
        "fingerprint": cfg["fingerprint"],
        "weights": weights,
        "trainer_bytes": (cp / "trainer.pt").stat().st_size,
        "optimizer_steps": sorted(optimizer_steps),
    }
    del state
    return result


def stage_run(path):
    path = Path(path).resolve()
    if (path / "rl").is_dir():
        return path / "rl"
    if (path / "config.json").exists() or path.name == "rl":
        return path
    return path / "rl"


def wait_training(run, wait, hours):
    start = time.monotonic()
    while True:
        if STOP:
            raise InterruptedError()
        if (run / "status.json").exists():
            state = read(run / "status.json")
            if state["status"] == "complete":
                return
            if state["status"] in ["failed", "interrupted"]:
                raise RuntimeError("Training did not finish normally; automatic BFCL is blocked")
        if not wait:
            raise ValueError("Training is not complete; use --wait to attach a watcher")
        if time.monotonic() - start > hours * 3600:
            raise TimeoutError("Timed out waiting for training")
        time.sleep(30)


def bfcl_command(models, out, args):
    g = args.gpus.split(",")
    split = len(g) // 2
    return [
        BFCL_PYTHON,
        str(BFCL / "run_compare.py"),
        "--scope",
        "four-groups",
        "--base-model",
        str(models["best"]),
        "--rl-model",
        str(models["final"]),
        "--base-gpus",
        ",".join(g[:split]),
        "--rl-gpus",
        ",".join(g[split:]),
        "--threads",
        str(args.threads),
        "--gpu-memory",
        "0.8",
        "--port-base",
        str(args.port_base),
        "--timing-reference",
        str(PRIOR),
        "--protocol-canary",
        "--reuse-identical",
        "--output",
        str(out),
        "--run",
    ]


def wait_gpus(args, output):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    code = 'import torch,json; print(json.dumps({"count":torch.cuda.device_count(),"memory":[torch.cuda.mem_get_info(i) for i in range(torch.cuda.device_count())]}))'
    start = time.monotonic()
    while True:
        if STOP:
            raise InterruptedError()
        state = json.loads(
            subprocess.check_output([BFCL_PYTHON, "-c", code], env=env, text=True, timeout=120)
        )
        if state["count"] != len(args.gpus.split(",")):
            raise RuntimeError("Evaluation needs all specified GPUs to be visible")
        if all(free > total * 0.8 + 1024**3 for free, total in state["memory"]):
            return
        write(
            output / "status.json",
            {
                "status": "waiting_gpu",
                "available_memory": state,
                "utc": datetime.now(timezone.utc).isoformat(),
            },
        )
        if time.monotonic() - start > args.gpu_wait_hours * 3600:
            raise TimeoutError("GPUs remain busy; retry post_train.py later")
        time.sleep(30)


def historical_report(out, names):
    old = read(PRIOR / "analysis.json")["models"]
    new = read(out / "analysis.json")["models"]
    models = {
        "original": old["base"],
        "single_v3_step60": old["rl"],
        names["base"]: new["base"],
        names["rl"]: new["rl"],
    }
    rows = [
        {"group": g, **{k: m["groups_pct"][g] for k, m in models.items()}}
        for g in old["base"]["groups_pct"]
    ]
    with (out / "historical_comparison.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [
        "# BFCL 四分组训练后自动评测",
        "",
        "原始模型与v3使用已核验代码/数据一致的历史结果。并发16；并发推理仍可能产生数值差异。",
        "",
        "| 分组 | " + " | ".join(models) + " |",
        "|---|" + "---:|" * len(models),
    ]
    lines += ["| " + r["group"] + " | " + " | ".join(f"{r[k]:.2f}%" for k in models) + " |" for r in rows]
    lines += [
        "",
        "沿用官方分组汇总以及原六子集样本加权口径；不报告全量 BFCL Overall。合成协议预检不计入分数。",
    ]
    (out / "historical_comparison.md").write_text("\n".join(lines) + "\n")
    write(
        out / "historical_comparison.json",
        {"groups": rows, "labels": names, "historical_reference": str(PRIOR)},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--port-base", type=int, default=19000)
    p.add_argument("--gpu-wait-hours", type=float, default=6)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--wait-hours", type=float, default=48)
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    ids = a.gpus.split(",")
    if len(ids) % 2 or any(not i.isdigit() for i in ids) or len(set(map(int, ids))) != len(ids):
        p.error("Provide an even number of distinct GPU IDs")
    if a.threads < 1 or a.gpu_wait_hours < 0 or a.wait_hours <= 0 or not 1 <= a.port_base <= 65536 - len(ids):
        p.error("Invalid evaluation resources")
    for s in [signal.SIGINT, signal.SIGTERM]:
        signal.signal(s, stop)
    run = stage_run(a.run_dir)
    try:
        wait_training(run, a.wait, a.wait_hours)
        cfg, selected = selected_checkpoints(run)
    except BaseException as exc:
        if a.run:
            write(
                run / "post_train/last_error.json",
                {"status": "blocked", "error": str(exc), "utc": datetime.now(timezone.utc).isoformat()},
            )
        raise
    output = run / "post_train" / f"step_{cfg['steps']:06d}"
    if not a.run:
        print(
            json.dumps(
                {
                    "run": str(run),
                    "checkpoints": {k: str(v) for k, v in selected.items()},
                    "output": str(output),
                    "action": "Add --run to validate weights, export and evaluate",
                },
                indent=2,
            )
        )
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Training status can be written slightly before torchrun exits. Do not race a trainer.
        with (run / ".run.lock").open("a") as training_lock:
            fcntl.flock(training_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(run, cfg, selected, output, a)


def execute(run, cfg, selected, output, args):
    monitor = None
    monitor_log = None

    def status(value, **extra):
        write(
            output / "status.json",
            {"status": value, "utc": datetime.now(timezone.utc).isoformat(), **extra},
        )

    try:
        status("checking_checkpoints")
        from launch import provenance

        fingerprint, _ = provenance(cfg)
        if fingerprint != cfg["fingerprint"]:
            raise ValueError("Training code/data/model changed since this run")
        sys.path.insert(0, str(BFCL))
        from launch_multiturn_eval import audit_prior

        write(output / "protocol_audit.json", audit_prior())
        checks = {str(cp): inspect_checkpoint(cp, cfg) for cp in set(selected.values())}
        write(output / "checkpoint_validation.json", checks)
        manifest = {
            "checkpoints": checks,
            "gpus": args.gpus,
            "threads": args.threads,
            "port_base": args.port_base,
            "infrastructure_sha256": {
                str(p): digest(p)
                for p in [
                    Path(__file__),
                    HERE / "export.py",
                    BFCL / "run_compare.py",
                    BFCL / "protocol_canary.py",
                    BFCL / "report_four_groups.py",
                ]
            },
        }
        mf = output / "manifest.json"
        if mf.exists() and read(mf) != manifest:
            raise ValueError("Post-training inputs changed; preserve the existing output and use a new run")
        write(mf, manifest)
        models = {}
        exports = {}
        for label, cp in selected.items():
            dest = output / "models" / cp.name
            if str(cp) not in exports:
                status("exporting", checkpoint=str(cp))
                if not dest.exists():
                    checked_call(
                        [
                            sys.executable,
                            str(HERE / "export.py"),
                            "--checkpoint",
                            str(cp),
                            "--output",
                            str(dest),
                        ],
                        output / "export.log",
                    )
                metadata = read(dest / "training_provenance.json")
                if metadata["checkpoint"] != str(cp) or metadata["commit"] != read(cp / "complete.json"):
                    raise ValueError("Export provenance mismatch")
                inventory = inspect_weights(dest)
                record = output / f"{cp.name}_export_validation.json"
                if record.exists() and read(record) != inventory:
                    raise ValueError("Export changed after validation")
                write(record, inventory)
                exports[str(cp)] = dest
            models[label] = exports[str(cp)]
        eval_out = output / "bfcl"
        names = {
            "base": f"best_step{checks[str(selected['best'])]['step']}",
            "rl": f"final_step{checks[str(selected['final'])]['step']}",
        }
        write(output / "model_labels.json", names)
        finished = (eval_out / "status.json").exists() and read(eval_out / "status.json")[
            "status"
        ] == "complete"
        if not finished:
            status("waiting_gpu")
            wait_gpus(args, output)
            monitor_log = (output / "gpu_metrics.csv").open("a")
            monitor = subprocess.Popen(
                [
                    "nvidia-smi",
                    "--id=" + args.gpus,
                    "--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw",
                    "--format=csv,noheader,nounits",
                    "--loop=30",
                ],
                stdout=monitor_log,
                stderr=subprocess.STDOUT,
            )
            status("evaluating", command=bfcl_command(models, eval_out, args))
            checked_call(bfcl_command(models, eval_out, args), output / "evaluation.log")
        status("reporting")
        audit_prior()
        checked_call(
            [
                BFCL_PYTHON,
                str(BFCL / "report_four_groups.py"),
                str(eval_out),
                "--base-name",
                names["base"],
                "--rl-name",
                names["rl"],
            ],
            output / "report.log",
        )
        historical_report(eval_out, names)
        status("complete", report=str(eval_out / "historical_comparison.md"), unique_models=len(exports))
        print("Post-training BFCL complete: " + str(eval_out / "historical_comparison.md"), flush=True)
    except BaseException as exc:
        status("interrupted" if STOP else "failed", error=str(exc))
        raise
    finally:
        if monitor is not None:
            monitor.terminate()
            monitor.wait(timeout=15)
        if monitor_log is not None:
            monitor_log.close()


if __name__ == "__main__":
    main()
