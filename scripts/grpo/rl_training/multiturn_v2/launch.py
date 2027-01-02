#!/usr/bin/env python3
"""Explicit-run launcher. Preflight is the default; resume retains original reference."""

import argparse, fcntl, hashlib, json, math, os, signal, socket, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def provenance(cfg):
    data = Path(cfg["data"])
    model = Path(cfg["model"])
    ref = Path(cfg["reference_model"])
    audit_path = data / "protocol_validation.json"
    if not audit_path.exists():
        raise ValueError(
            "Missing protocol_validation.json: run build.py and official-handler audit.py before training"
        )
    audit = json.loads(audit_path.read_text())
    if audit.get("status") != "passed" or audit.get("protocol") != "bfcl_qwen_fc_v2":
        raise ValueError("A complete BFCL Qwen-FC protocol audit is required before training")
    for relative, expected in audit["data_sha256"].items():
        if digest(data / relative) != expected:
            raise ValueError("Dataset changed after protocol audit: " + relative)
    for path, expected in audit["code_sha256"].items():
        if digest(Path(path)) != expected:
            raise ValueError("Protocol code changed after audit: " + path)
    version = cfg.get("dataset_version", "multiturn_v2")
    if version not in ("multiturn_v2", "multiturn_v3") or json.loads(
        (data / "report.json").read_text()
    ).get("version") != version:
        raise ValueError("Dataset version does not match the selected training entry point")
    paths = [audit_path, HERE / "core.py", HERE / "train.py", HERE / "policy.py"] + list(
        (ROOT / "rl_data/multiturn_v2_src").glob("*.py")
    )
    paths += [data / p for p in audit["data_sha256"]]
    if version == "multiturn_v3":
        v3 = HERE.parent / version
        paths += [Path(__file__), v3 / "run_v3.py", v3 / "worker.py", v3 / "sampling.py"]
        paths += list((ROOT / "rl_data/multiturn_v3_src").glob("*.py"))
        paths.extend(p / "chat_template.jinja" for p in {model, ref} if (p / "chat_template.jinja").exists())
    paths += [
        p / q for p in {model, ref} for q in ("config.json", "tokenizer_config.json", "tokenizer.json")
    ]
    paths += [p / "generation_config.json" for p in {model, ref} if (p / "generation_config.json").exists()]
    for folder in {model, ref}:
        mc = json.loads((folder / "config.json").read_text())
        if (
            mc.get("model_type") != "qwen3"
            or mc.get("attention_dropout", 0) != 0
            or mc.get("max_position_embeddings", 0) < 14336
        ):
            raise ValueError("Require Qwen3, zero dropout, and capacity >=14336 tokens")
    if digest(model / "tokenizer.json") != digest(ref / "tokenizer.json"):
        raise ValueError("Actor/reference tokenizer vocabularies must match")
    hashes = {str(p): digest(p) for p in sorted(set(paths))}
    # Model shards can be many GB; hash contents as well, once per preflight.
    for folder in {model, ref}:
        shards = list(folder.glob("*.safetensors"))
        if not shards:
            raise ValueError(f"No safetensors model weights: {folder}")
        hashes.update({str(p): digest(p) for p in shards})
    immutable = {
        k: v
        for k, v in cfg.items()
        if k
        not in {
            "steps",
            "output",
            "resume_checkpoint",
            "fingerprint",
            "val_every",
            "save_every",
            "val_before_train",
            "val_per_mode",
        }
    }
    return hashlib.sha256(json.dumps([immutable, hashes], sort_keys=True).encode()).hexdigest(), hashes


def resolve_resume(path):
    p = Path(path).resolve()
    if (p / "latest.json").exists():
        p = Path(json.loads((p / "latest.json").read_text())["checkpoint"])
    if not (p / "complete.json").exists():
        raise ValueError("Resume requires a committed checkpoint or its run directory")
    return p


def select_handoff(out, cfg, tolerance=0.10):
    """Select a committed SFT model or the original baseline. Uses internal validation metrics only."""
    rows = [json.loads(line) for line in (out / "validation_metrics.jsonl").read_text().splitlines()]
    baseline = next(row for row in rows if row["step"] == 0)
    chosen = baseline
    model = cfg["model"]
    rejected = {}
    for row in rows:
        step = row["step"]
        cp = out / "checkpoints" / f"step_{step:06d}"
        if not step or not (cp / "complete.json").exists():
            continue
        if json.loads((cp / "complete.json").read_text())["fingerprint"] != cfg["fingerprint"]:
            raise ValueError("Mismatched SFT candidate")
        drops = [
            skill
            for skill in ("parallel", "semantic", "ordinary", "no_call")
            if row["success_rates"][skill] + tolerance + 1e-9 < baseline["success_rates"][skill]
        ]
        if drops:
            rejected[str(step)] = drops
        elif row["selection_score"] > chosen["selection_score"]:
            chosen = row
            model = str(cp / "hf")
    record = dict(
        step=chosen["step"],
        hf_model=model,
        score=chosen["selection_score"],
        tolerance=tolerance,
        rejected=rejected,
        baseline_score=baseline["selection_score"],
    )
    (out / "handoff.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def execute(cfg, gpus, run):
    fingerprint, hashes = provenance(cfg)
    if cfg.get("fingerprint") and cfg["fingerprint"] != fingerprint:
        raise ValueError("Code, data, model, or immutable configuration changed since checkpoint")
    cfg["fingerprint"] = fingerprint
    print(json.dumps(cfg, ensure_ascii=False, indent=2), flush=True)
    if not run:
        print("Preflight OK. Add --run to start GPU training.", flush=True)
        return None
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".run.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("This run already has an active launcher")
    if not cfg.get("resume_checkpoint") and (out / "config.json").exists():
        raise ValueError("Output already contains a run; use --resume")
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (out / "provenance.json").write_text(json.dumps(hashes, indent=2) + "\n")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=gpus,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node",
        str(cfg["world_size"]),
        "--master_addr",
        "127.0.0.1",
        "--master_port",
        str(port),
        str(HERE.parent / "multiturn_v3/worker.py" if cfg.get("dataset_version") == "multiturn_v3" else HERE / "train.py"),
        "--config",
        str(out / "config.json"),
    ]
    print("Training log: " + str(out / "train.log"), flush=True)
    with (out / "train.log").open("a") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

        def stop(*_):
            # Signal all workers, allowing the next shared boundary to commit.
            try:
                os.killpg(proc.pid, signal.SIGINT)
            except ProcessLookupError:
                pass

        previous = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        try:
            rc = proc.wait()
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
    if rc:
        status_path = out / "status.json"
        state = json.loads(status_path.read_text()) if status_path.exists() else {"completed_steps": 0}
        if state.get("status") != "interrupted":
            state.update(status="failed", returncode=rc, utc=datetime.now(timezone.utc).isoformat())
            status_path.write_text(json.dumps(state, indent=2) + "\n")
        print((out / "train.log").read_text()[-12000:], file=sys.stderr)
        raise SystemExit(rc)
    state = json.loads((out / "status.json").read_text())
    print(json.dumps(state, ensure_ascii=False), flush=True)
    if state["status"] != "complete":
        raise SystemExit("Training interrupted; resume the last committed checkpoint.")
    best = out / "best.json"
    selection = json.loads((best if best.exists() else out / "latest.json").read_text())
    if cfg["stage"] == "sft" and not cfg["smoke"]:
        selection = select_handoff(out, cfg)
        print("Held-out SFT selection " + json.dumps(selection), flush=True)
        return selection["hf_model"]
    if selection["step"] == 0:
        print(
            "No SFT checkpoint beat the held-out baseline. Keeping the starting model for RL.", flush=True
        )
        return selection["hf_model"]
    return str(Path(selection["checkpoint"]) / "hf")


def evaluation_settings(args, parser, stage, smoke):
    enabled = args.auto_eval if args.auto_eval is not None else not smoke
    if not enabled or stage == "sft":
        return None
    gpus = args.eval_gpus or args.gpus
    ids = gpus.split(",")
    if len(ids) != 8 or len(set(ids)) != 8 or any(not x.isdigit() for x in ids):
        parser.error("Automatic BFCL requires eight GPUs; supply --eval-gpus or use --no-auto-eval")
    if args.eval_threads < 1 or not 1 <= args.eval_port_base <= 65528 or args.eval_gpu_wait_hours < 0:
        parser.error("Invalid BFCL resource settings")
    return dict(
        gpus=gpus,
        threads=args.eval_threads,
        port_base=args.eval_port_base,
        gpu_wait_hours=args.eval_gpu_wait_hours,
    )


def preflight_evaluation(settings):
    if settings is None:
        return
    for path in [
        ROOT / "bfcl_full/run_compare.py",
        HERE / "post_train.py",
        Path(os.path.join(os.environ.get("BFCL_BIN", os.path.dirname(sys.executable)), "python")),
        Path(os.path.join(os.environ.get("BFCL_BIN", os.path.dirname(sys.executable)), "vllm")),
    ]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing automatic evaluation prerequisite: {path}")
    sys.path.insert(0, str(ROOT / "bfcl_full"))
    from launch_multiturn_eval import audit_prior

    audit = audit_prior()
    print(
        "Automatic BFCL prerequisites passed: pinned handler/data match historical evaluation. "
        + json.dumps(settings),
        flush=True,
    )


def prepare_evaluation(cfg, settings, run):
    if cfg["stage"] != "rl" or settings is None:
        return
    print(
        "After normal RL completion: validate best/final checkpoints, export, protocol canary, BFCL four groups. "
        + json.dumps(settings),
        flush=True,
    )
    if run:
        out = Path(cfg["output"])
        if not cfg.get("resume_checkpoint") and (out / "config.json").exists():
            raise ValueError("Output already contains a run; use --resume")
        out.mkdir(parents=True, exist_ok=True)
        (out / "post_train_request.json").write_text(json.dumps(settings, indent=2) + "\n")


def finish_evaluation(cfg, settings, run):
    if cfg["stage"] != "rl" or settings is None or not run:
        return
    cmd = [
        sys.executable,
        str(HERE / "post_train.py"),
        "--run-dir",
        cfg["output"],
        "--gpus",
        settings["gpus"],
        "--threads",
        str(settings["threads"]),
        "--port-base",
        str(settings["port_base"]),
        "--gpu-wait-hours",
        str(settings["gpu_wait_hours"]),
        "--run",
    ]
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["sft", "rl", "all"], default="all")
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--model", default=os.environ.get("GRPO_BASE_MODEL", "Qwen/Qwen3-1.7B"))
    p.add_argument("--reference-model")
    p.add_argument("--output", type=Path)
    p.add_argument("--data", default=str(ROOT / "rl_data/tool_multiturn_v2"))
    p.add_argument("--resume", type=Path)
    p.add_argument("--steps", type=int)
    p.add_argument("--sft-steps", type=int)
    p.add_argument("--rl-steps", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--rollouts", type=int, default=4)
    p.add_argument("--groups-per-rank", type=int, default=1)
    p.add_argument(
        "--resample",
        type=int,
        default=1,
        help="Extra same-skill attempts for GRPO groups with equal rewards",
    )
    p.add_argument("--lr", type=float)
    p.add_argument("--kl-coef", type=float, default=0.005)
    p.add_argument("--retention-ratio", type=float)
    p.add_argument("--max-new-tokens", type=int)
    p.add_argument("--val-every", type=int)
    p.add_argument("--save-every", type=int)
    p.add_argument(
        "--auto-eval",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Default on for full RL/all, off for smoke; includes checkpoint checks and BFCL",
    )
    p.add_argument("--eval-gpus")
    p.add_argument("--eval-threads", type=int, default=16)
    p.add_argument("--eval-port-base", type=int, default=19200)
    p.add_argument("--eval-gpu-wait-hours", type=float, default=6)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    for name in ("steps", "sft_steps", "rl_steps", "batch_size", "max_new_tokens", "save_every"):
        value = getattr(a, name)
        if value is not None and value < 1:
            p.error(f'--{name.replace("_","-")} must be positive')
    if not 0 <= a.resample <= 5:
        p.error("resample must be 0..5")
    if a.val_every == 0 and not a.smoke:
        p.error("Full training requires validation for checkpoint selection")
    if a.lr is not None and a.lr <= 0:
        p.error("--lr must be positive")
    if a.val_every is not None and a.val_every < 0:
        p.error("--val-every must be >=0")
    devices = a.gpus.split(",")
    world = len(devices)
    if len(set(devices)) != world or any(not x.isdigit() for x in devices):
        p.error("--gpus must contain distinct integer GPU IDs")
    if a.resume:
        cp = resolve_resume(a.resume)
        cfg = json.loads((cp.parent.parent / "config.json").read_text())
        if world != cfg["world_size"]:
            p.error("Exact resume requires the original GPU count")
        latest = json.loads((cp.parent.parent / "latest.json").read_text())
        if Path(latest["checkpoint"]).resolve() != cp:
            p.error(
                "Resume the latest committed checkpoint; use --model to start a new run from older weights"
            )
        if a.steps is not None and a.steps < latest["step"]:
            p.error("--steps cannot be smaller than completed checkpoint step")
        cfg["resume_checkpoint"] = str(cp)
        if a.steps is not None:
            cfg["steps"] = a.steps
        settings = evaluation_settings(a, p, cfg["stage"], cfg["smoke"])
        preflight_evaluation(settings)
        prepare_evaluation(cfg, settings, a.run)
        execute(cfg, a.gpus, a.run)
        finish_evaluation(cfg, settings, a.run)
        return
    settings = evaluation_settings(a, p, a.stage, a.smoke)
    preflight_evaluation(settings)
    batch = a.batch_size or (world if a.smoke else 64)
    if batch % world or batch < world:
        p.error("Global --batch-size must be divisible by GPU count")
    if a.rollouts < 2 or a.groups_per_rank < 1:
        p.error("GRPO requires >=2 rollouts and >=1 group per rank")
    ratio = a.retention_ratio if a.retention_ratio is not None else 0.5
    if not 0 <= ratio <= 1 or a.kl_coef < 0:
        p.error("Invalid retention ratio or KL coefficient")
    out = (a.output or HERE / "runs" / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")).resolve()
    model = str(Path(a.model).resolve())
    stages = ["sft", "rl"] if a.stage == "all" else [a.stage]
    for stage in stages:
        steps = (
            (a.sft_steps if stage == "sft" else a.rl_steps)
            or a.steps
            or (2 if a.smoke else (75 if stage == "sft" else 60))
        )
        if steps < 1:
            p.error("steps must be positive")
        cfg = dict(
            stage=stage,
            world_size=world,
            output=str(out / stage if a.stage == "all" else out),
            model=model,
            reference_model=str(Path(a.reference_model).resolve()) if a.reference_model else model,
            data=str(Path(a.data).resolve()),
            resume_checkpoint=None,
            seed=42,
            steps=steps,
            batch_size=batch,
            resample=0 if a.smoke else a.resample,
            milestones=[10, 25, 50, 75] if not a.smoke and stage == "sft" else [],
            lr=a.lr or (1.5e-6 if stage == "sft" else 1e-6),
            warmup_steps=0 if a.smoke or stage == "rl" else 10,
            max_new_tokens=a.max_new_tokens or (128 if a.smoke else 1024),
            val_before_train=not a.smoke,
            val_every=(
                a.val_every
                if a.val_every is not None
                else (2 if a.smoke else (25 if stage == "sft" else 10))
            ),
            save_every=a.save_every or (2 if a.smoke else (25 if stage == "sft" else 10)),
            smoke=a.smoke,
            groups_per_rank=a.groups_per_rank,
            rollouts=a.rollouts,
            episode_steps=24 if a.smoke else 48,
            turn_steps=8 if a.smoke else 12,
            retention_ratio=ratio,
            clip_ratio=0.2,
            kl_coef=a.kl_coef,
            grad_clip=1.0,
        )
        prepare_evaluation(cfg, settings, a.run)
        trained = execute(cfg, a.gpus, a.run)
        finish_evaluation(cfg, settings, a.run)
        if stage == "sft" and a.stage == "all":
            if not a.run:
                print(
                    "RL will use the SFT checkpoint selected by held-out execution, with step 0 as fallback. Run again with --run to execute both stages."
                )
                if settings:
                    print(
                        "After RL: automatic checkpoint validation and BFCL four-group evaluation. "
                        + json.dumps(settings)
                    )
                break
            model = trained


if __name__ == "__main__":
    main()
