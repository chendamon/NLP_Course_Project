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
    if (
        version != "multiturn_v4"
        or json.loads((data / "report.json").read_text()).get("version") != version
    ):
        raise ValueError("Dataset version does not match the selected training entry point")
    paths = [audit_path, *[Path(p) for p in audit["code_sha256"]]]
    shared = HERE.parent / "multiturn_v2"
    paths += [shared / p for p in ["core.py", "policy.py", "train.py", "post_train.py", "export.py"]]
    paths += [
        HERE / p
        for p in ["launch.py", "worker.py", "run_v4.py", "schedule_v4.py", "learning.py", "post_v4.py"]
    ]
    paths += [data / p for p in audit["data_sha256"]]
    if cfg.get("comparison") != "initial_seed42_16":
        raise ValueError("Unknown evaluation baseline")
    paths.extend(
        folder / "chat_template.jinja"
        for folder in {model, ref}
        if (folder / "chat_template.jinja").exists()
    )
    paths += [
        p / q for p in {model, ref} for q in ("config.json", "tokenizer_config.json", "tokenizer.json")
    ]
    paths += [
        p / "generation_config.json" for p in {model, ref} if (p / "generation_config.json").exists()
    ]
    for folder in {model, ref}:
        mc = json.loads((folder / "config.json").read_text())
        if (
            mc.get("model_type") != "qwen3"
            or mc.get("attention_dropout", 0) != 0
            or mc.get("max_position_embeddings", 0) < 12288 + cfg["max_new_tokens"] + 64
        ):
            raise ValueError("Require Qwen3, zero dropout, and sufficient context capacity")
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
        str(HERE / "worker.py"),
        "--config",
        str(out / "config.json"),
    ]
    print("Training log: " + str(out / "train.log"), flush=True)
    with (out / "train.log").open("a") as log:
        proc = subprocess.Popen(
            cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )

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


def preflight_evaluation(settings):
    if settings is None:
        return
    for path in [
        ROOT / "bfcl_full/run_compare.py",
        HERE / "post_v4.py",
        Path(os.path.join(os.environ.get("BFCL_BIN", os.path.dirname(sys.executable)), "python")),
        Path(os.path.join(os.environ.get("BFCL_BIN", os.path.dirname(sys.executable)), "vllm")),
    ]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing automatic evaluation prerequisite: {path}")
    sys.path.insert(0, str(ROOT / "bfcl_full"))
    from launch_multiturn_eval import audit_prior

    audit = audit_prior()
    prior = HERE.parent / "direct_grpo/runs/seed42/initial"
    plan = json.loads((prior / "plan.json").read_text())
    if (
        plan["threads"] != settings["threads"]
        or plan["seed"] != 42
        or Path(plan["rl_model"]) != ROOT / "rl_models/qwen3_1_7b_single_v3_step60"
        or not (prior / "analysis.json").is_file()
    ):
        raise ValueError("Missing matching single_v3 baseline")
    print(
        "Automatic BFCL prerequisites passed: pinned handler/data match historical evaluation. "
        + json.dumps(settings),
        flush=True,
    )


def finish_evaluation(cfg, settings, run):
    if cfg["stage"] != "rl" or settings is None or not run:
        return
    cmd = [
        sys.executable,
        str(HERE / "post_v4.py"),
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
