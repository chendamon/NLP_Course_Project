"""Direct GRPO from single_v3. The default invocation checks all inputs without starting training."""

import argparse, contextlib, json, socket, sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(1, str(HERE.parent / "multiturn_v2"))
import launch, policy
from schedule_v4 import schedule, pools, tier, phase

MODEL = ROOT / "rl_models/qwen3_1_7b_single_v3_step60"
DATA = ROOT / "rl_data/tool_multiturn_v4"


def read(p):
    return json.loads(p.read_text())


def available_port(n):
    for port in range(19300, 21000, 20):
        try:
            with contextlib.ExitStack() as stack:
                for i in range(n):
                    stack.enter_context(socket.socket()).bind(("127.0.0.1", port + i))
                return port
        except OSError:
            continue
    raise RuntimeError("No available contiguous ports for BFCL")


def configuration(a, p):
    ids = a.gpus.split(",")
    if not all(x.isdigit() for x in ids) or len(set(map(int, ids))) != len(ids):
        p.error("Invalid GPU list")
    if a.steps is not None and a.steps < 1:
        p.error("Steps must be positive")
    if a.resume:
        if a.output or a.smoke or a.sampling or a.max_new_tokens or a.reward:
            p.error("Resume inherits output, smoke, reward, length and sampling from config")
        cp = launch.resolve_resume(a.resume)
        out = cp.parent.parent
        cfg = read(out / "config.json")
        if (
            cfg.get("dataset_version") != "multiturn_v4"
            or cfg["model"] != cfg["reference_model"]
            or cfg["model"] != str(MODEL)
            or cfg["data"] != str(DATA)
        ):
            p.error("Not a single_v3 multiturn_v4 run")
        if cfg["world_size"] != len(ids):
            p.error("Use original GPU count to resume")
        if Path(read(out / "latest.json")["checkpoint"]).resolve() != cp:
            p.error("Only the latest committed checkpoint can be resumed")
        cfg.update(resume_checkpoint=str(cp), steps=a.steps or cfg["steps"])
        if cfg["steps"] <= read(cp / "complete.json")["step"]:
            p.error("No training steps left. Use --eval-only to retry evaluation.")
        return cfg
    profile = a.sampling or "curriculum"
    out = (a.output or HERE / "runs" / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")).resolve()
    if (out / "config.json").exists():
        p.error("An existing run requires --resume or --eval-only")
    return dict(
        stage="rl",
        dataset_version="multiturn_v4",
        comparison="initial_seed42_16",
        sampling=profile,
        reward=a.reward or "staged",
        course_steps=a.steps or (2 if a.smoke else 60),
        world_size=len(ids),
        output=str(out),
        model=str(MODEL),
        reference_model=str(MODEL),
        data=str(DATA),
        resume_checkpoint=None,
        seed=42,
        steps=a.steps or (2 if a.smoke else 60),
        batch_size=64,
        resample=0 if a.smoke else 1,
        milestones=[],
        lr=1e-6,
        warmup_steps=0,
        max_new_tokens=a.max_new_tokens or 1024,
        val_before_train=not a.smoke,
        val_every=2 if a.smoke else 10,
        save_every=2 if a.smoke else 10,
        smoke=a.smoke,
        groups_per_rank=1,
        rollouts=4,
        episode_steps=48,
        turn_steps=12,
        retention_ratio=0.5,
        clip_ratio=0.2,
        kl_coef=0.005,
        grad_clip=1.0,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--sampling", choices=["curriculum", "fixed"])
    p.add_argument("--max-new-tokens", type=int, choices=[1024, 2048])
    p.add_argument("--reward", choices=["staged", "outcome"])
    p.add_argument("--output", type=Path)
    p.add_argument("--steps", type=int)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument("--eval-only", type=Path)
    p.add_argument("--no-auto-eval", action="store_true")
    p.add_argument("--eval-gpus")
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    if a.eval_only:
        if (
            a.resume
            or a.output
            or a.steps
            or a.smoke
            or a.sampling
            or a.reward
            or a.max_new_tokens
            or a.no_auto_eval
        ):
            p.error("Use --eval-only with a completed run and GPU list")
        cfg = read(a.eval_only.resolve() / "config.json")
        if (
            cfg.get("dataset_version") != "multiturn_v4"
            or Path(cfg["output"]) != a.eval_only.resolve()
            or read(a.eval_only / "status.json")["status"] != "complete"
        ):
            p.error("Need a complete v4 run")
    else:
        cfg = configuration(a, p)
    out = Path(cfg["output"])
    settings = None
    if a.eval_only or not (a.no_auto_eval or cfg["smoke"]):
        devices = a.eval_gpus or a.gpus
        ids = devices.split(",")
        if not all(i.isdigit() for i in ids) or len(ids) % 2 or len(set(map(int, ids))) != len(ids):
            p.error("BFCL needs an even number of distinct GPU IDs. Supply --eval-gpus or --no-auto-eval")
        mf = out / "post_train" / f"step_{cfg['steps']:06d}" / "manifest.json"
        port = read(mf)["port_base"] if mf.exists() else 19300
        if mf.exists() and read(mf)["gpus"] != devices:
            p.error("Existing evaluation must reuse its GPU assignment")
        settings = dict(gpus=devices, threads=16, port_base=port, gpu_wait_hours=6)
        launch.preflight_evaluation(settings)
    pool = pools(list(map(json.loads, (DATA / "rl/tasks.jsonl").open())))
    assert {k: len(v) for k, v in pool.items()} == dict(
        ordinary=220, semantic=200, parallel=240, no_call=150, bridge=300, standard=490, advanced=320
    )
    by_phase = {}
    first = []
    for i in range(cfg["steps"]):
        for rank in range(cfg["world_size"]):
            row = schedule(pool, cfg, i, rank)
            first.append(row)
            by_phase.setdefault(phase(cfg, i) + 1, Counter())[tier(row)] += 1
    print("Initial groups before resampling", dict(Counter(map(policy.bucket, first))))
    print("Curriculum", json.dumps(by_phase))
    print(
        "Initial assignment hash",
        __import__("hashlib").sha256(json.dumps([r["id"] for r in first]).encode()).hexdigest(),
    )
    if a.eval_only:
        if launch.provenance(cfg)[0] != cfg["fingerprint"]:
            raise ValueError("Run inputs changed")
    else:
        launch.execute(cfg, a.gpus, a.run)
    if settings and a.run:
        if not mf.exists():
            settings["port_base"] = available_port(len(ids))
        (out / "post_train_request.json").write_text(json.dumps(settings, indent=2) + "\n")
        launch.finish_evaluation(cfg, settings, True)


if __name__ == "__main__":
    main()
