"""Aggregate BFCL per-ID outcomes and development trajectories for the ablation."""

import csv
from collections import Counter
from pathlib import Path
from experiment import ARMS, CONTROL, STEP, HERE, read, rows

CTRL_END = CONTROL / "rl/post_train" / STEP / "bfcl"
CTRL_START = CONTROL / "checkpoint_analysis/SFT50_RL30"
MULTI = ["multi_turn_" + c for c in ("base", "miss_func", "miss_param", "long_context")]
KEYS = ["Non-live", "Live", "Multi-turn", "Irrelevance Detection", "原六子集（样本加权）"]


def load_model(path, label, ref):
    prov = read(path / "provenance.json")
    for key in ("bfcl_code_sha256", "data_sha256"):
        if prov[key] != ref[key]:
            raise ValueError("BFCL sources changed")
    for k in (
        "seed",
        "temperature",
        "top_k",
        "top_p",
        "threads",
        "categories",
        "catalog_sha256",
        "bfcl_commit",
    ):
        if prov["plan"][k] != ref["plan"][k]:
            raise ValueError(f"BFCL setting changed: {k}")
    if read(path / "status.json")["status"] != "complete":
        raise ValueError("Incomplete BFCL run")
    result = read(path / "analysis.json")["models"][label]
    cats = result["categories"]
    all_ids = {}
    passed = set()
    errors = Counter()
    for job in read(path / "catalog.json"):
        c = job["category"]
        score = cats[c]
        ids = set(job["scored_ids"])
        bad = set(score["failed_ids"])
        if (
            not score["coverage"]["complete"]
            or len(ids) != score["total_count"]
            or not bad <= ids
            or len(ids - bad) != score["correct_count"]
            or ids & all_ids.keys()
        ):
            raise ValueError(f"Bad coverage: {path} {c}")
        all_ids.update(dict.fromkeys(ids, c))
        passed.update(ids - bad)
        if c in MULTI:
            errors.update(score["errors"])
    if len(all_ids) != 4425 or len(cats) != 16:
        raise ValueError("Expected 4425 official tasks")
    multi = {q for q, c in all_ids.items() if c in MULTI}
    if len(multi) != 800 or sum(errors.values()) != len(multi - passed):
        raise ValueError("Invalid multi-turn result")
    return dict(
        groups=result["groups_pct"],
        ids=all_ids,
        passed=passed,
        multi=multi,
        errors=errors,
        counts={c: s["correct_count"] for c, s in cats.items()},
    )


def paired(a, b):
    if a["ids"] != b["ids"]:
        raise ValueError("Mismatched task IDs")
    u = a["passed"] & a["multi"]
    v = b["passed"] & b["multi"]
    return [len(u & v), len(u - v), len(v - u), len(v) - len(u)]


def training_rows(run):
    tasks = list(rows(Path(read(run / "config.json")["data"]) / "dev/tasks.jsonl"))
    # Remove natural requests inherited from v3 dev and every derived counterpart.
    old = {t["id"] for t in tasks if t.get("source_id")}
    novel = {t["id"] for t in tasks if t["id"] not in old and not old.intersection(t.get("parents", []))}
    if len(novel) != 336:
        raise ValueError("Unexpected held-out dev size")
    vals = {v["step"]: v for v in rows(run / "validation_metrics.jsonl")}
    if set(vals) != set(range(0, 61, 10)):
        raise ValueError("Missing validation steps")
    metrics = {m["step"]: m for m in rows(run / "metrics.jsonl")}
    if set(metrics) != set(range(1, 61)):
        raise ValueError("Missing training steps")
    for step, v in sorted(vals.items()):
        decisions = {
            r["task_id"]: r
            for f in (run / "validation").glob(f"step_{step:06d}_rank*.jsonl")
            for r in rows(f)
        }
        if (
            set(decisions) != {t["id"] for t in tasks}
            or sum(t["success"] for t in decisions.values()) != v["passed"]
        ):
            raise ValueError("Incomplete development trajectory")
        block = [metrics[i] for i in range(step - 9, step + 1)] if step else []
        groups = sum(m["sampled_groups"] for m in block)
        varied = sum(round(8 * (1 - m["zero_variance_group_fraction"])) for m in block)
        yield [
            step,
            v["passed"],
            sum(decisions[q]["success"] for q in novel),
            *[
                round(v["success_rates"][skill] * 100, 3)
                for skill in ["multi", "parallel", "semantic", "ordinary", "no_call"]
            ],
            round(v["loop_rate"] * 100, 3),
            round(v["repeat_rate"] * 100, 3),
            groups,
            varied,
        ]


def write_csv(path, columns, records):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(records)


def compare(root):
    ref = read(CTRL_END / "provenance.json")
    models = {
        "原始起点": load_model(root / "initial", "base", ref),
        "v3起点": load_model(root / "initial", "rl", ref),
        "SFT50": load_model(CTRL_START, "base", ref),
        "SFT50→RL60": load_model(CTRL_END, "rl", ref),
    }
    runs = {"SFT50→RL60": CONTROL / "rl"}
    for arm in ARMS:
        run = root / arm
        if read(run / "status.json")["completed_steps"] != 60 or read(run / "latest.json")["step"] != 60:
            raise ValueError("Need both final checkpoints")
        out = run / "post_train" / STEP / "bfcl"
        models[arm + "→RL60"] = load_model(out, "rl", ref)
        best = read(run / "best.json")["step"]
        if best != 60:
            models[f"{arm}→内部最优{best}"] = load_model(out, "base", ref)
        runs[arm + "→RL60"] = run
    control = models["SFT50→RL60"]
    comparisons = [
        ("原始起点", "SFT50"),
        ("SFT50", "SFT50→RL60"),
        ("原始起点", "raw→RL60"),
        ("v3起点", "v3→RL60"),
        ("SFT50→RL60", "raw→RL60"),
        ("SFT50→RL60", "v3→RL60"),
        ("raw→RL60", "v3→RL60"),
    ]
    for m in models.values():
        paired(control, m)
    lines = [
        "# 直接 GRPO 对照结果",
        "",
        "主比较为原始模型直接训练 60 步与 SFT50 后训练 60 步。v3 起点额外接受过单轮训练。内部最优仅作辅助结果，避免按测试成绩挑选 checkpoint。",
        "",
    ]

    def table(header, data):
        def line(row):
            return "| " + " | ".join(map(str, row)) + " |"

        lines.extend([line(header), line(["---"] + ["---:"] * (len(header) - 1)), *map(line, data), ""])

    table(
        ["模型", "Non-live", "Live", "多轮", "不调用", "原六子集", "并行 /440"],
        [
            [
                k,
                *[f"{m['groups'][g]:.3f}%" for g in KEYS],
                sum(v for c, v in m["counts"].items() if "parallel" in c),
            ]
            for k, m in models.items()
        ],
    )
    table(
        ["模型", "基础", "缺工具", "缺参数", "长上下文", "合计 /800"],
        [[k, *[m["counts"][c] for c in MULTI], len(m["passed"] & m["multi"])] for k, m in models.items()],
    )
    table(
        ["多轮配对", "均对", "对变错", "错变对", "净增正确", "净增百分点"],
        [
            [a + " 至 " + b, *paired(models[a], models[b]), f"{paired(models[a],models[b])[-1]/8:+.3f}"]
            for a, b in comparisons
        ],
    )
    diff = paired(control, models["raw→RL60"])[-1]
    own = paired(models["原始起点"], models["raw→RL60"])[-1]
    lines.extend(
        [
            f"原始模型直接训练相对 SFT 路线净增 {diff:+d} 题，相对自身起点净增 {own:+d} 题。两者衡量的问题不同。小幅变化需要多种子复核。",
            "",
        ]
    )
    keys = [
        "instance_state_mismatch",
        "execution_response_mismatch",
        "empty_turn_model_response",
        "force_terminated",
        "inference_error",
    ]
    table(
        ["模型", "状态不符", "返回不符", "缺少调用", "强制终止", "推理异常"],
        [[k, *[m["errors"]["multi_turn:" + code] for code in keys]] for k, m in models.items()],
    )
    lines.extend(
        [
            "初始和最终评测均使用 BFCL v4 的 16 个子集。推理异常保留在分母。上一轮对照复用已核验的历史数据。原始模型与 v3 重新测量起点。",
            "",
        ]
    )
    write_csv(
        root / "paired.csv",
        ["题号", "子集", *models],
        (
            [q, control["ids"][q], *[int(q in m["passed"]) for m in models.values()]]
            for q in sorted(control["ids"])
        ),
    )
    write_csv(
        root / "development.csv",
        [
            "路线",
            "step",
            "通过 /484",
            "排除 v3 开发来源后 /336",
            "多轮%",
            "并行%",
            "语义%",
            "普通%",
            "不调用%",
            "循环%",
            "重复%",
            "近10步含重采样组数",
            "近10步采用组有差异 /80",
        ],
        ([k, *r] for k, run in runs.items() for r in training_rows(run)),
    )
    (root / "comparison.md").write_text("\n".join(lines))


if __name__ == "__main__":
    import sys

    compare(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "runs/seed42")
