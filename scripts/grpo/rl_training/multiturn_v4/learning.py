"""Online GRPO with explicit decision credit and independent validation metrics."""

from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
sys.path[1:1] = [str(HERE.parent / "multiturn_v2"), str(HERE.parents[1] / "rl_data/multiturn_v4_src")]
from environment import Session, Original
import core, policy
from context import ContextBudgetError


def collect(row, tok, sampler, cfg, greedy=False, stop=lambda: False):
    if row["kind"] == "single":
        return core.collect(row, tok, sampler, cfg, greedy, stop)
    ep = Session(row, tok)
    windows = []
    try:
        while not ep.done:
            if stop():
                ep.fail("interrupted")
                break
            if ep.steps >= cfg["episode_steps"] or ep.turn_steps >= cfg["turn_steps"]:
                ep.fail("step_limit")
                break
            ids = tok.encode(core.render(tok, ep.prompt()), add_special_tokens=False)
            if len(ids) > 12288:
                raise ContextBudgetError("history limit")
            w = sampler.generate(ids, cfg["max_new_tokens"], greedy)
            windows.append(w)
            if w["truncated"]:
                # A partial call or pause answer must never be executed.
                ep.respond("")
                ep.failure = "truncated"
                break
            ep.respond(w["text"])
    except ContextBudgetError:
        ep.fail("context_limit")
    return record(row, ep, windows, cfg["reward"])


def record(row, ep, windows, method):
    assert len(ep.events) == len(windows)
    base = Original.score(ep)
    if ep.failure in ("truncated", "context_limit"):
        base = -1.0
    kind, calls = core.parse_output(windows[0]["text"]) if windows else ("invalid", None)
    return dict(
        task_id=row["id"],
        kind="multi",
        mode=row["mode"],
        family=row["family"],
        reward=ep.score() if method == "staged" else base,
        legacy_reward=base,
        success=ep.success,
        failure=ep.failure,
        steps=len(windows),
        windows=windows,
        trace=ep.log,
        repeats=ep.repeats,
        completed_goals=ep.point,
        compactions=ep.ctx.compactions,
        skill=None,
        events=ep.events,
        first_batch=kind == "call" and len(calls) > 1,
        turns=len(row["turns"]),
    )


def normalized(values):
    if len(set(values)) < 2:
        return [0.0] * len(values)
    return core.grpo_advantages(values, ["g"] * len(values))


def assign(rows, method):
    """Keep single-turn GRPO. For multi-turn, compare actions only at identical visible prefixes."""
    assert len({r["task_id"] for r in rows}) == 1
    whole = normalized([r["reward"] for r in rows])
    wins = sum(r["success"] for r in rows)
    staged = method == "staged" and rows[0]["kind"] == "multi"
    states = defaultdict(list)
    for r, adv in zip(rows, whole):
        r["episode_advantage"] = adv
        for w in r["windows"]:
            w["advantage"] = adv
        if staged:
            for e, w in zip(r["events"], r["windows"]):
                states[(e["turn"], w["prompt_sha256"])].append((r, e, w))
    for cohort in states.values():
        local = normalized([e["local"] for _, e, _ in cohort])
        for (r, e, w), a in zip(cohort, local):
            # A later format error cannot turn a verified correct prefix into a negative example.
            drive = 0.65 * a + 0.35 * r["episode_advantage"]
            if e["invalid"]:
                drive = min(0.0, drive)
            elif e["useful"]:
                drive = max(0.0, drive)
            else:
                drive = 0.0
            w["advantage"] = drive * (1.0 if wins else 0.25)
            w["local_advantage"] = a
    return summary(rows)


def summary(rows):
    wins = sum(r["success"] for r in rows)
    windows = [w for r in rows for w in r["windows"]]

    def has(r):
        return any(abs(w["advantage"]) > 1e-6 for w in r["windows"])

    return dict(
        kind=rows[0]["kind"],
        wins=wins,
        mixed=0 < wins < len(rows),
        all_failed=wins == 0,
        flat=len({r["reward"] for r in rows}) == 1,
        active=sum(map(has, rows)),
        positive=sum(w["advantage"] > 1e-6 for w in windows),
        positive_unverified=sum(
            w["advantage"] > 1e-6 and not e["useful"]
            for r in rows
            for w, e in zip(r["windows"], r.get("events", []))
        ),
        positive_no_progress=sum(
            not any(e["useful"] for e in r.get("events", []))
            and any(w["advantage"] > 1e-6 for w in r["windows"])
            for r in rows
            if r["kind"] == "multi"
        ),
        truncated=sum(r["failure"] == "truncated" for r in rows),
        dependency_errors=sum(any(e["dependency_error"] for e in r.get("events", [])) for r in rows),
        mean_reward=mean(r["reward"] for r in rows),
    )


def priority(s):
    # Prefer success/failure contrasts, then verified prefixes. Never discard one for a worse retry.
    return (s["mixed"], s["positive"] > 0, s["active"], s["wins"], s["mean_reward"])


def needs_retry(s, cfg):
    if cfg["reward"] == "outcome" or s["kind"] == "single":
        return s["flat"]
    return s["flat"] or (s["all_failed"] and not s["positive"])


def rates(rows):
    n = len(rows)
    if not n:
        return {"tasks": 0}
    events = [e for r in rows for e in r["events"]]
    pauses = [e for e in events if e["pause"]]

    def rate(v):
        return sum(v) / len(v) if v else None

    stats = dict(
        tasks=n,
        complete=mean(r["success"] for r in rows),
        first=mean(r["completed_goals"] >= 1 for r in rows),
        second=mean(r["completed_goals"] >= 2 for r in rows),
        pause_reached=len(pauses),
        pause_pass=rate([e["completed"] for e in pauses]),
        truncated=mean(r["failure"] == "truncated" for r in rows),
        dependency_error=mean(any(e["dependency_error"] for e in r["events"]) for r in rows),
        grounded=mean(any(e["grounded"] for e in r["events"]) for r in rows),
    )
    for reason in ["clarify", "tool_restore"]:
        reached = [
            (r, j)
            for r in rows
            for j in {e["turn"] for e in r["events"] if e["resume"]}
            if any(e["turn"] == j - 1 and e["pause"] == reason for e in r["events"])
        ]
        stats[reason + "_resume_reached"] = len(reached)
        stats[reason + "_resume_pass"] = rate([r["completed_goals"] > j for r, j in reached])
    return stats


def validation(rows, step, smoke):
    out = policy.metrics(rows, step, smoke)
    multi = [r for r in rows if r["kind"] == "multi"]
    out["diagnostics"] = {
        k: rates(v)
        for k, v in dict(
            all=multi,
            original=[r for r in multi if r["family"] != "bridge"],
            bridge=[r for r in multi if r["family"] == "bridge"],
        ).items()
    }
    out["diagnostics"]["by_mode"] = {
        m: rates([r for r in multi if r["mode"] == m]) for m in sorted({r["mode"] for r in multi})
    }
    for m in ["serial", "cursor_pair", "independent"]:
        part = [r for r in multi if r["mode"] == m]
        if part:
            out["diagnostics"]["by_mode"][m]["first_batch_rate"] = mean(r["first_batch"] for r in part)
    return out
