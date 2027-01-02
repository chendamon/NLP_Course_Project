#!/usr/bin/env python3
"""Run BFCL v4 Multi-Turn rollout (Weak local vLLM `m4` OR Strong `qwen3.8-flash`) with a given SKILL.md,
score with official BFCL v4 `_evaluate_single_multi_turn_entry`, and export Skill-Transfer `trajectory_json_v1`.

Run with `<PROJECT_ROOT>/.venv-bfcl/bin/python`.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

ROOT = Path(os.environ.get('PROJECT_ROOT', '.'))
SKILLOPT_BFCL = ROOT / "experiments/skillopt/bfcl_v4"
BF_RUN = ROOT / "experiments/bfcl-v4/runs/qwen3-1.7b-sft-v8a-ck600-thinking-full-1x-c192-20261214T024522Z"

sys.path.insert(0, str(BF_RUN / "runtime"))
sys.path.insert(0, str(SKILLOPT_BFCL))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from openai import OpenAI  # noqa: E402
from bfcl_eval.eval_checker.eval_runner import (  # noqa: E402
    _evaluate_single_multi_turn_entry,
    load_dataset_entry,
    load_ground_truth_entry,
)
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (  # noqa: E402
    execute_multi_turn_func_call,
)
try:
    from st_convert_worker_to_st import bfcl_trace_to_trajectory_json_v1  # noqa: E402
except ImportError:
    from convert_worker_to_st import bfcl_trace_to_trajectory_json_v1  # noqa: E402


def read_skill_body(skill_md: Path | None) -> str:
    if skill_md is None or not skill_md.is_file():
        return ""
    txt = skill_md.read_text(encoding="utf-8").strip()
    # Strip YAML front-matter if present
    if txt.startswith("---"):
        parts = txt.split("---", 2)
        if len(parts) == 3:
            txt = parts[2].strip()
    return txt


def read_key_file(path_str: str) -> str:
    p = Path(path_str).expanduser()
    if not p.is_file():
        return ""
    txt = p.read_text(encoding="utf-8").strip()
    if "=" in txt:
        txt = txt.split("=", 1)[1].strip().strip('"').strip("'")
    return txt


def bfcl_funcs_to_openai_tools(funcs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert BFCL function definitions to standard OpenAI Chat Completions tools schema."""
    tools = []
    for fn in funcs:
        params = deepcopy(fn.get("parameters") or {"type": "object", "properties": {}})
        # BFCL uses "dict" instead of "object" in top-level parameters.type
        def _fix_types(node: Any) -> Any:
            if isinstance(node, dict):
                t = node.get("type")
                if t == "dict":
                    node["type"] = "object"
                elif t == "float":
                    node["type"] = "number"
                elif t == "tuple":
                    node["type"] = "array"
                for v in node.values():
                    _fix_types(v)
            elif isinstance(node, list):
                for x in node:
                    _fix_types(x)
        _fix_types(params)
        tools.append({
            "type": "function",
            "function": {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": params,
            },
        })
    return tools


def run_one_openai_chat(
    client: OpenAI,
    model: str,
    task: dict[str, Any],
    skill_text: str,
    max_steps_per_turn: int = 12,
) -> tuple[list[list[str]], list[dict[str, Any]]]:
    """Run a BFCL Multi-Turn task via standard OpenAI Chat Completions tool calling (for qwen3.8-flash)."""
    test_id = task["id"]
    initial_config = task["initial_config"]
    involved_classes = task["involved_classes"]
    long_context = "long_context" in test_id
    missed_funcs = deepcopy(task.get("missed_function", {}))
    current_funcs = deepcopy(task.get("function", []))

    messages: list[dict[str, Any]] = []
    if skill_text:
        messages.append({"role": "system", "content": skill_text})

    all_turn_model_responses: list[list[str]] = []
    trace: list[dict[str, Any]] = []

    for turn_idx, turn_msgs in enumerate(task["question"]):
        # Inject newly available tools for multi_turn_miss_func
        if str(turn_idx) in missed_funcs:
            current_funcs.extend(missed_funcs[str(turn_idx)])
        tools = bfcl_funcs_to_openai_tools(current_funcs)

        for m in turn_msgs:
            if m.get("role") == "system":
                if messages and messages[0]["role"] == "system":
                    messages[0]["content"] = m["content"] + "\n\n" + messages[0]["content"]
                else:
                    messages.insert(0, dict(m))
            else:
                messages.append(dict(m))
                trace.append(dict(m))

        turn_calls_for_eval: list[str] = []
        for _step in range(max_steps_per_turn):
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools if tools else None,
                temperature=0.0,
                max_tokens=2048,
            )
            msg = resp.choices[0].message
            asst_dict: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
            if getattr(msg, "reasoning_content", None):
                asst_dict["reasoning_content"] = msg.reasoning_content

            if not msg.tool_calls:
                messages.append(asst_dict)
                trace.append(asst_dict)
                break

            tc_dicts = []
            func_call_strs = []
            for tc in msg.tool_calls:
                fn_name = tc.function.name
                raw_args = tc.function.arguments or "{}"
                tc_dicts.append({
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": fn_name, "arguments": raw_args},
                })
                try:
                    args_dict = json.loads(raw_args)
                    kv = ", ".join(f"{k}={repr(v)}" for k, v in args_dict.items())
                    func_call_strs.append(f"{fn_name}({kv})")
                except Exception:
                    func_call_strs.append(f"{fn_name}()")

            asst_dict["tool_calls"] = tc_dicts
            messages.append(asst_dict)
            trace.append(asst_dict)
            turn_calls_for_eval.append(json.dumps(
                [{tc["function"]["name"]: tc["function"]["arguments"]} for tc in tc_dicts],
                ensure_ascii=False,
            ))

            # Execute BFCL stateful tools
            exec_results, _ = execute_multi_turn_func_call(
                func_call_strs,
                initial_config,
                involved_classes,
                model_name=model.replace("/", "_"),
                test_entry_id=test_id,
                long_context=long_context,
                is_evaL_run=False,
            )
            for tc, obs in zip(tc_dicts, exec_results):
                tmsg = {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": tc["function"]["name"],
                    "content": str(obs),
                }
                messages.append(tmsg)
                trace.append(tmsg)

        all_turn_model_responses.append(turn_calls_for_eval)

    return all_turn_model_responses, trace


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-json", type=Path, required=True)
    ap.add_argument("--skill-md", type=Path, default=None)
    ap.add_argument("--role", choices=["strong", "weak"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--api-key-file", default="")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    api_key = args.api_key or (read_key_file(args.api_key_file) if args.api_key_file else "EMPTY")
    skill_text = read_skill_body(args.skill_md)
    items = json.loads(args.tasks_json.read_text(encoding="utf-8"))

    # Load official BFCL dataset & ground truth
    wanted = {x["id"] for x in items}
    tasks, score_tasks, answers = {}, {}, {}
    for cat in sorted({x["task_type"] for x in items}):
        tasks.update({r["id"]: r for r in load_dataset_entry(cat) if r["id"] in wanted})
        score_tasks.update({
            r["id"]: r
            for r in load_dataset_entry(cat, include_prereq=False, include_language_specific_hint=False)
            if r["id"] in wanted
        })
        answers.update({r["id"]: r["ground_truth"] for r in load_ground_truth_entry(cat) if r["id"] in wanted})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases_dir = args.out_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    if args.role == "weak":
        # Use SkillOpt's QwenFCHandler (Thinking prefill, aligned with BFCL v4)
        os.environ["VLLM_ENDPOINT"] = args.base_url.rstrip("/").removesuffix("/v1")
        import worker as bfcl_worker  # noqa: E402
        handler = bfcl_worker.make_handler(args.model)
        handler.base_url = args.base_url.rstrip("/")
        handler.client = OpenAI(base_url=args.base_url.rstrip("/"), api_key=api_key)

        def run_item(it: dict) -> dict:
            tid = it["id"]
            task = bfcl_worker.inject(tasks[tid], skill_text)
            try:
                result, meta = handler.inference(task, include_input_log=False, exclude_state_log=True)
            except Exception as exc:
                result = f"Error during inference: {exc}"
                meta = {"error_type": "multi_turn:inference_error"}
            trace = bfcl_worker.trajectory(meta) if isinstance(meta, dict) else []
            score = _evaluate_single_multi_turn_entry(
                handler, tid, result, answers[tid], score_tasks[tid], args.model, it["task_type"]
            )
            passed = bool(score.get("valid", False))
            err_type = None if passed else str(score.get("error_type") or meta.get("error_type") or "mismatch")
            err_msg = None if passed else str(score.get("error_message") or "")
            return _save_case(it, passed, err_type, err_msg, trace, cases_dir, args.role, args.model)
    else:
        # Strong OpenAI-compatible API (qwen3.8-flash)
        client = OpenAI(base_url=args.base_url.rstrip("/"), api_key=api_key)
        import worker as bfcl_worker  # noqa: E402
        eval_handler = bfcl_worker.make_handler(args.model)

        def run_item(it: dict) -> dict:
            tid = it["id"]
            try:
                result, trace = run_one_openai_chat(client, args.model, tasks[tid], skill_text)
            except Exception as exc:
                return _save_case(it, False, "api_error", str(exc), [], cases_dir, args.role, args.model)
            score = _evaluate_single_multi_turn_entry(
                eval_handler, tid, result, answers[tid], score_tasks[tid], args.model, it["task_type"]
            )
            passed = bool(score.get("valid", False))
            err_type = None if passed else str(score.get("error_type") or "mismatch")
            err_msg = None if passed else str(score.get("error_message") or "")
            return _save_case(it, passed, err_type, err_msg, trace, cases_dir, args.role, args.model)

    records = []
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        for rec in pool.map(run_item, items):
            records.append(rec)
            print(f"[{args.role}:{args.model}] {rec['id']} -> {'PASS' if rec['passed'] else 'FAIL'} ({rec['error_type'] or 'ok'})", flush=True)

    by_cat = collections.defaultdict(lambda: [0, 0])
    for r in records:
        by_cat[r["task_type"]][1] += 1
        if r["passed"]:
            by_cat[r["task_type"]][0] += 1

    n_pass = sum(1 for r in records if r["passed"])
    summary = {
        "role": args.role,
        "model": args.model,
        "skill_md": str(args.skill_md) if args.skill_md else None,
        "total": len(records),
        "passed": n_pass,
        "accuracy": round(n_pass / max(1, len(records)), 4),
        "per_category": {k: {"passed": v[0], "total": v[1], "acc": round(v[0] / max(1, v[1]), 4)} for k, v in sorted(by_cat.items())},
        "passed_ids": [r["id"] for r in records if r["passed"]],
        "failed_ids": [r["id"] for r in records if not r["passed"]],
    }
    (args.out_dir / f"{args.role}_eval.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== {args.role.upper()} SUMMARY ({args.model}): {n_pass}/{len(records)} ({100*summary['accuracy']:.2f}%) ===", flush=True)


def _save_case(
    it: dict,
    passed: bool,
    err_type: str | None,
    err_msg: str | None,
    trace: list[dict[str, Any]],
    cases_dir: Path,
    role: str,
    model: str,
) -> dict:
    cdir = cases_dir / it["id"]
    cdir.mkdir(parents=True, exist_ok=True)
    traj = bfcl_trace_to_trajectory_json_v1(
        task_id=it["id"],
        category=it["task_type"],
        agent_id=model,
        passed=passed,
        trace=trace,
        error_type=err_type,
        error_message=err_msg,
    )
    (cdir / f"{role}_trajectory.json").write_text(
        json.dumps(traj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "id": it["id"],
        "task_type": it["task_type"],
        "passed": passed,
        "error_type": err_type,
    }


if __name__ == "__main__":
    main()
