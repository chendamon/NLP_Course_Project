#!/usr/bin/env python3
"""Convert BFCL v4 Multi-Turn trajectory (from worker.py / rollout) into Skill-Transfer's
native `trajectory_json_v1` schema so `trajectory_parser.py` and `run_abstractor.py`
parse every thought, tool call, argument dict, and tool observation cleanly.
"""
from __future__ import annotations

import json
import re
from typing import Any

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _extract_calls_from_assistant(msg: dict[str, Any]) -> tuple[str, list[tuple[str, Any]]]:
    """Return (thought_or_text, [(tool_name, args_obj), ...]) from an assistant message."""
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "").strip()

    thinks = [m.strip() for m in _THINK_RE.findall(content) if m.strip()]
    if reasoning and reasoning not in thinks:
        thinks.insert(0, reasoning)

    calls: list[tuple[str, Any]] = []
    # Structured tool_calls (OpenAI format)
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        name = fn.get("name") or tc.get("name") or ""
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args)
            except Exception:
                args_obj = raw_args
        else:
            args_obj = raw_args
        if name:
            calls.append((name, args_obj))

    # Inline Qwen <tool_call>{...}</tool_call> tags
    if not calls:
        for raw_json in _TOOL_CALL_RE.findall(content):
            try:
                obj = json.loads(raw_json)
                name = obj.get("name", "")
                args_obj = obj.get("arguments", {})
                if name:
                    calls.append((name, args_obj))
            except Exception:
                pass

    # Remaining non-think, non-tool_call text
    clean_text = _TOOL_CALL_RE.sub("", _THINK_RE.sub("", content)).strip()
    thought = "\n".join(thinks)
    if clean_text and not calls:
        thought = (thought + "\n[Assistant Response] " + clean_text).strip() if thought else clean_text
    return thought, calls


def bfcl_trace_to_trajectory_json_v1(
    *,
    task_id: str,
    category: str,
    agent_id: str,
    passed: bool,
    trace: list[dict[str, Any]],
    error_type: str | None = None,
    error_message: str | None = None,
) -> dict[str, Any]:
    """Build a Skill-Transfer `trajectory_json_v1` dict from a BFCL multi-turn message trace."""
    steps: list[dict[str, Any]] = []
    pending_tool_indices: list[int] = []

    for msg in trace:
        role = msg.get("role", "")
        if role == "user":
            txt = str(msg.get("content") or "").strip()
            if txt:
                steps.append({"type": "thought", "content": f"[User] {txt[:500]}"})
            pending_tool_indices.clear()
        elif role == "assistant":
            thought, calls = _extract_calls_from_assistant(msg)
            if thought:
                steps.append({"type": "thought", "content": thought[:1200]})
            pending_tool_indices = []
            for name, args_obj in calls:
                steps.append({
                    "type": "tool_call",
                    "tool": name,
                    "args": args_obj,
                    "observation": "",
                })
                pending_tool_indices.append(len(steps) - 1)
        elif role == "tool":
            obs = str(msg.get("content") or "").strip()
            if pending_tool_indices:
                idx = pending_tool_indices.pop(0)
                steps[idx]["observation"] = obs
            else:
                steps.append({
                    "type": "tool_call",
                    "tool": str(msg.get("name") or "tool_response"),
                    "args": {},
                    "observation": obs,
                })

    if not passed and (error_type or error_message):
        steps.append({
            "type": "thought",
            "content": f"[Evaluation Failure] {error_type or ''}: {str(error_message or '')[:400]}".strip(),
        })

    return {
        "format": "trajectory_json_v1",
        "agent": agent_id,
        "task_id": task_id,
        "category": category,
        "outcome": "pass" if passed else "fail",
        "error_type": error_type,
        "steps": steps,
    }
