"""Zero-BFCL-leakage decontamination guard used during training dataset construction."""
from __future__ import annotations

import collections
import hashlib
import json
import re
from pathlib import Path
from typing import Callable


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def benchmark_guard(
    bfcl_data_dir: str | Path,
    audit_output_path: str | Path | None = None,
) -> Callable[[str], bool]:
    """Build a BFCL v4 user-query exclusion predicate (normalized exact + 5-word shingle >= 85% containment).

    Reads only user query strings from `BFCL_v4_*.json` (never answers) and returns
    `overlap(text) -> bool` indicating whether `text` matches or overlaps any BFCL v4 prompt.
    """
    data_dir = Path(bfcl_data_dir)
    queries: set[str] = set()
    shingles: dict[tuple[str, ...], set[int]] = collections.defaultdict(set)
    norms: list[set[tuple[str, ...]]] = []
    files: list[dict[str, str]] = []

    def walk(x: object):
        if isinstance(x, dict):
            if x.get("role") == "user" and isinstance(x.get("content"), str):
                yield x["content"]
            for k, v in x.items():
                if k not in ("function", "tools", "initial_config"):
                    yield from walk(v)
        elif isinstance(x, list):
            for y in x:
                yield from walk(y)

    for p in sorted(data_dir.glob("BFCL_v4_*.json")):
        files.append({"path": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
        text = p.read_text(encoding="utf-8")
        try:
            parsed = json.loads(text)
            records = parsed if isinstance(parsed, list) else [parsed]
        except json.JSONDecodeError:
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
        for r in records:
            for qtext in walk(r):
                n = norm(qtext)
                if len(n) < 40 or n in queries:
                    continue
                queries.add(n)
                idx = len(norms)
                words = n.split()
                sh_set = {tuple(words[j : j + 5]) for j in range(max(0, len(words) - 4))}
                norms.append(sh_set)
                for sh in sh_set:
                    shingles[sh].add(idx)

    def overlap(text: str) -> bool:
        n = norm(text)
        if len(n) < 40:
            return False
        if n in queries:
            return True
        ws = n.split()
        sh_set = {tuple(ws[j : j + 5]) for j in range(max(0, len(ws) - 4))}
        if len(sh_set) < 8:
            return False
        hits = collections.Counter(i for sh in sh_set for i in shingles.get(sh, ()))
        return any(h / min(len(sh_set), len(norms[i])) >= 0.85 and h >= 8 for i, h in hits.items())

    if audit_output_path is not None:
        Path(audit_output_path).write_text(
            json.dumps({"source_files": files, "user_queries": len(queries)}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return overlap
