"""Build and audit the qwen3-feedback-sft-v3 dataset release archive."""
import collections
import datetime
import hashlib
import json
import os
import subprocess
import tarfile
import traceback
from pathlib import Path

ROOT = Path(os.environ.get("PROJECT_ROOT", "."))
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def write(name: str, payload: dict) -> None:
    (HERE / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def status(stage: str, **kw) -> None:
    write(
        "build_status.json",
        {"stage": stage, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), **kw},
    )


def command(script: str, *args) -> None:
    with (HERE / f"{script}.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            [str(ROOT / ".venv-bfcl/bin/python"), "-u", str(HERE / script), *map(str, args)],
            cwd=HERE,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "HF_HUB_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "PYTHONNOUSERSITE": "1",
            },
        )
    if proc.returncode:
        raise RuntimeError(f"{script} failed; inspect {script}.log")


def main() -> None:
    status("generating")
    command(
        "build_dataset.py",
        "--output",
        DATA,
        "--retention-source",
        ROOT / "datasets/qwen3-feedback-sft-v2/data",
    )

    status("reference_replay")
    command("test_dataset.py", "--data", DATA)

    status("tokenizing")
    command(
        "export_training.py",
        "--data",
        DATA,
        "--tokenizer",
        ROOT / "models/Qwen3-1.7B",
        "--max-length",
        "16384",
    )

    status("quality_audit")
    token_report = json.loads((DATA / "training_input_report.json").read_text(encoding="utf-8"))
    stats = collections.defaultdict(collections.Counter)
    mass = collections.Counter()
    supervision = collections.Counter()
    long_stats = collections.Counter()
    hashes = set()
    signatures = collections.Counter()

    with (DATA / "train.steps.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            bucket = "retention" if row["capability_bucket"] == "retention" else "core"
            w = row["sampling_weight"]
            target = row["total_tokens"] - row["prompt_tokens"]
            mass[bucket] += w
            supervision[bucket] += w * target
            stats[bucket]["steps"] += 1
            stats[bucket]["target_tokens"] += target
            stats[bucket]["input_tokens"] += row["total_tokens"]
            if row["total_tokens"] > 4096:
                long_stats["steps_over_4k"] += 1
            if row["total_tokens"] > 8192:
                long_stats["steps_over_8k"] += 1
            if row["prompt_tokens"] <= 0 or target <= 0:
                raise AssertionError("Empty prompt or supervision")

    assert abs(mass["core"] - 0.75) < 1e-9 and abs(mass["retention"] - 0.25) < 1e-9

    with (DATA / "train.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            digest = hashlib.sha256(
                json.dumps([row["tools"], row["messages"]], sort_keys=True).encode("utf-8")
            ).hexdigest()
            assert digest not in hashes
            hashes.add(digest)
            signatures[str(row.get("schema_layout", 0))] += 1
            if row.get("long_context_target"):
                long_stats["long_history_trajectories"] += 1

    audit = {
        "sampling_mass": dict(mass),
        "expected_supervised_token_fraction": {
            k: v / sum(supervision.values()) for k, v in supervision.items()
        },
        "token_counts": {k: dict(v) for k, v in stats.items()},
        "long_context": dict(long_stats),
        "schema_layout_counts": dict(signatures),
        "exact_core_duplicates": 0,
    }
    write("QUALITY_AUDIT.json", audit)

    files = {}
    excluded_names = {"build_status.json", "RELEASE.json", "MANIFEST.json"}
    for p in sorted(HERE.rglob("*")):
        if (
            p.is_file()
            and "__pycache__" not in p.parts
            and p.suffix not in {".log", ".gz"}
            and p.name not in excluded_names
        ):
            files[str(p.relative_to(HERE))] = {
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "bytes": p.stat().st_size,
            }
    write("MANIFEST.json", files)

    release_meta = {
        "version": "qwen3-feedback-sft-v3",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "train": 3600,
        "validation": 600,
        "test": 600,
        "reference_replay": json.loads((DATA / "harness_tests.json").read_text(encoding="utf-8")),
        "training_inputs": token_report,
        "manifest_sha256": hashlib.sha256((HERE / "MANIFEST.json").read_bytes()).hexdigest(),
    }
    write("RELEASE.json", release_meta)

    archive_path = HERE / "qwen3-feedback-sft-v3.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tar:
        for name in list(files) + ["MANIFEST.json", "RELEASE.json"]:
            tar.add(HERE / name, arcname=f"qwen3-feedback-sft-v3/{name}")

    status(
        "complete",
        release=str(HERE / "RELEASE.json"),
        archive_sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        status("failed", error=repr(exc))
        traceback.print_exc()
        raise
