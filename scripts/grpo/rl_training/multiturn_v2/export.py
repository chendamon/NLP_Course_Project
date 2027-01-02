#!/usr/bin/env python3
"""Export a committed training checkpoint as standalone BF16 Hugging Face weights."""

import argparse, json, os, uuid
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    cp = a.checkpoint.resolve()
    out = a.output.resolve()
    if (cp / "latest.json").exists():
        cp = Path(json.loads((cp / "latest.json").read_text())["checkpoint"])
    if not (cp / "complete.json").exists():
        raise ValueError("Not a committed checkpoint")
    if out.exists():
        raise FileExistsError(out)
    temp = out.with_name(out.name + ".tmp-" + uuid.uuid4().hex)
    temp.mkdir(parents=True)
    model = AutoModelForCausalLM.from_pretrained(
        cp / "hf", torch_dtype=torch.bfloat16, local_files_only=True
    )
    model.config.use_cache = True
    model.save_pretrained(temp, safe_serialization=True, max_shard_size="2GB")
    AutoTokenizer.from_pretrained(cp / "hf", local_files_only=True).save_pretrained(temp)
    (temp / "training_provenance.json").write_text(
        json.dumps(
            {"checkpoint": str(cp), "commit": json.loads((cp / "complete.json").read_text())}, indent=2
        )
        + "\n"
    )
    temp.rename(out)
    print(out)


if __name__ == "__main__":
    main()
