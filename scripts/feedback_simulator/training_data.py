"""PyTorch dataset and completion-only collator for multi-turn tool-use SFT."""
import json
import torch
from torch.utils.data import Dataset, WeightedRandomSampler


class JsonlStepDataset(Dataset):
    """Memory-light indexed reader over JSONL step records with sampling weights."""

    def __init__(self, path: str):
        self.path = path
        self.offsets = []
        self.weights = []
        with open(path, "rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                self.offsets.append(offset)
                self.weights.append(float(row.get("sampling_weight", 1.0)))

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, idx: int) -> dict:
        with open(self.path, "rb") as f:
            f.seek(self.offsets[idx])
            return json.loads(f.readline())

    def sampler(self, seed: int = 20261210) -> WeightedRandomSampler:
        gen = torch.Generator().manual_seed(seed)
        return WeightedRandomSampler(self.weights, len(self), replacement=True, generator=gen)


class CompletionOnlyCollator:
    """Pad sequences and mask prompt tokens with -100 so loss applies only to completions."""

    def __init__(self, tokenizer, max_length: int = 8192):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, examples: list[dict]) -> dict:
        ids = []
        labels = []
        for row in examples:
            prefix = self.tokenizer.encode(row["prompt"], add_special_tokens=False)
            seq = self.tokenizer.encode(row["prompt"] + row["completion"], add_special_tokens=False)
            assert seq[: len(prefix)] == prefix
            if len(seq) > self.max_length:
                raise ValueError("Overlength record; do not silently truncate")
            ids.append(seq)
            labels.append([-100] * len(prefix) + seq[len(prefix) :])

        width = max(map(len, ids))
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id

        return {
            "input_ids": torch.tensor([x + [pad] * (width - len(x)) for x in ids]),
            "attention_mask": torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x in ids]),
            "labels": torch.tensor([x + [-100] * (width - len(x)) for x in labels]),
        }
