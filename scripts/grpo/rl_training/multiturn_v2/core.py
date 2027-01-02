"""Decision-window objectives; no assumption of append-only conversation history."""

import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "rl_data/multiturn_v2_src"
sys.path.insert(0, str(SRC))
from tasks import Session, system, msg, single_score
from context import ContextBudgetError
from protocol import parse_output
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage, kl_penalty


def render(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )


def token_logprobs(model, prompt_ids, response_ids, device):
    """Only logits predicting response tokens; history/tool/user tokens incur no loss."""
    if not prompt_ids or not response_ids:
        raise ValueError("Empty prompt or response")
    inputs = torch.tensor([prompt_ids + response_ids[:-1]], dtype=torch.long, device=device)
    targets = torch.tensor(response_ids, dtype=torch.long, device=device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(input_ids=inputs, use_cache=False, logits_to_keep=len(response_ids)).logits[0]
    assert logits.shape[0] == len(response_ids)
    return -F.cross_entropy(logits.float(), targets, reduction="none")


class CaptureProbabilities(LogitsProcessor):
    """Record actual sampling log probabilities without retaining all vocabulary scores."""

    def __init__(self):
        self.previous = None
        self.values = []

    def __call__(self, input_ids, scores):
        if self.previous is not None:
            self.values.append(float(self.previous[0, input_ids[0, -1]].item()))
        self.previous = scores.float().log_softmax(-1).detach()
        return scores

    def finish(self, last_token):
        if self.previous is not None:
            self.values.append(float(self.previous[0, last_token].item()))
        self.previous = None
        return self.values


class HFSampler:
    def __init__(self, model, tokenizer, device, max_new_tokens=1024):
        self.model, self.tokenizer, self.device = model, tokenizer, device
        self.max_new_tokens = max_new_tokens
        eos = model.generation_config.eos_token_id or tokenizer.eos_token_id
        self.eos_ids = list(eos) if isinstance(eos, list) else [eos]

    @torch.no_grad()
    def generate(self, prompt_ids, limit, greedy=False):
        self.model.eval()
        limit = min(int(limit), self.max_new_tokens)
        if len(prompt_ids) + limit + 64 > self.model.config.max_position_embeddings:
            raise ContextBudgetError("Request exceeds actual model capacity")
        if limit < 1:
            raise ContextBudgetError("No output budget")
        capture = CaptureProbabilities()
        cfg = GenerationConfig(
            max_new_tokens=limit,
            do_sample=not greedy,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            num_beams=1,
            repetition_penalty=1.0,
            eos_token_id=self.eos_ids,
            pad_token_id=self.tokenizer.pad_token_id,
            use_cache=True,
        )
        x = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        with torch.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            result = self.model.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                generation_config=cfg,
                use_model_defaults=False,
                logits_processor=LogitsProcessorList([capture]),
            )
        response = result[0, len(prompt_ids) :].tolist()
        old = capture.finish(response[-1]) if response else []
        assert len(response) == len(old)
        visible = response[:-1] if response and response[-1] in self.eos_ids else response
        text = self.tokenizer.decode(visible, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return {
            "prompt_ids": prompt_ids,
            "response_ids": response,
            "old_logprobs": old,
            "text": text,
            "truncated": not response or response[-1] not in self.eos_ids,
            "prompt_sha256": hashlib.sha256(bytes(np.asarray(prompt_ids, dtype=np.int64))).hexdigest(),
        }


def collect(row, tok, sampler, cfg, greedy=False, stop=lambda: False):
    windows = []

    def generate(prompt):
        ids = tok.encode(render(tok, prompt), add_special_tokens=False)
        if len(ids) > 12288:
            raise ContextBudgetError("history limit")
        w = sampler.generate(ids, cfg["max_new_tokens"], greedy)
        windows.append(w)
        return w["text"]

    ep = None
    try:
        if row["kind"] == "single":
            text = generate([system(row["tools"]), msg("user", row["user"])])
            reward, success, failure = single_score(row, text)
        else:
            ep = Session(row, tok)
            while not ep.done:
                if stop():
                    ep.fail("interrupted")
                    break
                if ep.steps >= cfg["episode_steps"] or ep.turn_steps >= cfg["turn_steps"]:
                    ep.fail("step_limit")
                    break
                ep.respond(generate(ep.prompt()))
            reward, success, failure = ep.score(), ep.success, ep.failure
    except ContextBudgetError:
        reward, success, failure = -1.0, False, "context_limit"
    if any(w.get("truncated") for w in windows):
        reward, success, failure = -1.0, False, "truncated"
    return dict(
        task_id=row["id"],
        kind=row["kind"],
        mode=row["mode"],
        reward=reward,
        success=success,
        failure=failure,
        steps=len(windows),
        windows=windows,
        trace=ep.log if ep else [],
        repeats=ep.repeats if ep else 0,
        completed_goals=ep.point if ep else int(success),
        compactions=ep.ctx.compactions if ep else 0,
        skill=row.get("skill"),
    )


def grpo_advantages(rewards, group_ids):
    values = torch.tensor(rewards, dtype=torch.float32).reshape(-1, 1)
    mask = torch.ones_like(values)
    adv, _ = compute_grpo_outcome_advantage(
        values, mask, np.asarray(group_ids), norm_adv_by_std_in_grpo=True
    )
    return adv[:, 0].tolist()


def window_objective(
    new_logp, old_logp, ref_logp, advantage, episode_tokens, episode_weight, clip_ratio=0.2, kl_coef=0.001
):
    if episode_tokens < 1:
        raise ValueError("Empty episode cannot have a window objective")
    ratio = torch.exp(torch.clamp(new_logp - old_logp, min=-20, max=20))
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * advantage)
    kl = kl_penalty(new_logp, ref_logp, "low_var_kl")
    scale = episode_weight / episode_tokens
    loss = (-surrogate + kl_coef * kl).sum() * scale
    return loss, {
        "policy_loss": float((-surrogate).sum().detach()) * scale,
        "kl": float(kl.sum().detach()) * scale,
        "clip_fraction": float(((ratio - 1).abs() > clip_ratio).sum().detach()) * scale,
        "old_recompute_max_abs": float((new_logp - old_logp).abs().max().detach()),
    }


def sft_indices(size, step, world, rank, local_batch, seed):
    global_batch = world * local_batch
    batches = math.ceil(size / global_batch)
    epoch, offset = divmod(step, batches)
    order = np.random.default_rng(seed + epoch).permutation(size)
    return [int(order[(offset * global_batch + rank * local_batch + i) % size]) for i in range(local_batch)]
