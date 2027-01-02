#!/usr/bin/env python3
"""CPU-only reward/config integration checks. Does not initialize Ray or train."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from verl import DataProto
from verl.trainer.ppo.reward import get_custom_reward_fn, load_reward_manager
from verl.utils.config import validate_config

ROOT = Path(__file__).resolve().parent


def wrap(obj):
    return '<tool_call>\n' + json.dumps(obj) + '\n</tool_call>'


def main():
    summary = {'scope': 'CPU-only configuration and reward tests; no model generation or optimizer update', 'configs': {}}
    configs = {}
    for name in ('tool_grpo', 'tool_grpo_smoke'):
        cfg = OmegaConf.load(ROOT / 'checks' / f'{name}_resolved.yaml')
        validate_config(cfg, use_reference_policy=True, use_critic=False)
        assert cfg.algorithm.adv_estimator == 'grpo'
        assert cfg.actor_rollout_ref.rollout.n > 1
        assert cfg.actor_rollout_ref.rollout.max_model_len >= cfg.data.max_prompt_length + cfg.data.max_response_length
        for path in [cfg.actor_rollout_ref.model.path, cfg.data.train_files, cfg.data.val_files, cfg.custom_reward_function.path]:
            assert Path(path).exists(), path
        configs[name] = cfg
        summary['configs'][name] = {'status': 'passed', 'steps': cfg.trainer.total_training_steps, 'rollout_n': cfg.actor_rollout_ref.rollout.n, 'prompt_batch': cfg.data.train_batch_size}
    cfg = configs['tool_grpo']
    reward = get_custom_reward_fn(cfg)
    binary_cfg = copy.deepcopy(cfg)
    binary_cfg.custom_reward_function.reward_kwargs.reward_mode = 'binary'
    binary = get_custom_reward_fn(binary_cfg)
    rows = pq.read_table(cfg.data.train_files).to_pylist() + pq.read_table(cfg.data.val_files).to_pylist()
    count = 0
    for r in rows:
        target = json.loads(r['reward_model']['ground_truth'])
        text = wrap(target['calls'][0]) if target['action'] == 'call' else 'No suitable tool is available.'
        args = {'data_source': r['data_source'], 'ground_truth': r['reward_model']['ground_truth'], 'extra_info': r['extra_info']}
        assert reward(solution_str=text, **args)['score'] == 1, r['extra_info']['index']
        assert binary(solution_str=text, **args)['score'] == 1
        assert reward(solution_str='', **args)['score'] == 0
        assert reward(solution_str=wrap({'name': '__nonexistent_tool__', 'arguments': {}}), **args)['score'] == 0
        count += 1
    summary['reference_roundtrip_rows'] = count
    summary['reference_note'] = 'Reference/synthetic replies were supplied to the scorer; this is not model accuracy.'

    # Test actual NaiveRewardManager tensor placement and metadata dispatch.
    tokenizer = AutoTokenizer.from_pretrained(cfg.actor_rollout_ref.model.path, local_files_only=True)
    positive = next(r for r in rows if r['extra_info']['task_type'] == 'single')
    negative = next(r for r in rows if r['extra_info']['task_type'] == 'no_call')
    expected_call = json.loads(positive['reward_model']['ground_truth'])['calls'][0]
    texts = [wrap(expected_call), wrap({'name': '__wrong__', 'arguments': {}}), 'No applicable tool.', wrap(expected_call)]
    examples = [positive, positive, negative, negative]
    ps = [tokenizer.apply_chat_template(r['prompt'], tokenize=True, add_generation_prompt=True, enable_thinking=True) for r in examples]
    rs = [tokenizer.encode(t, add_special_tokens=False) + [tokenizer.eos_token_id] for t in texts]
    plen, rlen = max(map(len, ps)), max(map(len, rs))
    prompts = torch.full((4, plen), tokenizer.pad_token_id, dtype=torch.long)
    responses = torch.full((4, rlen), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros((4, plen + rlen), dtype=torch.long)
    for i, (p, r) in enumerate(zip(ps, rs)):
        prompts[i, -len(p):] = torch.tensor(p)
        responses[i, :len(r)] = torch.tensor(r)
        mask[i, plen-len(p):plen] = 1
        mask[i, plen:plen+len(r)] = 1
    non_tensors = {k: np.array([copy.deepcopy(r[k]) for r in examples], dtype=object) for k in ('reward_model', 'data_source', 'extra_info')}
    data = DataProto.from_dict(tensors={'prompts': prompts, 'responses': responses, 'attention_mask': mask}, non_tensors=non_tensors)
    manager = load_reward_manager(cfg, tokenizer, num_examine=0)
    scored = manager(data, return_dict=True)
    actual = scored['reward_tensor'].sum(-1).tolist()
    assert actual == [1., 0., 1., 0.], actual
    assert len(scored['reward_extra_info']['exact_match']) == 4
    for i, r in enumerate(rs):
        assert scored['reward_tensor'][i, len(r)-1].item() == actual[i]
    summary['verl_reward_manager_scores'] = actual
    summary['status'] = 'passed'
    summary['sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [ROOT / 'tool_reward.py', ROOT / 'config/tool_grpo.yaml', ROOT / 'config/tool_grpo_smoke.yaml', ROOT / 'config/tool_grpo_common.yaml']}
    (ROOT / 'checks/validation.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
