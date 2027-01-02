#!/usr/bin/env python3
"""Validate produced artifacts and exercise this machine's actual verl loader (CPU only)."""
import os
import argparse
import collections
import json
from pathlib import Path

import jsonschema
import pyarrow.parquet as pq
from omegaconf import OmegaConf
from transformers import AutoTokenizer
from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn

from prepare_xlam import normal, TOOLS_HEADER, TOOLS_FOOTER


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=Path, default=(Path(__file__).resolve().parents[1] / "rl_data/xlam_v1"))
    p.add_argument('--model', default=os.environ.get("GRPO_BASE_MODEL", "Qwen/Qwen3-1.7B"))
    args = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    summary, tool_sets, query_sets, source_sets = {}, {}, {}, {}
    for split in ('train', 'dev'):
        path = args.dataset / f'{split}.parquet'
        rows = pq.read_table(path).to_pylist()
        ids, names, queries, sources = set(), set(), set(), set()
        for r in rows:
            e = r['extra_info']
            assert e['index'] not in ids
            ids.add(e['index'])
            sources.add(e['source_id'])
            assert e['split'] == split
            assert r['reward_model']['style'] == 'rule'
            target = json.loads(r['reward_model']['ground_truth'])
            tools = json.loads(e['tools_json'])
            query = r['prompt'][1]['content']
            names.update(t['name'].casefold() for t in tools)
            queries.add(normal(query, True))
            # Tool JSON key order is allowed to differ in canonical metadata.
            # Verify the system content contains exactly the tool docs and fixed instructions.
            assert [m['role'] for m in r['prompt']] == ['system', 'user']
            system = r['prompt'][0]['content']
            assert system.startswith(TOOLS_HEADER) and system.endswith(TOOLS_FOOTER)
            body = system[len(TOOLS_HEADER):-len(TOOLS_FOOTER)]
            assert [json.loads(line) for line in body.splitlines() if line.strip()] == tools
            if target['action'] == 'call':
                assert len(target['calls']) == 1 and not e['synthetic']
                c = target['calls'][0]
                schema = next(t['parameters'] for t in tools if t['name'] == c['name'])
                jsonschema.Draft202012Validator(schema).validate(c['arguments'])
            else:
                assert target['action'] == 'no_call' and target['calls'] == [] and e['synthetic']
                assert e['negative_rule'].startswith('easy_cross_domain:')
            token_ids = tokenizer.apply_chat_template(r['prompt'], tokenize=True, add_generation_prompt=True, enable_thinking=True)
            assert len(token_ids) == e['prompt_tokens'] <= 4096
        cfg = OmegaConf.create({'prompt_key': 'prompt', 'max_prompt_length': 4096,
                                'truncation': 'error', 'filter_overlong_prompts': False,
                                'return_raw_chat': True, 'filter_overlong_prompts_workers': 1,
                                'cache_dir': str(args.dataset / 'loader_cache'),
                                'apply_chat_template_kwargs': {'enable_thinking': True}})
        ds = RLHFDataset(str(path), tokenizer=tokenizer, config=cfg)
        assert len(ds) == len(rows)
        representatives = [next(i for i,r in enumerate(rows) if r['extra_info']['task_type'] == kind)
                           for kind in ('single', 'multiple', 'no_call')
                           if any(r['extra_info']['task_type'] == kind for r in rows)]
        batch = collate_fn([ds[i] for i in representatives])
        assert batch['input_ids'].shape == (len(representatives), 4096)
        for j, i in enumerate(representatives):
            assert batch['reward_model'][j]['ground_truth'] == rows[i]['reward_model']['ground_truth']
            assert batch['extra_info'][j]['tools_json'] == rows[i]['extra_info']['tools_json']
            expected = tokenizer.apply_chat_template(rows[i]['prompt'], tokenize=False, add_generation_prompt=True, enable_thinking=True)
            actual_ids = batch['input_ids'][j][batch['attention_mask'][j].bool()]
            assert tokenizer.decode(actual_ids, skip_special_tokens=False) == expected
        summary[split] = {'rows_checked': len(rows), 'loader_rows': len(ds), 'batch_shape': list(batch['input_ids'].shape),
                          'kinds': dict(collections.Counter(r['extra_info']['task_type'] for r in rows))}
        tool_sets[split], query_sets[split], source_sets[split] = names, queries, sources
    assert not tool_sets['train'] & tool_sets['dev']
    assert not query_sets['train'] & query_sets['dev']
    assert not source_sets['train'] & source_sets['dev']
    summary['cross_split_overlap'] = {'tool_names': 0, 'normalized_queries': 0, 'source_ids': 0}
    summary['status'] = 'passed'
    (args.dataset / 'validation.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
