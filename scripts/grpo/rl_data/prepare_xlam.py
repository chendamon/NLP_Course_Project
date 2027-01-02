#!/usr/bin/env python3
"""Build local, single-step tool-call RL data for verl. No model/API calls."""
import os
import argparse
import ast
import collections
import hashlib
import json
import random
import re
import subprocess
import unicodedata
from pathlib import Path

import jsonschema
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

VERSION = 'xlam-single-step-v1'
TOOLS_HEADER = '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>'
TOOLS_FOOTER = '\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
# Conservative, source-specific domains for EASY synthetic no-call examples.
DOMAIN_TERMS = {
    'weather': r'\b(weather|forecast|rainfall|humidity)\b',
    'recipe': r'\b(recipe|recipes|ingredient|ingredients|cooking)\b',
    'stock': r'\b(stock|stocks|earnings|dividend|dividends|ticker)\b',
    'movie': r'\b(movie|movies|film|films|cinema)\b',
    'math': r'\b(gcd|lcm|factorial|fibonacci|prime|polynomial|derivative|integral|median|variance|standard deviation|triangle|circle|quadratic|cosine similarity)\b',
}
# Names inspected in xLAM. Descriptions must also match the corresponding domain.
SAFE_DONORS = {
    'weather': {'getforecastweather', 'get_weather_updates', 'weather_report', 'ski_weather_api'},
    'recipe': {'generate_recipe', 'get_recipe_by_id', 'get_recipes_details', 'v1_recipe', 'all_keto_recipes_by_category'},
    'stock': {'stock_earnings', 'stock_key_statistics_stock'},
    'math': {'greatest_common_divisor', 'calculate_factorial', 'factorial', 'prime_factorization', 'least_common_multiple', 'circle_area', 'fibonacci', 'solve_quadratic', 'calculate_median'},
}


def dump(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def normal(text, mask_numbers=False):
    text = unicodedata.normalize('NFKC', text).casefold()
    if mask_numbers:
        text = re.sub(r'(?<!\w)[+-]?\d+(?:[.,]\d+)*', ' NUM ', text)
    return ' '.join(re.findall(r'\w+', text))


def shingles(s):
    w = s.split()
    return set(zip(*(w[i:] for i in range(5)))) if len(w) >= 5 else {tuple(w)}


class TextIndex:
    def __init__(self):
        self.exact = set()
        self.bags = []
        self.inverse = collections.defaultdict(set)

    def contains(self, text):
        n = normal(text, True)
        if n in self.exact:
            return True
        b = shingles(n)
        candidates = set()
        for k in b:
            candidates.update(self.inverse.get(k, ()))
        for i in candidates:
            other = self.bags[i]
            if len(b & other) / len(b | other) >= .8:
                return True
        return False

    def add(self, text):
        n = normal(text, True)
        self.exact.add(n)
        b = shingles(n)
        i = len(self.bags)
        self.bags.append(b)
        for k in b:
            self.inverse[k].add(i)


def annotation_schema(type_text):
    # Parse only the type annotation; never execute it.
    type_text = re.split(r',\s*(?:optional|default)', type_text, maxsplit=1, flags=re.I)[0].strip()
    node = ast.parse(type_text, mode='eval').body
    aliases = {'str': 'string', 'string': 'string', 'int': 'integer', 'integer': 'integer',
               'float': 'number', 'number': 'number', 'bool': 'boolean', 'boolean': 'boolean',
               'dict': 'object', 'Dict': 'object', 'list': 'array', 'List': 'array'}

    def convert(n):
        if isinstance(n, ast.Name) and n.id in aliases:
            s = {'type': aliases[n.id]}
            if s['type'] == 'array':
                s['items'] = {}
            return s
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name):
            name = n.value.id
            if name in ('List', 'list'):
                return {'type': 'array', 'items': convert(n.slice)}
            if name in ('Union', 'Optional'):
                parts = n.slice.elts if isinstance(n.slice, ast.Tuple) else [n.slice]
                schemas = [convert(p) for p in parts]
                if name == 'Optional':
                    schemas.append({'type': 'null'})
                return {'anyOf': schemas}
            if name in ('Tuple', 'tuple') and isinstance(n.slice, ast.Tuple):
                return {'type': 'array', 'prefixItems': [convert(p) for p in n.slice.elts],
                        'minItems': len(n.slice.elts), 'maxItems': len(n.slice.elts)}
        raise ValueError('unsupported_annotation')
    return convert(node)


def normalize_tool(raw):
    if not isinstance(raw.get('name'), str) or not raw['name'].strip():
        raise ValueError('invalid_tool_name')
    if not isinstance(raw.get('description'), str) or len(raw['description'].split()) < 4:
        raise ValueError('uninformative_tool_description')
    props, required = {}, []
    for name, p in raw.get('parameters', {}).items():
        if not isinstance(p, dict) or not isinstance(p.get('type'), str):
            raise ValueError('invalid_parameter_spec')
        s = annotation_schema(p['type'])
        s['description'] = p.get('description', '')
        # xLAM's "default" often contains example values, even for mandatory args.
        # Explicit required wins; otherwise only an optional annotation permits omission.
        is_required = p.get('required', not bool(re.search(r'\boptional\b', p['type'], re.I)))
        if not isinstance(is_required, bool):
            raise ValueError('invalid_required_flag')
        if is_required:
            required.append(name)
        if not is_required and 'default' in p:
            if jsonschema.Draft202012Validator(s).is_valid(p['default']):
                s['default'] = p['default']
        if 'enum' in p:
            s['enum'] = p['enum']
        props[name] = s
    return {'name': raw['name'], 'description': raw['description'],
            'parameters': {'type': 'object', 'properties': props, 'required': required,
                           'additionalProperties': False}}


def validate_record(x):
    q = x['query']
    if not isinstance(q, str) or not q.strip():
        raise ValueError('empty_query')
    if any(t in q for t in ('<|im_start|>', '<|im_end|>', '<tools>', '<tool_call>')):
        raise ValueError('reserved_markup')
    tools = json.loads(x['tools']) if isinstance(x['tools'], str) else x['tools']
    answers = json.loads(x['answers']) if isinstance(x['answers'], str) else x['answers']
    if not isinstance(answers, list) or len(answers) != 1:
        raise ValueError('not_single_call')
    if not isinstance(tools, list) or not 1 <= len(tools) <= 8:
        raise ValueError('candidate_count')
    names = [t['name'] for t in tools]
    if len(set(n.casefold() for n in names)) != len(names):
        raise ValueError('duplicate_tool_name')
    ts = [normalize_tool(t) for t in tools]
    a = answers[0]
    if set(a) != {'name', 'arguments'} or a['name'] not in names or not isinstance(a['arguments'], dict):
        raise ValueError('invalid_reference_call')
    target = next(t for t in ts if t['name'] == a['name'])
    if not jsonschema.Draft202012Validator(target['parameters']).is_valid(a['arguments']):
        raise ValueError('reference_schema_mismatch')
    return {'source_id': str(x['id']), 'query': q, 'tools': ts, 'calls': answers,
            'kind': 'single' if len(ts) == 1 else 'multiple', 'synthetic': False,
            'negative_rule': '', 'donor_ids': []}


def tool_split(name, seed, dev_fraction):
    h = int(hashlib.sha256(f'{seed}:{name.casefold()}'.encode()).hexdigest()[:8], 16)
    return 'dev' if h % 10000 < round(dev_fraction * 10000) else 'train'


def source_domain(row):
    t = next(t for t in row['tools'] if t['name'] == row['calls'][0]['name'])
    description = t['name'].replace('_', ' ') + ' ' + t['description']
    domains = [d for d, pattern in DOMAIN_TERMS.items()
               if re.search(pattern, row['query'], re.I) and re.search(pattern, description, re.I)]
    return domains[0] if len(domains) == 1 else None


def build_negatives(rows, rng, limit):
    donors = {}
    for r in rows:
        for t in r['tools']:
            for d, whitelist in SAFE_DONORS.items():
                if t['name'] in whitelist and re.search(DOMAIN_TERMS[d], t['description'], re.I):
                    donors[(d, t['name'])] = (t, r['source_id'])
    pool = list(rows)
    rng.shuffle(pool)
    output = []
    # At most two different counterfactual candidates per source query.
    for row in pool:
        domain = source_domain(row)
        if domain is None:
            continue
        choices = [(d, t, sid) for (d, _), (t, sid) in sorted(donors.items())
                   if d != domain and not re.search(DOMAIN_TERMS[d], row['query'], re.I)
                   and t['name'] not in {v['name'] for v in row['tools']}]
        rng.shuffle(choices)
        for d, t, sid in choices[:2]:
            output.append({**row, 'tools': [t], 'calls': [], 'kind': 'no_call', 'synthetic': True,
                           'negative_rule': f'easy_cross_domain:{domain}->{d}', 'donor_ids': [sid]})
            if len(output) >= limit:
                return output
    return output


def prompt_messages(row):
    system = TOOLS_HEADER + ''.join('\n' + json.dumps(t) for t in row['tools']) + TOOLS_FOOTER
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': row['query']}]


def make_record(row, split, tokenizer, max_length):
    prompt = prompt_messages(row)
    rendered = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    # Mirrors BFCL QwenFCHandler._format_prompt for initial user/system messages.
    expected = '<|im_start|>system\n' + prompt[0]['content'] + '<|im_end|>\n<|im_start|>user\n' + row['query'] + '<|im_end|>\n<|im_start|>assistant\n'
    if rendered != expected:
        raise ValueError('tokenizer_template_does_not_match_bfcl')
    tokens = len(tokenizer.encode(rendered, add_special_tokens=False))
    if tokens > max_length:
        return None
    identity = dump([row['source_id'], row['kind'], row['tools']])
    uid = hashlib.sha256(identity.encode()).hexdigest()[:20]
    target = {'version': 1, 'action': 'no_call' if row['kind'] == 'no_call' else 'call',
              'calls': row['calls'], 'call_order': 'single',
              'argument_policy': 'strict_reference_with_valid_optional_defaults'}
    return {'data_source': 'xlam_tool_call_v1', 'prompt': prompt, 'ability': 'tool_call',
            'reward_model': {'style': 'rule', 'ground_truth': dump(target)},
            'extra_info': {'index': uid, 'source_id': row['source_id'], 'split': split,
                           'task_type': row['kind'], 'synthetic': row['synthetic'],
                           'negative_rule': row['negative_rule'], 'donor_source_ids': row['donor_ids'],
                           'tools_json': dump(row['tools']), 'prompt_tokens': tokens,
                           'enable_thinking': True, 'builder_version': VERSION}}


def write_jsonl(path, rows):
    with open(path, 'w') as f:
        for r in rows:
            f.write(dump(r) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=(Path(__file__).resolve().parents[1] / "xlam/xlam_function_calling_60k.json"))
    p.add_argument('--model', type=Path, default=Path(os.environ.get("GRPO_BASE_MODEL", "Qwen/Qwen3-1.7B")))
    p.add_argument('--bfcl-data', type=Path, default=(Path(__file__).resolve().parents[1] / "gorilla/berkeley-function-call-leaderboard/bfcl_eval/data"))
    p.add_argument('--output', type=Path, default=(Path(__file__).resolve().parents[1] / "rl_data/xlam_v1"))
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--train-per-positive-kind', type=int, default=2000)
    p.add_argument('--dev-per-positive-kind', type=int, default=200)
    p.add_argument('--train-negatives', type=int, default=1000)
    p.add_argument('--dev-negatives', type=int, default=100)
    p.add_argument('--dev-tool-fraction', type=float, default=.3)
    p.add_argument('--max-prompt-length', type=int, default=4096)
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        p.error('Output must be empty; use a new directory to preserve reproducibility.')
    if not 0 < args.dev_tool_fraction < 1 or min(args.train_per_positive_kind, args.dev_per_positive_kind, args.train_negatives, args.dev_negatives) < 0:
        p.error('Invalid sample counts or split fraction')
    raw = json.loads(args.source.read_text())
    blocked, bfcl_files = TextIndex(), {}
    # Only questions are read for contamination exclusion. Never read possible_answer.
    for f in sorted(args.bfcl_data.glob('BFCL_v4_*.json')):
        if f.name == 'BFCL_v4_format_sensitivity.json':
            continue
        bfcl_files[f.name] = sha_file(f)
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            for turn in obj.get('question', []):
                for message in turn:
                    if message.get('role') == 'user' and isinstance(message.get('content'), str):
                        blocked.add(message['content'])
    if not blocked.exact:
        raise RuntimeError('BFCL exclusion corpus is empty')
    counts, rejects, valid, seen = collections.Counter(), [], [], TextIndex()
    for x in raw:
        try:
            row = validate_record(x)
            if blocked.contains(row['query']):
                raise ValueError('bfcl_question_overlap')
            if seen.contains(row['query']):
                raise ValueError('internal_near_duplicate')
            splits = {tool_split(t['name'], args.seed, args.dev_tool_fraction) for t in row['tools']}
            if len(splits) != 1:
                raise ValueError('cross_split_candidate_tools')
            seen.add(row['query'])
            row['split'] = splits.pop()
            valid.append(row)
        except (ValueError, TypeError, KeyError, SyntaxError) as e:
            reason = str(e) if str(e) in {'empty_query','reserved_markup','not_single_call','candidate_count','duplicate_tool_name','invalid_reference_call','reference_schema_mismatch','unsupported_annotation','invalid_parameter_spec','invalid_required_flag','invalid_tool_name','uninformative_tool_description','bfcl_question_overlap','internal_near_duplicate','cross_split_candidate_tools'} else 'malformed_or_unsupported_record'
            counts[reason] += 1
            rejects.append({'source_id': str(x.get('id')), 'reason': reason})
    print('Validated pools:', dict(collections.Counter((r['split'], r['kind']) for r in valid)), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    outputs, shortfalls = {}, {}
    for split, quota, neg_quota in [('train', args.train_per_positive_kind, args.train_negatives), ('dev', args.dev_per_positive_kind, args.dev_negatives)]:
        rng = random.Random(f'{args.seed}:{split}')
        rows = [r for r in valid if r['split'] == split]
        rng.shuffle(rows)
        selected = []
        for kind in ('single', 'multiple'):
            group = []
            for row in rows:
                if row['kind'] != kind:
                    continue
                rec = make_record(row, split, tokenizer, args.max_prompt_length)
                if rec is None:
                    counts[f'{split}_overlong'] += 1
                    continue
                group.append(rec)
                if len(group) >= quota:
                    break
            if quota == 0:
                group = []
            if len(group) < quota:
                shortfalls[f'{split}_{kind}'] = quota - len(group)
            selected.extend(group)
        negs = []
        if neg_quota:
            for row in build_negatives(rows, rng, neg_quota):
                rec = make_record(row, split, tokenizer, args.max_prompt_length)
                if rec:
                    negs.append(rec)
            if len(negs) < neg_quota:
                shortfalls[f'{split}_no_call'] = neg_quota - len(negs)
        selected.extend(negs)
        rng.shuffle(selected)
        outputs[split] = selected
        print(split, dict(collections.Counter(r['extra_info']['task_type'] for r in selected)), flush=True)
    def tools_in(records):
        return {t['name'].casefold() for r in records for t in json.loads(r['extra_info']['tools_json'])}
    def queries_in(records):
        return {normal(r['prompt'][1]['content'], True) for r in records}
    assert not tools_in(outputs['train']) & tools_in(outputs['dev'])
    assert not queries_in(outputs['train']) & queries_in(outputs['dev'])
    assert not {r['extra_info']['source_id'] for r in outputs['train']} & {r['extra_info']['source_id'] for r in outputs['dev']}
    args.output.mkdir(parents=True, exist_ok=True)
    extra_schema = pa.struct([('index', pa.string()), ('source_id', pa.string()), ('split', pa.string()), ('task_type', pa.string()), ('synthetic', pa.bool_()), ('negative_rule', pa.string()), ('donor_source_ids', pa.list_(pa.string())), ('tools_json', pa.string()), ('prompt_tokens', pa.int64()), ('enable_thinking', pa.bool_()), ('builder_version', pa.string())])
    schema = pa.schema([('data_source', pa.string()), ('prompt', pa.list_(pa.struct([('role', pa.string()), ('content', pa.string())]))), ('ability', pa.string()), ('reward_model', pa.struct([('style', pa.string()), ('ground_truth', pa.string())])), ('extra_info', extra_schema)])
    manifests = []
    for split, rows in outputs.items():
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), args.output / f'{split}.parquet', compression='zstd')
        write_jsonl(args.output / f'{split}.jsonl', rows)
        write_jsonl(args.output / f'{split}_negative_audit.jsonl', [r for r in rows if r['extra_info']['synthetic']])
        for r in rows:
            manifests.append({**r['extra_info'], 'tools_json': None, 'query_sha256': hashlib.sha256(normal(r['prompt'][1]['content']).encode()).hexdigest()})
    write_jsonl(args.output / 'manifest.jsonl', manifests)
    write_jsonl(args.output / 'excluded.jsonl', rejects)
    (args.output / 'prompt_example.txt').write_text(tokenizer.apply_chat_template(outputs['train'][0]['prompt'], tokenize=False, add_generation_prompt=True, enable_thinking=True))
    report = {'builder_version': VERSION, 'arguments': {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
              'source_rows': len(raw), 'source_sha256': sha_file(args.source), 'source_license': 'CC-BY-4.0; cite APIGen (Liu et al., 2024)',
              'script_sha256': sha_file(Path(__file__)), 'tokenizer_config_sha256': sha_file(args.model / 'tokenizer_config.json'),
              'bfcl_question_files_sha256': bfcl_files, 'exclusions': dict(counts), 'shortfalls': shortfalls,
              'validation': {'cross_split_tool_names': 0, 'cross_split_normalized_queries': 0, 'cross_split_source_ids': 0, 'prompt_matches_bfcl_layout': True},
              'splits': {}, 'limitations': [
                  'Text exclusion uses NFKC/lowercase/numeric masking and 5-word shingle Jaccard >= 0.8; not a guarantee against semantic contamination.',
                  'Synthetic no-call labels use conservative cross-domain tool swaps, at most 2 variants per query; not human-verified. These are easy negatives with domain bias, not exhaustive irrelevance coverage.',
                  'Original xLAM labels are inherited, not re-executed or semantically reverified.',
                  'Split isolates case-insensitive tool names, not every semantic tool family.',
                  'Non-optional annotations are treated as required despite example-like default fields; unsupported types and inconsistent references are excluded.',
                  'Single-step data only; no tool execution or multi-turn environment. Default verl reward dispatch does not recognize this data_source; a custom reward function is required.'
              ]}
    for split, rows in outputs.items():
        lengths = sorted(r['extra_info']['prompt_tokens'] for r in rows)
        report['splits'][split] = {'rows': len(rows), 'kinds': dict(collections.Counter(r['extra_info']['task_type'] for r in rows)), 'unique_source_queries': len(queries_in(rows)), 'unique_tool_names': len(tools_in(rows)), 'prompt_tokens': {'min': min(lengths), 'max': max(lengths), 'median': lengths[len(lengths)//2], 'p95': lengths[int(.95*(len(lengths)-1))]}, 'parquet_sha256': sha_file(args.output / f'{split}.parquet')}
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report['splits'], indent=2), flush=True)
    if shortfalls:
        print('Requested quotas not fully met; no samples fabricated:', shortfalls)


if __name__ == '__main__':
    main()
