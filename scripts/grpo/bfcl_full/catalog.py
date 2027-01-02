"""Read the installed BFCL task expansion, without loading model weights."""
import json
import argparse
from bfcl_eval.utils import load_dataset_entry

SELECTED_CATEGORIES = [
    'simple_python', 'multiple', 'irrelevance',
    'live_simple', 'live_multiple', 'live_irrelevance',
]

GROUPS = {
    'Non-live': ['simple_python', 'simple_java', 'simple_javascript', 'multiple', 'parallel', 'parallel_multiple'],
    'Live': ['live_simple', 'live_multiple', 'live_parallel', 'live_parallel_multiple'],
    'Multi-turn': ['multi_turn_base', 'multi_turn_miss_func', 'multi_turn_miss_param', 'multi_turn_long_context'],
    'Irrelevance Detection': ['irrelevance', 'live_irrelevance'],
}

def catalog(scope='six'):
    rows = []
    categories = SELECTED_CATEGORIES if scope == 'six' else [c for cats in GROUPS.values() for c in cats]
    for category in categories:
        entries = load_dataset_entry(category)
        scored = load_dataset_entry(category, include_prereq=False)
        turns = sum(len(e['question']) for e in entries)
        rows.append({'category': category, 'ids': sorted(e['id'] for e in entries),
                     'scored_ids': sorted(e['id'] for e in scored), 'entries': len(entries),
                     'scored_entries': len(scored), 'user_turns': turns,
                     'weight': turns,
                     'registry': 'Qwen/Qwen3-1.7B-FC'})
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--scope', choices=['six', 'four-groups'], default='six')
    print(json.dumps(catalog(p.parse_args().scope)))
