"""Summarize official six-category scores; diagnostics never rewrite predictions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

CATEGORIES = ['simple_python', 'multiple', 'irrelevance', 'live_simple', 'live_multiple', 'live_irrelevance']
REGISTRY = 'Qwen_Qwen3-1.7B-FC'

def read_jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]

def inspect_model(root, label):
    result = {}
    for category in CATEGORIES:
        aggregate = root / label / 'aggregate'
        files = list((aggregate/'score'/REGISTRY).rglob(f'BFCL_v4_{category}_score.json'))
        assert len(files) == 1, (label,category)
        score_rows = read_jsonl(files[0])
        header, failures = score_rows[0], score_rows[1:]
        failed = {r['id'] for r in failures if r.get('valid') is False}
        assert len(failed) == header['total_count'] - header['correct_count']
        result_files = list((aggregate/'result'/REGISTRY).rglob(f'BFCL_v4_{category}_result.json'))
        assert len(result_files) == 1
        rows = read_jsonl(result_files[0])
        ids = {r['id'] for r in rows}
        assert len(rows) == len(ids) == header['total_count']
        assert failed <= ids
        counts = Counter()
        for row in rows:
            raw = row['result']
            if not isinstance(raw,str):
                counts['non_string_result'] += 1
                continue
            # Match the installed official Qwen handler, including its newline rules.
            blocks = re.findall(r'<tool_call>\n(.*?)\n</tool_call>', raw, re.DOTALL)
            parsed = []
            bad_json = False
            for block in blocks:
                try:
                    parsed.append(json.loads(block))
                except (ValueError,TypeError):
                    bad_json = True
            counts['outputs_with_tool_call_tag'] += '<tool_call>' in raw
            counts['outputs_with_unbalanced_tool_tags'] += raw.count('<tool_call>') != raw.count('</tool_call>')
            counts['outputs_with_matching_blocks'] += bool(blocks)
            counts['outputs_with_invalid_block_json'] += bad_json
            counts['outputs_with_parameters_key'] += any(isinstance(c,dict) and 'parameters' in c for c in parsed)
            counts['outputs_with_arguments_key'] += any(isinstance(c,dict) and 'arguments' in c for c in parsed)
            counts['outputs_with_parameters_but_no_arguments'] += any(isinstance(c,dict) and 'parameters' in c and 'arguments' not in c for c in parsed)
            counts['outputs_without_tool_call_tag'] += '<tool_call>' not in raw
        result[category] = {**header, 'error_types':dict(Counter(r.get('error_type','unspecified') for r in failures)),
                            'protocol_diagnostics':dict(counts), 'failed_ids':sorted(failed), 'ids':sorted(ids)}
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    args=p.parse_args()
    root=args.run_dir.resolve()
    assert json.loads((root/'status.json').read_text())['status']=='complete'
    models={label:inspect_model(root,label) for label in ['base','rl']}
    summary={'scope':'Six BFCL V4 categories; official Qwen FC handler unchanged; not the full leaderboard score.',
             'models':models, 'totals':{}, 'paired_changes':{}}
    for label,rows in models.items():
        correct=sum(x['correct_count'] for x in rows.values())
        total=sum(x['total_count'] for x in rows.values())
        summary['totals'][label]={'correct':correct,'total':total,'accuracy_pct':100*correct/total}
    for category in CATEGORIES:
        b,r=models['base'][category],models['rl'][category]
        assert b['ids']==r['ids']
        bf,rf=set(b['failed_ids']),set(r['failed_ids'])
        summary['paired_changes'][category]={'base_wrong_rl_correct':len(bf-rf),'base_correct_rl_wrong':len(rf-bf),
                                             'both_wrong':len(bf&rf)}
    (root/'analysis.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    lines=['# ToolRL step105: BFCL V4 六类评测','',summary['scope'],'',
           '| 类别 | 样本数 | 基座 | ToolRL step105 | 差值（百分点） |',
           '|---|---:|---:|---:|---:|']
    for category in CATEGORIES:
        b,r=models['base'][category],models['rl'][category]
        lines.append(f"| {category} | {b['total_count']} | {100*b['accuracy']:.2f}% | {100*r['accuracy']:.2f}% | {100*(r['accuracy']-b['accuracy']):+.2f} |")
    b,r=summary['totals']['base'],summary['totals']['rl']
    lines.append(f"| **样本加权合计** | **{b['total']}** | **{b['accuracy_pct']:.2f}%** | **{r['accuracy_pct']:.2f}%** | **{r['accuracy_pct']-b['accuracy_pct']:+.2f}** |")
    lines.extend(['','解析诊断、官方失败类型和逐题变化见 `analysis.json`。诊断未改写输出或重算官方判分。',
                  '本结果衡量相同 FC 接口下的端到端性能，包含输出协议适配能力；不等于排除格式因素后的工具语义准确率。'])
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    print('Paired changes:',json.dumps(summary['paired_changes']))

if __name__=='__main__':
    main()
