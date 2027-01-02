"""Audit complete four-group runs, retaining official errors and paired outcomes."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import mean
from catalog import GROUPS, SELECTED_CATEGORIES
from run_compare import coverage, REPO


def main():
    p = argparse.ArgumentParser()
    p.add_argument('output', type=Path)
    p.add_argument('--base-name',default='原始模型')
    p.add_argument('--rl-name',default='v3 step60')
    a = p.parse_args()
    out = a.output.resolve()
    assert json.loads((out/'status.json').read_text())['status'] == 'complete'
    jobs = json.loads((out/'catalog.json').read_text())
    models = {}
    examples = []
    for label in ['base', 'rl']:
        cats = {}
        for job in jobs:
            c = job['category']
            audit = coverage(out/label/'jobs'/c, job)
            assert audit['complete'], (label,c,audit)
            paths = list((out/label/'aggregate/score').rglob(f'BFCL_v4_{c}_score.json'))
            assert len(paths) == 1, paths
            records = [json.loads(s) for s in paths[0].read_text().splitlines() if s.strip()]
            header, failures = records[0], records[1:]
            assert header['total_count'] == job['scored_entries']
            failed = {r['id'] for r in failures}
            assert len(failed) == len(failures) == header['total_count'] - header['correct_count']
            assert failed <= set(job['scored_ids'])
            errors = Counter()
            failure_turns = Counter()
            empty_turn_outputs = Counter()
            for r in failures:
                err = r.get('error', {})
                kind = r.get('error_type') or (err.get('error_type') if isinstance(err,dict) else None) or 'unspecified'
                errors[kind] += 1
                if isinstance(err, dict):
                    match = re.search(r'\bturn (\d+)\b', str(err.get('error_message', '')))
                    execution = err.get('execution_result') or err.get('details', {}).get('execution_result')
                    if match:
                        failure_turns[str(int(match.group(1)) + 1)] += 1
                        if kind == 'multi_turn:empty_turn_model_response':
                            raw_turn = r['model_result_raw'][int(match.group(1))]
                            empty_turn_outputs['with_tool_call_tag' if '<tool_call>' in str(raw_turn) else 'without_tool_call_tag'] += 1
                    elif isinstance(execution, list) and execution:
                        failure_turns[str(len(execution))] += 1
                    else:
                        failure_turns['unknown'] += 1
                if c.startswith('multi_turn_') and errors[kind] <= 3:
                    examples.append({'model':label,'category':c,'error_type':kind,**r})
            trajectory = {}
            inference_errors = []
            if c.startswith('multi_turn_'):
                result_paths = list((out/label/'jobs'/c/'result').rglob('*_result.json'))
                results = [json.loads(line) for path in result_paths for line in path.read_text().splitlines() if line.strip()]
                inference_errors = [{'id':row['id'], 'result':row.get('result'), 'traceback':row.get('traceback')}
                                    for row in results if 'traceback' in row or str(row.get('result','')).startswith('Error during inference:')]
                steps = [sum(len(turn) for turn in row['result']) for row in results if isinstance(row.get('result'),list)]
                trajectory = {'mean_generation_steps_per_task':mean(steps) if steps else None,
                              'max_generation_steps_per_task':max(steps) if steps else None,
                              'first_reported_failure_turn_1based':dict(failure_turns),
                              'empty_turn_outputs':dict(empty_turn_outputs)}
            cats[c] = {**header, 'failed_ids':sorted(failed), 'errors':dict(errors), 'coverage':audit, 'trajectory':trajectory, 'inference_errors':inference_errors}
        acc = lambda c: cats[c]['accuracy'] * 100
        pooled = lambda cs: 100*sum(cats[c]['correct_count'] for c in cs)/sum(cats[c]['total_count'] for c in cs)
        groups = {
            'Non-live':mean([mean(acc(c) for c in ['simple_python','simple_java','simple_javascript']),acc('multiple'),acc('parallel'),acc('parallel_multiple')]),
            'Live':pooled(GROUPS['Live']),
            'Multi-turn':mean(acc(c) for c in GROUPS['Multi-turn']),
            'Irrelevance Detection':mean(acc(c) for c in GROUPS['Irrelevance Detection']),
            '原六子集（样本加权）':pooled(SELECTED_CATEGORIES),
            '原六子集调用类（样本加权）':pooled([c for c in SELECTED_CATEGORIES if 'irrelevance' not in c]),
            '原六子集不调用类（样本加权）':pooled([c for c in SELECTED_CATEGORIES if 'irrelevance' in c]),
        }
        models[label] = {'categories':cats,'groups_pct':groups}
    paired = {}
    for job in jobs:
        c=job['category']; b=set(models['base']['categories'][c]['failed_ids']); r=set(models['rl']['categories'][c]['failed_ids'])
        paired[c]={'base_wrong_v3_correct':len(b-r),'base_correct_v3_wrong':len(r-b)}
    if a.base_name!='原始模型' or a.rl_name!='v3 step60':
        paired={c:{'base_wrong_rl_correct':v['base_wrong_v3_correct'],'base_correct_rl_wrong':v['base_correct_v3_wrong']} for c,v in paired.items()}
    provenance = {'plan':json.loads((out/'plan.json').read_text()),
        'bfcl_code_sha256':{str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ['bfcl_eval/model_handler','bfcl_eval/eval_checker','bfcl_eval/constants'] for p in (REPO/folder).rglob('*.py')},
        'data_sha256':{str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (REPO/'bfcl_eval/data').rglob('*.json')}}
    (out/'provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
    (out/'analysis.json').write_text(json.dumps({'models':models,'paired':paired},ensure_ascii=False,indent=2)+'\n')
    (out/'multi_turn_failure_examples.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2)+'\n')
    lines=['# BFCL v4 四分组基线：原始模型 vs single_v3 step60','',
           '| 分组 | 原始模型 | v3 step60 | 差值（百分点） |','|---|---:|---:|---:|']
    rows=[]
    for g,b in models['base']['groups_pct'].items():
        r=models['rl']['groups_pct'][g]
        lines.append(f'| {g} | {b:.2f}% | {r:.2f}% | {r-b:+.2f} |')
        rows.append({'group':g,'base_pct':b,'v3_pct':r,'delta_pp':r-b})
    if a.base_name!='原始模型' or a.rl_name!='v3 step60':
        rows=[{'group':r['group'],'base_pct':r['base_pct'],'rl_pct':r['v3_pct'],'delta_pp':r['delta_pp']} for r in rows]
    with (out/'group_comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    lines += ['', 'Non-live：先对三种语言的 Simple 取平均，再与 Multiple、Parallel、Parallel Multiple 等权平均；Live：样本加权；Multi-turn：四子集等权；Irrelevance Detection：两个子集等权。',
              '原六子集保留历史样本加权口径。没有评测 Agentic，不报告官方完整 Overall。',
              '两个模型均重新生成全部4425个任务，固定官方 FC handler 和生成参数；多轮使用官方执行环境与判分器。', '',
              '| 子集 | 样本数 | 原始模型 | v3 step60 | 差值（百分点） |','|---|---:|---:|---:|---:|']
    for j in jobs:
        c=j['category']; b=models['base']['categories'][c]['accuracy']*100;r=models['rl']['categories'][c]['accuracy']*100
        lines.append(f'| {c} | {j["scored_entries"]} | {b:.2f}% | {r:.2f}% | {r-b:+.2f} |')
    lines += ['', '## 多轮失败诊断', '', '以下为官方判分器首先报告的错误；不代表每个任务只存在这一种问题，也不能单凭错误名断言训练原因。', '', '| 模型 | 子集 | 官方错误类型 | 数量 |','|---|---|---|---:|']
    for label,m in models.items():
        for c in GROUPS['Multi-turn']:
            for e,n in sorted(m['categories'][c]['errors'].items(),key=lambda kv:-kv[1]):
                lines.append(f'| {label} | {c} | {e} | {n} |')
    lines += ['', '每个模型/多轮子集/错误类型保留最多3条原始失败样本，见 multi_turn_failure_examples.json。完整错误、模型轨迹和输入日志位于各模型 aggregate/score 与 jobs 目录。',
              '样本ID完整性、重复ID、官方判分数量和失败记录数量已逐子集核验。推理异常数量保留在 analysis.json 的 coverage 字段中。']
    for label,m in models.items():
        exceptions = Counter()
        for c in GROUPS['Multi-turn']:
            for e in m['categories'][c]['inference_errors']:
                if 'maximum context length' in str(e['result']):
                    kind = 'context_window_exceeded'
                elif 'KeyError' in str(e.get('traceback')):
                    kind = 'handler_missing_call_field'
                else:
                    kind = 'other_inference_error'
                exceptions[kind] += 1
        lines.append(f'\n{label} 多轮推理异常：'+json.dumps(dict(exceptions),ensure_ascii=False)+'。这些记录保留在分母并按官方判分计入，不删除、不修补模型输出。')
    lines.append('\n本次服务沿用模型配置的40960-token上下文上限。超过上下文上限的失败应与执行逻辑错误分开解读；扩展上下文或压缩历史属于另一组配置实验，不能直接混入本次同设置基线。')
    report='\n'.join(lines)+'\n'
    if json.loads((out/'plan.json').read_text()).get('identical_models_reused'):
        report=report.replace('两个模型均重新生成全部4425个任务','最优与最终 checkpoint 相同：仅生成4425个任务，两个标签共享结果')
    if a.base_name!='原始模型' or a.rl_name!='v3 step60':
        report=report.replace('原始模型',a.base_name).replace('single_v3 step60',a.rl_name).replace('v3 step60',a.rl_name)
    (out/'report.md').write_text(report)
    print(json.dumps({k:v['groups_pct'] for k,v in models.items()},ensure_ascii=False,indent=2))


if __name__ == '__main__': main()
