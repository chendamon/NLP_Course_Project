"""Write dataset card and a self-contained explorer containing every generated record."""
from pathlib import Path
import argparse
import collections
import hashlib
import json
import shutil

HERE=Path(__file__).resolve().parent

def main(folder):
    report=json.loads((folder/'report.json').read_text());rows=[json.loads(l) for l in (folder/'manifest.jsonl').read_text().splitlines()]
    view=[]
    for row in rows:
        view.append({'id':row['index'],'source':row['source'],'source_id':row['source_id'],'split':row['output_split'],
            'query':row['query'],'tools':row['tools'],'calls':row['calls'],'task':row['task_type'],'subtype':row['subtype'],
            'family':row['family'],'tokens':row['prompt_tokens'],'quality':row['quality_tier'],'evidence':row['evidence']})
    payload=json.dumps({'stats':report['splits'],'rows':view},ensure_ascii=False,separators=(',',':')).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    (folder/'preview.html').write_text((HERE/'preview-template.html').read_text().replace('__DATA__',payload))
    card=['# tool_single_v2 — 精简单轮工具调用 RL 数据集','','构建目标：适配当前 BFCL v4 六子集的任务与接口形式；不使用 BFCL 原题、工具定义或答案生成训练内容。尚未进行模型训练或新数据的 BFCL 性能评测。','',
          '## 实际规模','','| 划分 | 总数 | xLAM 保留 | RLLA 保留 | 合成（含旧请求对照） | 单工具调用 | 多候选选一 | 不调用 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for split,s in report['splits'].items():
        card.append(f"| {split} | {s['rows']} | {s['sources'].get('xlam',0)} | {s['sources'].get('rlla',0)} | {s['sources'].get('synthetic',0)} | {s['tasks'].get('single',0)} | {s['tasks'].get('multiple',0)} | {s['tasks'].get('no_call',0)} |")
    card+=['','每条正例只有一次调用。旧多调用、历史总结、普通聊天等样本不拆解、不猜修；旧无调用标签被独立且可审计的合成负例替代。','',
           '## 产物','',
           '- train.parquet / dev.parquet：verl 可读训练、验证文件。',
           '- train.jsonl / dev.jsonl：同一批记录的可读版本。',
           '- preview.html：完整离线样本浏览器，包含全部记录，可按来源、划分、任务和子类型筛选。',
           '- manifest.jsonl：每条来源、原始 ID、工具、标签、清洗等级及合成依据。',
           '- excluded.jsonl：原始记录剔除原因，包括质量/任务过滤、去重、验证隔离和规模配额。',
           '- report.json：来源过滤计数、来源文件与构建代码哈希。',
           '- validation.json：逐条检查及真实 verl CPU 接入测试。',
           '- bfcl_protocol_validation.json：官方 Qwen FC 格式化与解码兼容性检查。',
           '- contamination_audit.json：仅用 BFCL 用户问题做的独立文本污染排除检查。',
           '- data_config.yaml：数据与配套奖励接入片段，未包含完整训练方案。','',
           '## 需要明确的限制','',
           '保留的旧标签经过机械筛选，不是全面人工语义验收。原始数据的过滤数量不能等同于错误标签数量，很多记录只是任务不适配或被保守过滤。合成数据依赖有限模板，不等于同数量独立自然问题。',
           '验证按已有旧数据划分并额外隔离候选工具名/近重复问题；新合成领域和工具名按划分隔离，但不保证所有旧样本语义家族完全不同。验证按来源和子类型报告，避免模板分数掩盖真实来源的失败。',
           '不调用奖励不校验自然语言回复事实质量。分词与参考答案往返通过不是模型能力分数。当前版本不应接旧 structured_v1 奖励；请使用随附接入配置。','',
           '实现、复现命令与来源说明详见 ../rebuild_v2/README.md。']
    (folder/'README.md').write_text('\n'.join(card)+'\n')
    shutil.copy2(HERE/'data_config.yaml',folder/'data_config.yaml')
    fingerprint={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob('*.py'))}
    fingerprint.update({str(folder/name):hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in ['train.parquet','dev.parquet','train.jsonl','dev.jsonl','manifest.jsonl']})
    (folder/'release_sha256.json').write_text(json.dumps(fingerprint,indent=2)+'\n')
    print(json.dumps({'rows':len(view),'preview_bytes':(folder/'preview.html').stat().st_size,'splits':report['splits']},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);main(p.parse_args().dataset)
