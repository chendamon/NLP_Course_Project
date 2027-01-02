"""Write an offline all-record browser and release checksums."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
OUT=ROOT/'rl_data/tool_single_v3'
report=json.loads((OUT/'report.json').read_text())
rows=[json.loads(s) for s in (OUT/'manifest.jsonl').read_text().splitlines()]
view=[{'id':r['index'],'source':r['source'],'source_id':r['source_id'],'split':r['output_split'],
       'query':r['query'],'tools':r['tools'],'calls':r['calls'],'task':r['task_type'],'subtype':r['subtype'],
       'family':r['family'],'tokens':r['prompt_tokens'],'quality':r['quality_tier'],'evidence':r['evidence']} for r in rows]
names={'semantic_enum_alias':'新增：语义别名映射到枚举','semantic_unit_conversion':'新增：分钟/KiB 单位换算',
       'semantic_date_resolution':'新增：依据明确日期解析相对时间','semantic_boolean_semantics':'新增：自然语言条件转布尔参数',
       'semantic_nested_list':'新增：去重、有序列表及嵌套条件','semantic_optional_semantics':'新增：根据意图填写可选参数',
       'paired_callable_missing_required':'新增对照：补齐缺少的标识',
       'paired_callable_unsupported_detail':'新增对照：工具支持所需格式',
       'paired_callable_operation_mismatch':'新增对照：提供能执行删除的工具',
       'paired_callable_no_tools':'新增对照：提供匹配的可用工具'}
template=(ROOT/'rl_data/rebuild_v2/preview-template.html').read_text().replace('tool_single_v2','tool_single_v3')
template=template.replace(" const el=(tag,text)=>",' Object.assign(names,'+json.dumps(names,ensure_ascii=False)+');\n const el=(tag,text)=>')
template=template.replace('每条记录', '每条记录')
template=template.replace('<h2>数据组成</h2>','<h2>数据组成</h2><p>在 v2 上新增 180 条语义转换正例、180 条可调用对照；训练集共 3000 条。验证新增 60 条，共 466 条。新增类型可在“具体类型”筛选器中查看；对照的 parent_index 可复制到检索框定位原不调用样本。</p>')
payload=json.dumps({'stats':report['splits'],'rows':view},ensure_ascii=False,separators=(',',':')).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
(OUT/'preview.html').write_text(template.replace('__DATA__',payload))
files=[*HERE.glob('*.py'),*OUT.glob('*.parquet'),*OUT.glob('*.jsonl'),OUT/'README.md',OUT/'preview.html',
       ROOT/'rl_training/single_v3/launch.py',ROOT/'rl_training/single_v3/config/train.yaml']
(OUT/'release_sha256.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2)+'\n')
print('Packaged',len(rows),'records')
