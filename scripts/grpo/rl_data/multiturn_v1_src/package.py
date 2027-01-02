"""Offline corpus browser, provenance and checksums. No external assets."""
import hashlib
import json
from pathlib import Path
import sys

out=Path(sys.argv[1]);report=json.loads((out/'report.json').read_text())
rows=[]
for split in ['train','dev','test']:
    scenarios={r['id']:r for r in (json.loads(l) for l in (out/'scenarios'/f'{split}.jsonl').open())}
    for line in (out/'sft'/f'{split}_conversations.jsonl').open():
        r=json.loads(line);s=scenarios.get(r['id'])
        rows.append({'id':r['id'],'group_id':r['group_id'],'split':split,'kind':r['kind'],'mode':r['mode'],
                     'domain':s['domain'] if s else 'single-turn retention','messages':r['messages'],'trace':r.get('trace',[]),
                     'environment':{'namespace':s['namespace'],'initial_state':s['initial_state'],'goals':s['goals'],'mode':s['mode']} if s else None})
payload=json.dumps({'stats':report['splits'],'rows':rows},ensure_ascii=False,separators=(',',':')).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
html='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>多轮训练数据 v1</title>
<style>body{font:15px/1.65 system-ui,sans-serif;margin:24px;color:#182334;background:#f5f7fa}h1{font-size:25px}button,input,select{font:inherit;padding:8px;border:1px solid #b7c3d1;border-radius:6px;margin:4px}main{display:grid;grid-template-columns:330px minmax(0,1fr);gap:20px}section,aside{background:white;border:1px solid #dfe5ed;padding:16px;border-radius:10px}#list{max-height:70vh;overflow:auto}#list button{display:block;text-align:left;width:96%;font-size:12px;overflow-wrap:anywhere}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px;max-height:500px;overflow:auto;background:#f4f6f9;padding:12px}details{border-top:1px solid #e4e9ef;padding:8px}summary{cursor:pointer}.note{color:#576477}@media(max-width:800px){main{display:block}}</style>
<h1>多轮训练数据 v1：SFT 轨迹与 RL 环境</h1><p class="note">本文件可离线打开。选择一条样本后可查看完整参考交互、真实工具返回和目标状态。环境目标是评审/奖励用信息，不会作为 RL 模型输入。长返回以 ref 存档，完整内容在 archives/ 对应文件中。</p>
<p id="stats"></p><select id="split"><option value="">全部集合</option><option>train</option><option>dev</option><option>test</option></select><select id="mode"><option value="">全部任务类型</option></select><input id="search" placeholder="搜索 ID、场景组、任务内容" size="40"><button id="pairs">显示当前同组对照</button><p id="count"></p>
<main><aside><button id="prev">上一页</button><button id="next">下一页</button><div id="list"></div></aside><section id="detail">选择样本查看。</section></main>
<script id="data" type="application/json">__DATA__</script><script>
const data=JSON.parse(document.getElementById('data').textContent),rows=data.rows;let selected=null,page=0;
const labels={lookup:'可查询信息：先查再操作',supplied:'信息充分：直接继续',clarify:'缺少偏好：询问后恢复',tool_restore:'缺少工具：补齐后恢复',repair:'冲突反馈：重新读取后修正',long_context:'长上下文：归档检索与状态跟踪'};
const el=(id)=>document.getElementById(id);el('stats').textContent=Object.entries(data.stats).map(([s,v])=>`${s}: ${v.logical_training_items} 个逻辑样本，${v.sft_decision_windows} 个 SFT 决策窗口`).join('；');
for(const m of [...new Set(rows.map(r=>r.mode))]){const o=document.createElement('option');o.value=m;o.textContent=labels[m]||m;el('mode').append(o)}
function block(parent,title,value,open=false){let d=document.createElement('details');d.open=open;let s=document.createElement('summary');s.textContent=title;let p=document.createElement('pre');p.textContent=typeof value==='string'?value:JSON.stringify(value,null,2);d.append(s,p);parent.append(d)}
function show(r){selected=r;let panel=el('detail');panel.replaceChildren();let h=document.createElement('h2');h.textContent=r.id;panel.append(h);let p=document.createElement('p');p.textContent=`${r.split} · ${r.domain} · ${labels[r.mode]||r.mode} · 对照组 ${r.group_id}`;panel.append(p);if(r.environment)block(panel,'RL 环境与验收目标（仅环境侧可见）',r.environment);r.messages.forEach((m,i)=>block(panel,`${i+1}. ${m.role} — ${m.content.slice(0,100)}`,m.content,m.role==='user'&&i<3));block(panel,'执行记录与逐轮验收',r.trace)}
function filter(){const q=el('search').value.toLowerCase();return rows.filter(r=>(!el('split').value||r.split===el('split').value)&&(!el('mode').value||r.mode===el('mode').value)&&(!q||[r.id,r.group_id,r.domain,...r.messages.filter(m=>m.role==='user').map(m=>m.content)].join(' ').toLowerCase().includes(q)))}
function render(){let rs=filter(),pages=Math.max(1,Math.ceil(rs.length/60));page=Math.max(0,Math.min(page,pages-1));el('count').textContent=`匹配 ${rs.length} 条；第 ${page+1}/${pages} 页`;el('list').replaceChildren();for(let r of rs.slice(page*60,(page+1)*60)){let b=document.createElement('button');b.textContent=`${r.split} | ${labels[r.mode]||r.mode}\n${r.id}`;b.onclick=()=>show(r);el('list').append(b)}}
for(let id of ['split','mode','search'])el(id).oninput=()=>{page=0;render()};el('prev').onclick=()=>{page--;render()};el('next').onclick=()=>{page++;render()};el('pairs').onclick=()=>{if(selected){el('search').value=selected.group_id;el('mode').value='';el('split').value='';page=0;render()}};render();show(rows[0]);
</script></html>'''
(out/'preview.html').write_text(html.replace('__DATA__',payload))
paths=[p for p in out.rglob('*') if p.is_file() and p.name!='release_sha256.json']
paths+=list(Path(__file__).parent.glob('*.py'))
paths+=list((out.parents[1]/'rl_training/multiturn_v1').glob('*.yaml'))
(out/'release_sha256.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},indent=2)+'\n')
print('Packaged',len(rows),'logical records; HTML bytes',(out/'preview.html').stat().st_size)
