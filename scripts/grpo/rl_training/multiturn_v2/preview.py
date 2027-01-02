"""Build an offline, read-only sample explorer. Reference traces are never training prompts."""

import sys, json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "rl_data/multiturn_v2_src"))
from workflows import workflow
from tasks import show

d = root / "rl_data/tool_multiturn_v2"
report = json.loads((d / "report.json").read_text())
records = []
for split, stat in report["splits"].items():
    traces = {}
    for i in range(stat["multi"]):
        t, steps = workflow(split, i)
        traces[t["id"]] = steps
    for line in (d / split / "tasks.jsonl").open():
        r = json.loads(line)
        if r["kind"] == "multi":
            turns = [
                dict(q=turn["user"], a="\n\n".join(answer), hidden=turn.get("hidden"), state=turn["state"])
                for turn, answer in zip(r["turns"], traces[r["id"]])
            ]
        else:
            turns = [dict(q=r["user"], a=show(r["calls"]) or r["answer"])]
        records.append(
            dict(
                id=r["id"],
                group=r["group_id"],
                stage=split,
                mode=r["mode"],
                skill=r.get("skill", ""),
                turns=turns,
                tools=r["tools"],
                initial=r.get("initial"),
            )
        )
page = """<!doctype html><html lang="zh"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>工具调用训练集 v2</title>
<style>
body{margin:auto;padding:20px;max-width:1150px;background:#f4f6fa;color:#19334a;font:15px/1.55 system-ui}
h1{font-size:25px}h2{font-size:18px}header,section{padding:16px;background:white;border:1px solid #d6dfeb;border-radius:12px;margin:12px 0}
nav{display:flex;flex-wrap:wrap;gap:10px;align-items:center}select,input,button{padding:8px;border:1px solid #bacada;border-radius:7px;background:white;color:#14344c;font:inherit}
button,summary{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#e9f4f2;padding:12px;font:14px/1.55 monospace}summary{color:#196660}
.q{background:#f3f6fa;max-height:290px;overflow:auto}small{color:#546f83}
</style>
<h1>工具调用 · 训练与独立验证样本</h1>
<header>共 4,544 个任务。SFT 展示完整原始任务，训练时按决策拆分。RL 和验证集展示参考路径，模型实际运行时只看到当前请求、工具和已有历史。<p>可按任务或组 ID 搜索。点击「同组对照」查看同一请求在不同条件下的正确行为。</p>
<nav><select id="stage"><option value="sft">SFT · 2440</option><option value="rl">GRPO · 1620</option><option value="dev">验证 · 484</option></select>
<select id="mode"></select><select id="skill"></select><input id="q" placeholder="关键词或 ID"><button id="pair">同组对照</button><button id="reset">重置</button></nav></header>
<nav><button id="back">上一题</button><b id="index"></b><button id="next">下一题</button></nav>
<div id="detail"></div>
<script type="application/json" id="db">DATA_PAYLOAD</script>
<script>
const db=JSON.parse(document.getElementById("db").textContent),$=id=>document.getElementById(id);
let rows=[],cur=0;
for(const field of ['mode','skill']){
 $(field).add(new Option(field==='mode'?'全部任务':'全部语义子类',''));
 for(const k of [...new Set(db.map(x=>x[field]))].filter(Boolean).sort())$(field).add(new Option(k,k))
}
function node(p,t,v,cls=''){let e=document.createElement(t);e.textContent=v;e.className=cls;p.appendChild(e);return e}
function render(){
 const pane=$('detail');pane.replaceChildren();$('index').textContent=(rows.length?cur+1:0)+' / '+rows.length;
 $('pair').disabled=$('next').disabled=$('back').disabled=!rows.length;
 if(!rows.length)return;
 let r=rows[cur],head=node(pane,'section','');
 node(head,'h2',[r.stage,r.mode,r.skill].filter(Boolean).join(' · '));
 node(head,'small','任务 '+r.id+'　组 '+r.group);
 let details=node(head,'details','');node(details,'summary','查看工具定义与初始状态');node(details,'pre',JSON.stringify({tools:r.tools,initial:r.initial},null,2));
 r.turns.forEach((t,i)=>{let el=node(pane,'section','');node(el,'b','第 '+(i+1)+' 轮'+(t.hidden?' · 当前缺少 '+t.hidden:''));node(el,'pre',t.q,'q');node(el,'b','参考回复与调用');node(el,'pre',t.a);
 if(t.state)node(el,'small','期望状态 '+JSON.stringify(t.state))})
}
function filter(){
 let q=$('q').value.toLowerCase().trim();
 rows=db.filter(r=>r.stage===$('stage').value&&['mode','skill'].every(k=>!$(k).value||r[k]===$(k).value)&&(!q||r.id===q||r.group===q||r.turns.some(t=>t.q.toLowerCase().includes(q))));
 cur=0;render()
}
for(let k of ['stage','mode','skill','q'])$(k).oninput=filter;
$('back').onclick=()=>{cur=(cur-1+rows.length)%rows.length;render()};
$('next').onclick=()=>{cur=(cur+1)%rows.length;render()};
function reset(q){$('mode').value=$('skill').value='';$('q').value=q;filter()}
$('pair').onclick=()=>reset(rows[cur].group);$('reset').onclick=()=>reset('');
$('mode').value='parallel';filter()
</script></html>"""
assert len(records) == 4544
(d / "preview.html").write_text(
    page.replace(
        "DATA_PAYLOAD",
        json.dumps(records, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c"),
    )
)
