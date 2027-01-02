"""Stage 2 of Strong-Teacher On-Policy DPO:
Use commercial Qwen API (key via API_KEY_FILE env var) as strong teacher judge
to rank student m4's K=4 on-policy rollouts against the verified reference action and produce
clean (chosen, rejected) preference pairs in opd_m4_without/dpo_pairs.jsonl.
"""
import os
import concurrent.futures
import datetime
import json
import re
import time
import urllib.request
from pathlib import Path

OPD_DIR = Path(os.environ.get('PROJECT_ROOT', '.')) / 'experiments/qwen3-lora-sft/opd_m4_without'
KEY_PATH = Path(os.environ.get('API_KEY_FILE', ''))
BASE_URL = 'https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1'
TEACHER_MODEL = 'qwen3.8-flash'


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')


def strip_think(s: str) -> str:
    s = s.replace('<|im_end|>', '').strip()
    if '</think>' in s:
        return s.split('</think>', 1)[1].strip()
    return s


def extract_user_tail(prompt: str) -> str:
    turns = re.findall(r'<\|im_start\|>(user|assistant|tool)\n(.*?)<\|im_end\|>', prompt, re.S)
    tail = turns[-4:]
    return '\n'.join(f'[{r.upper()}]: {c[:600]}' for r, c in tail)


def judge_one(key: str, item: dict):
    cands = item['candidates']
    cand_block = []
    for idx, c in enumerate(cands):
        act = strip_think(c['text'])[:700]
        t_len = len(c['text'])
        cand_block.append(f"Candidate {idx} (finish={c['finish_reason']}, chars={t_len}):\n{act}")

    sys_msg = (
        "You are an expert function-calling evaluator. Compare candidate assistant outputs for a tool-use turn "
        "against the verified reference action.\n"
        "Criteria (in priority order):\n"
        "1. Exact correctness of tool call decision (call vs refuse/ask), function name(s), and argument names/types/values.\n"
        "2. Completeness (finish=stop, no truncation, no missing required tool calls).\n"
        "3. Conciseness (avoid bloated/repetitive reasoning when correctness is equal).\n"
        "Output ONLY a JSON object: {\"best\": <int>, \"worst\": <int>, \"margin\": <0|1|2>} where "
        "margin=2 means clear correctness difference, margin=1 means mild quality/conciseness difference, margin=0 means tie."
    )
    user_msg = (
        f"Recent conversation context:\n{extract_user_tail(item['prompt'])}\n\n"
        f"Verified reference action:\n{item['ref_action'][:700]}\n\n"
        + '\n\n'.join(cand_block)
    )
    payload = json.dumps({
        'model': TEACHER_MODEL,
        'messages': [
            {'role': 'system', 'content': sys_msg},
            {'role': 'user', 'content': user_msg},
        ],
        'temperature': 0.0,
        'max_tokens': 80,
        'enable_thinking': False,
    }).encode()

    for attempt in range(3):
        try:
            req = urllib.request.Request(
                f'{BASE_URL}/chat/completions',
                data=payload,
                headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {key}'},
            )
            with urllib.request.urlopen(req, timeout=45) as r:
                data = json.loads(r.read())
            txt = data['choices'][0]['message']['content'].strip()
            m = re.search(r'\{[^{}]+\}', txt)
            if not m:
                return None
            obj = json.loads(m.group(0))
            b, w, mg = int(obj['best']), int(obj['worst']), int(obj['margin'])
            if mg < 1 or b == w or not (0 <= b < len(cands)) or not (0 <= w < len(cands)):
                return None
            # Ensure chosen finished cleanly
            if cands[b]['finish_reason'] != 'stop':
                return None
            return dict(
                id=item['id'],
                bucket=item['bucket'],
                kind=item['kind'],
                prompt=item['prompt'],
                chosen=cands[b]['text'],
                rejected=cands[w]['text'],
                margin=mg,
            )
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return None


def main():
    key = KEY_PATH.read_text().strip()
    assert len(key) > 8
    groups = [json.loads(l) for l in (OPD_DIR / 'rollout_groups.jsonl').open() if l.strip()]
    print(now(), f'Judging {len(groups)} on-policy rollout groups via {TEACHER_MODEL}...', flush=True)

    t0 = time.time()
    pairs = []
    m2 = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        futs = [ex.submit(judge_one, key, g) for g in groups]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            if res is not None:
                pairs.append(res)
                if res['margin'] >= 2:
                    m2 += 1
            if i % 200 == 0 or i == len(groups):
                print(now(), f'Judged {i}/{len(groups)} | valid_pairs={len(pairs)} (clear_margin2={m2}) | elapsed={time.time()-t0:.1f}s', flush=True)

    # Prioritize margin==2 first, keep clean multiple of 32
    pairs.sort(key=lambda x: -x['margin'])
    out_path = OPD_DIR / 'dpo_pairs.jsonl'
    with out_path.open('w') as fp:
        for p in pairs:
            fp.write(json.dumps(p, ensure_ascii=False) + '\n')
    summary = dict(time=now(), teacher=TEACHER_MODEL, total_groups=len(groups), total_pairs=len(pairs), margin2_pairs=m2)
    (OPD_DIR / 'judge_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(now(), 'DONE JUDGING:', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
