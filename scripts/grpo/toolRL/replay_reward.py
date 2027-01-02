"""Rescore existing validation log excerpts; never generate model outputs or train."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from reward import compute_score
from structured_reward import parse_output, ParseError

def replay(path):
    raw = path.read_text()
    text = re.sub(r'\x1b\[[0-9;]*m', '', raw)
    text = re.sub(r'^\(TaskRunner pid=\d+\) ?', '', text, flags=re.M)
    samples = re.findall(r'^\[response\] ?(.*?)^\[ground_truth\] ?(.*?)^\[score\]', text, re.M | re.S)
    if not samples:
        raise ValueError('No saved validation excerpts found')
    results = []
    failures = Counter()
    for i, (response, truth) in enumerate(samples):
        response, truth = response.strip(), truth.strip()
        try:
            parse_output(response)
        except ParseError as exc:
            failures[str(exc)] += 1
        scores = {mode:compute_score('rlla',response,truth,reward_mode=mode)
                  for mode in ['official','structured_v1']}
        results.append({'sample_index':i,'response_sha256':hashlib.sha256(response.encode()).hexdigest(),
                        'scores':scores})
    return {'source':str(path.resolve()),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'saved_excerpts':len(results),'parse_failures':dict(failures),
            'format_passes':{mode:sum(x['scores'][mode]['format_score']==1 for x in results)
                             for mode in ['official','structured_v1']},
            'note':'Saved excerpts may repeat the same prompt across checkpoints; not a full validation set or a new experiment.',
            'samples':results}

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('log',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    report=replay(args.log)
    with args.output.open('x') as f:
        json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k!='samples'},indent=2))
