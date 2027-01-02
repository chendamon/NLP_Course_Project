"""CPU-only reward regression and actual verl reward-manager integration checks."""
import json
import numpy as np
import pyarrow.parquet as pq
import torch
from verl import DataProto
from verl.trainer.ppo.reward import get_custom_reward_fn, load_reward_manager

def validate_rewards(cfg, tokenizer):
    score = get_custom_reward_fn(cfg)
    structured = cfg.custom_reward_function.reward_kwargs.get('reward_mode', 'official') == 'structured_v1'
    from test_reward import run_regressions
    regression_report = run_regressions()
    prefix = cfg.custom_reward_function.reward_kwargs.restore_think_prefix
    def response(text):
        return text[len('<think>'):] if prefix and text.startswith('<think>') else text
    def call(name='weather', city='Paris'):
        return '<think></think>\n<tool_call>\n'+json.dumps({'name': name, 'parameters': {'city': city}})+'\n</tool_call>'
    positive = call()
    negative = '<think></think>\n<response>No suitable tool.</response>'
    cases = [(positive,positive,4.), (call(city='Rome'),positive,2.),
             (call(name='wrong'),positive,-2.), ('broken',positive,-3.),
             (negative,negative,4. if structured else 1.), (positive,negative,-2. if structured else 0.)]
    for answer, truth, expected in cases:
        result = score(data_source='rlla', solution_str=response(answer), ground_truth=truth)
        assert result['score'] == expected, (expected,result)
    rows = pq.read_table(cfg.data.train_files).to_pylist() + pq.read_table(cfg.data.val_files).to_pylist()
    correct_count = 0
    format_reference_failures = 0
    for row in rows:
        gt = row['reward_model']['ground_truth']
        if structured:
            from structured_reward import parse_output
            is_call = bool(parse_output(gt).calls)
        else:
            is_call = '<tool_call>' in gt
        if is_call and not structured:
            for line in gt.split('<tool_call>')[1].split('</tool_call>')[0].strip().splitlines():
                obj = json.loads(line)
                assert isinstance(obj['name'],str) and isinstance(obj['parameters'],dict)
        result = score(data_source='rlla', solution_str=response(gt), ground_truth=gt)
        assert result['correctness_score'] == (3. if is_call or structured else 0.), result
        format_reference_failures += result['format_score'] != 1.
        correct_count += 1
    if structured:
        assert format_reference_failures == 0, format_reference_failures
    # Real NaiveRewardManager decoding, response masking, and terminal reward placement.
    manager_positive = positive
    if structured:
        from test_reward import call as structured_call
        manager_positive = structured_call(pretty=True) + '\n<response>I will check.</response>'
    examples = [manager_positive, call(name='wrong'), negative, positive]
    truths = [positive,positive,negative,negative]
    expected = [4.,-2.,4.,-2.] if structured else [4.,-2.,1.,0.]
    prompts = [tokenizer.apply_chat_template([{'role':'user','content':'test'}], add_generation_prompt=True,
               **dict(cfg.data.apply_chat_template_kwargs or {})) for _ in examples]
    responses = [tokenizer.encode(response(x),add_special_tokens=False)+[tokenizer.eos_token_id] for x in examples]
    plen,rlen = max(map(len,prompts)), max(map(len,responses))
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    tokenizer.pad_token_id = pad
    ps = torch.full((4,plen),pad,dtype=torch.long)
    rs = torch.full((4,rlen),pad,dtype=torch.long)
    mask = torch.zeros((4,plen+rlen),dtype=torch.long)
    for i,(pr,re) in enumerate(zip(prompts,responses)):
        ps[i,-len(pr):]=torch.tensor(pr); rs[i,:len(re)]=torch.tensor(re)
        mask[i,plen-len(pr):plen+len(re)]=1
    tensors = {'prompts':ps,'responses':rs,'attention_mask':mask}
    meta = {'reward_model':np.array([{'ground_truth':gt,'style':'rule'} for gt in truths],dtype=object),
            'data_source':np.array(['rlla']*4,dtype=object),
            'extra_info':np.array([{} for _ in range(4)],dtype=object)}
    manager = load_reward_manager(cfg,tokenizer,num_examine=0)
    actual = manager(DataProto.from_dict(tensors=tensors,non_tensors=meta),return_dict=True)
    assert actual['reward_tensor'].sum(-1).tolist()==expected, actual
    for i,re in enumerate(responses):
        assert actual['reward_tensor'][i,len(re)-1].item()==expected[i]
    return {'regressions':regression_report,'synthetic_cases':len(cases),'reference_rows':correct_count,
            'reference_format_failures':int(format_reference_failures),
            'reward_manager_scores':expected,
            'note':'Reference/synthetic outputs only; this is not model accuracy or a GPU training test.'}
