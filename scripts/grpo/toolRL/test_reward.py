"""CPU regressions for protocol ambiguity, malformed calls and reward separation."""
import json
from reward import compute_score

THINK = '<think></think>'
OBJ = {'name': 'weather', 'parameters': {'city': 'Paris'}}
def call(obj=OBJ, pretty=False):
    return THINK + '\n<tool_call>\n' + json.dumps(obj, indent=2 if pretty else None) + '\n</tool_call>'
NO_CALL = THINK + '\n<response>No suitable tool.</response>'

def run_regressions():
    gt = call()
    extra = gt + '\n<response>I will check.</response>'
    cases = [
        ('exact', gt, gt, 1., 3.),
        ('blank_lines', gt.replace('</think>\n', '</think>\n\n  '), gt, 1., 3.),
        ('pretty_json', call(pretty=True), gt, 1., 3.),
        ('reordered_keys', call({'parameters': {'city': 'Paris'}, 'name': 'weather'}), gt, 1., 3.),
        ('extra_response', extra, gt, 1., 3.),
        ('omit_reference_response', gt, extra, 1., 3.),
        ('wrong_city', call({'name': 'weather', 'parameters': {'city': 'Rome'}}), gt, 1., 1.),
        ('wrong_tool', call({'name': 'other', 'parameters': {'city': 'Paris'}}), gt, 1., -3.),
        ('correct_no_call', NO_CALL, NO_CALL, 1., 3.),
        ('unnecessary_call', gt, NO_CALL, 1., -3.),
        ('missing_call', NO_CALL, gt, 1., -3.),
        ('empty', '', NO_CALL, 0., -3.),
        ('think_only', THINK, NO_CALL, 0., -3.),
        ('empty_response', THINK+'<response> </response>', NO_CALL, 0., -3.),
        ('missing_close', gt.replace('</tool_call>', ''), gt, 0., -3.),
        ('trailing_text', gt+'garbage', gt, 0., -3.),
        ('response_before_call', NO_CALL + gt[len(THINK):], gt, 0., -3.),
        ('duplicate_response', NO_CALL+'<response>x</response>', NO_CALL, 0., -3.),
        ('duplicate_think', THINK+gt, gt, 0., -3.),
        ('empty_call', THINK+'<tool_call> </tool_call>', NO_CALL, 0., -3.),
        ('nested_tag', THINK+'<response><tool_call></tool_call></response>', NO_CALL, 0., -3.),
        ('arguments_alias_rejected', call({'name':'weather','arguments':{'city':'Paris'}}), gt, 0., -3.),
        ('wrong_parameter_type', call({'name':'weather','parameters':[]}), gt, 0., -3.),
        ('missing_name', call({'parameters':{}}), gt, 0., -3.),
        ('extra_key', call(dict(OBJ, extra=True)), gt, 0., -3.),
    ]
    for label, payload in [('invalid_json','{'), ('duplicate_key','{"name":"x","name":"weather","parameters":{}}'),
                           ('nan','{"name":"weather","parameters":{"x":NaN}}'),
                           ('overflow','{"name":"weather","parameters":{"x":1e999}}'),
                           ('array',json.dumps([OBJ])), ('adjacent_objects',json.dumps(OBJ)*2)]:
        cases.append((label, THINK+'<tool_call>'+payload+'</tool_call>', gt, 0., -3.))
    obj2 = {'name':'clock','parameters':{}}
    multi = THINK+'<tool_call>'+json.dumps(OBJ)+'\n'+json.dumps(obj2)+'</tool_call>'
    split = gt+'\n<tool_call>'+json.dumps(obj2,indent=2)+'</tool_call>'
    cases.append(('multiple_blocks', split, multi, 1., 3.))
    results = []
    for label, text, truth, fmt, correctness in cases:
        result = compute_score('rlla', text, truth, reward_mode='structured_v1')
        assert (result['format_score'],result['correctness_score']) == (fmt,correctness), (label,result)
        assert result['score'] == fmt + correctness, (label,result)
        assert -3. <= result['score'] <= 4., (label,result)
        results.append({'case':label,'format':fmt,'correctness':correctness,'score':result['score']})
    malformed_no_call_checks = 0
    for label, text, truth, fmt, correctness in cases:
        if fmt == 0.:
            result = compute_score('rlla', text, NO_CALL, reward_mode='structured_v1')
            assert result['score'] == -3. and result['no_call_decision_ok'] == 0., (label,result)
            malformed_no_call_checks += 1
    restored = compute_score('rlla', gt[len('<think>'):], gt,
                             restore_think_prefix=True, reward_mode='structured_v1')
    assert restored['score'] == 4.
    assert compute_score('rlla', gt[len('<think>'):], gt, reward_mode='structured_v1')['score'] == -3.
    try:
        compute_score('rlla', gt, 'bad reference', reward_mode='structured_v1')
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid reference must fail preflight')
    # Preserve the original baseline, including the known pretty-JSON disagreement.
    official = [(gt,gt,4.), (NO_CALL,NO_CALL,1.), (gt,NO_CALL,0.),
                (call(pretty=True),gt,-2.), (extra,gt,3.)]
    for text, truth, score in official:
        assert compute_score('rlla',text,truth,reward_mode='official')['score'] == score
    return {'structured_cases':len(cases),'official_cases':len(official),
            'malformed_no_call_checks':malformed_no_call_checks, 'prefix_and_invalid_reference_checks':3,'cases':results}

if __name__ == '__main__':
    print(json.dumps(run_regressions(), indent=2))
