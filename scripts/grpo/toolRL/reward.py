"""Modern verl adapter with explicit official and structured_v1 reward modes."""
import contextlib
import importlib.util
import os
from pathlib import Path

_spec = importlib.util.spec_from_file_location('toolrl_official_reward', Path(__file__).parent / 'vendor/rlla.py')
_official = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_official)
VARIANTS = ('WITHLENGTH', 'REFINEDREWARD', 'COARSEREWARD', 'STRICTMATCH',
            'CORRECTMAX1', 'MAX1STEP30MAX3', 'SCHEDULEREWARD',
            'SCHEDULELENGTH', 'INTERMEDIATEREWARD')

def compute_score(data_source, solution_str, ground_truth, extra_info=None,
                  restore_think_prefix=False, reward_mode='official', **kwargs):
    if any(os.environ.get(k, '0') != '0' for k in VARIANTS):
        raise ValueError('This reproduction supports the default reward only; unset reward variant flags.')
    if reward_mode not in ('official', 'structured_v1'):
        raise ValueError(f'Unknown reward mode: {reward_mode}')
    text = solution_str.strip()
    # Restore only when launch.py detected an actual template-prefilled think tag.
    if restore_think_prefix and not text.startswith('<think>'):
        text = '<think>\n' + text
    completions = [[{'content': text}]]
    # Upstream prints entire examples. Suppress this verbose training output.
    with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink):
        if reward_mode == 'structured_v1':
            # Load beside this adapter; verl may import it outside the project cwd.
            spec = importlib.util.spec_from_file_location('toolrl_structured_reward', Path(__file__).parent / 'structured_reward.py')
            import sys
            module = sys.modules.get(spec.name)
            if module is None:
                module = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = module
                spec.loader.exec_module(module)
            return module.score_structured(text, ground_truth, _official.compute_tool_call_reward)
        fmt = _official.customize_format_reward_func(completions, [ground_truth], 0, 1., 0.)[0]
        correct = _official.customize_correctness_reward_tool(completions, [ground_truth], 0, 3., -3.)[0]
    no_call = '<tool_call>' not in ground_truth
    return {'score': fmt + correct, 'format_score': fmt, 'correctness_score': correct,
            'is_no_call': float(no_call),
            'no_call_format_ok': float(no_call and fmt == 1.),
            'call_exact_reward': float(not no_call and correct == 3.)}
