#!/usr/bin/env python3
"""Prepare, audit and launch a pinned ToolRL recipe using the installed modern verl."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
REV = '8cee13ec0ca72f0461da372a93a6fd8140dbb840'

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def prepare(cfg, tokenizer, output, overlong, invalid_reference):
    import pyarrow as pa
    import pyarrow.parquet as pq
    report = {}
    kwargs = dict(cfg.data.apply_chat_template_kwargs or {})
    for split in ('train', 'test'):
        src = ROOT / 'upstream/dataset/rlla_4k' / f'{split}.parquet'
        table = pq.read_table(src)
        rows = table.to_pylist()
        lengths = [len(tokenizer.apply_chat_template(r['prompt'], add_generation_prompt=True, **kwargs)) for r in rows]
        invalid = {}
        if cfg.custom_reward_function.reward_kwargs.reward_mode == 'structured_v1':
            from structured_reward import parse_output, ParseError
            for i, row in enumerate(rows):
                try:
                    parse_output(row['reward_model']['ground_truth'])
                except ParseError as exc:
                    invalid[i] = str(exc)
            if invalid and invalid_reference == 'error':
                raise ValueError(f'{split}: invalid reference rows: {invalid}; use --invalid-reference drop to explicitly exclude them')
        keep = [i for i, n in enumerate(lengths) if n <= cfg.data.max_prompt_length and i not in invalid]
        excluded = [i for i, n in enumerate(lengths) if n > cfg.data.max_prompt_length]
        if excluded and overlong == 'error':
            raise ValueError(f'{split}: {len(excluded)} prompts exceed {cfg.data.max_prompt_length}; maximum={max(lengths)}. Use --overlong drop or increase --max-prompt-length.')
        if not keep:
            raise ValueError('No samples remain after length filtering')
        dst = output / f'{split}.parquet'
        pq.write_table(table.take(pa.array(keep)), dst)
        report[split] = {'original_rows': len(rows), 'retained_rows': len(keep),
                         'max_original_prompt_tokens': max(lengths),
                         'excluded_indices': sorted(set(excluded) | set(invalid)),
                         'overlong_indices': excluded, 'invalid_reference_rows': invalid,
                         'no_call_retained': sum('<tool_call>' not in rows[i]['reward_model']['ground_truth'] for i in keep),
                         'source_sha256': digest(src), 'prepared_sha256': digest(dst)}
    cfg.data.train_files = str(output / 'train.parquet')
    cfg.data.val_files = str(output / 'test.parquet')
    return report

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['llama', 'qwen3'], default='llama')
    p.add_argument('--model-path', help='Local model override; retain the selected family/template semantics')
    p.add_argument('--gpus', default='0,1', help='Physical CUDA device IDs')
    p.add_argument('--reward-mode', choices=['official', 'structured_v1'], default='structured_v1',
                   help='Versioned reward; official preserves the previous experiment')
    p.add_argument('--kl-mode', choices=['paper', 'upstream'], default='paper')
    p.add_argument('--max-prompt-length', type=int, default=2048)
    p.add_argument('--invalid-reference', choices=['drop', 'error'], default='drop',
                   help='structured_v1: explicitly exclude malformed references or fail preflight')
    p.add_argument('--overlong', choices=['drop', 'error'], default='drop')
    p.add_argument('--smoke', action='store_true', help='Two updates, four prompts per batch; not a reproduction run')
    p.add_argument('--run', action='store_true', help='Start GPU training after CPU checks')
    p.add_argument('--output', type=Path, help='New output directory; existing directories are refused')
    args = p.parse_args()
    gpu_ids = args.gpus.split(',')
    if not gpu_ids or any(not x.isdigit() for x in gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
        p.error('--gpus must contain unique numeric IDs')
    if args.max_prompt_length < 1:
        p.error('--max-prompt-length must be positive')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['TOOLRL_ROOT'] = str(ROOT)
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['HF_HUB_OFFLINE'] = '1'
    from reward import VARIANTS
    if any(os.environ.get(k, '0') != '0' for k in VARIANTS):
        p.error('Unset ToolRL reward variant environment variables before running')
    subprocess.run(['bash', str(ROOT / 'bootstrap.sh')], check=True)
    import verl
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from transformers import AutoTokenizer
    from verl.utils.config import validate_config
    os.environ['TOOLRL_VERL_CONFIG'] = str(Path(verl.__file__).parent / 'trainer/config')
    with initialize_config_dir(config_dir=str(ROOT / 'config'), version_base=None):
        cfg = compose(config_name=args.model)
    if args.model_path:
        cfg.actor_rollout_ref.model.path = str(Path(args.model_path).resolve())
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out = (args.output or ROOT / ('runs' if args.run else 'checks') / f'{args.model}_{stamp}').resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg.trainer.default_local_dir = str(out / 'checkpoints')
    cfg.custom_reward_function.reward_kwargs.reward_mode = args.reward_mode
    cfg.trainer.experiment_name = f'toolrl_{args.model}_{args.reward_mode}_{args.kl_mode}_{stamp}'
    cfg.trainer.n_gpus_per_node = len(gpu_ids)
    cfg.data.max_prompt_length = args.max_prompt_length
    cfg.actor_rollout_ref.rollout.max_model_len = args.max_prompt_length + cfg.data.max_response_length
    cfg.actor_rollout_ref.actor.ppo_max_token_len_per_gpu = max(4096, cfg.actor_rollout_ref.rollout.max_model_len)
    cfg.actor_rollout_ref.rollout.max_num_batched_tokens = max(8192, cfg.actor_rollout_ref.rollout.max_model_len)
    cfg.algorithm.use_kl_in_reward = args.kl_mode == 'upstream'
    cfg.algorithm.kl_ctrl.kl_coef = 0.001 if args.kl_mode == 'upstream' else 0.
    if args.smoke:
        cfg.data.train_batch_size = max(4, len(gpu_ids))
        cfg.actor_rollout_ref.actor.ppo_mini_batch_size = cfg.data.train_batch_size
        # With dynamic batching enabled, micro_batch_size_per_gpu=1 is ignored.
        # Smoke must exercise backward with one sequence at a time on each GPU.
        cfg.actor_rollout_ref.actor.use_dynamic_bsz = False
        cfg.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu = 1
        cfg.actor_rollout_ref.actor.fsdp_config.param_offload = True
        cfg.actor_rollout_ref.actor.fsdp_config.optimizer_offload = True
        cfg.actor_rollout_ref.rollout.gpu_memory_utilization = 0.35
        cfg.trainer.total_training_steps = 2
        cfg.trainer.val_before_train = False
        cfg.trainer.test_freq = -1
        cfg.trainer.save_freq = 1
    tokenizer = AutoTokenizer.from_pretrained(cfg.actor_rollout_ref.model.path, local_files_only=True)
    model_type = json.loads((Path(cfg.actor_rollout_ref.model.path) / 'config.json').read_text())['model_type']
    if model_type != ('qwen3' if args.model == 'qwen3' else 'llama'):
        raise ValueError(f'Model type {model_type} does not match --model {args.model}')
    suffix = tokenizer.apply_chat_template([{'role':'user', 'content':'test'}], tokenize=False,
                                           add_generation_prompt=True, **dict(cfg.data.apply_chat_template_kwargs or {}))
    if args.model == 'qwen3':
        if suffix.endswith('<think>\n'):
            cfg.custom_reward_function.reward_kwargs.restore_think_prefix = True
        elif suffix.endswith('<|im_start|>assistant\n'):
            cfg.custom_reward_function.reward_kwargs.restore_think_prefix = False
        else:
            raise ValueError('Unexpected Qwen3 generation prefix; inspect tokenizer before training')
    data_report = prepare(cfg, tokenizer, out, args.overlong, args.invalid_reference)
    validate_config(cfg, use_reference_policy=args.kl_mode == 'upstream', use_critic=False)
    from validate import validate_rewards
    reward_report = validate_rewards(cfg, tokenizer)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    OmegaConf.save(OmegaConf.create(resolved), out / 'resolved.yaml')
    versions = {name: importlib.metadata.version(name) for name in ['torch','transformers','vllm','ray','pyarrow','verl']}
    verl_revision = subprocess.run(['git', '-C', str(Path(verl.__file__).parent), 'rev-parse', 'HEAD'],
                                   capture_output=True, text=True)
    manifest = {'status': 'cpu_checks_passed', 'upstream_revision': REV,
                'model_path': cfg.actor_rollout_ref.model.path, 'model_family': args.model,
                'reward_mode': args.reward_mode, 'kl_mode': args.kl_mode, 'smoke': args.smoke, 'gpu_ids': gpu_ids,
                'invalid_reference_policy': args.invalid_reference, 'overlong_policy': args.overlong, 'data': data_report, 'reward_validation': reward_report,
                'versions': versions, 'verl_location': verl.__file__,
                'verl_revision': verl_revision.stdout.strip() if verl_revision.returncode == 0 else None,
                'restore_think_prefix': cfg.custom_reward_function.reward_kwargs.restore_think_prefix,
                'chat_template_sha256': hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
                'files_sha256': {str(f.relative_to(ROOT)):digest(f) for f in
                    [ROOT/'reward.py',ROOT/'structured_reward.py',ROOT/'validate.py',ROOT/'test_reward.py',ROOT/'vendor/rlla.py',ROOT/'launch.py',*sorted((ROOT/'config').glob('*.yaml'))]}}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    command = [sys.executable, '-u', '-m', 'verl.trainer.main_ppo', '--config-path', str(out), '--config-name', 'resolved']
    print(json.dumps({'output':str(out), 'data':data_report, 'validation':reward_report}, indent=2))
    print('Training command:', shlex.join(command))
    if not args.run:
        print('CPU checks complete. No GPU training started. Add --run to launch a new run.')
        return
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != len(gpu_ids):
        raise RuntimeError('Selected CUDA GPUs are unavailable; CPU checks passed but training was not started')
    manifest['status'] = 'training'
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    # Preserve live console output and a complete run log. No shell interpolation.
    try:
        with (out/'train.log').open('w') as log:
            child = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     start_new_session=True)
            try:
                for line in child.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                code = child.wait()
            except KeyboardInterrupt:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                raise
        manifest['status'] = 'complete' if code == 0 else 'failed'
        manifest['returncode'] = code
    except BaseException:
        manifest['status'] = 'interrupted_or_failed'
        raise
    finally:
        (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    sys.exit(code)

if __name__ == '__main__':
    main()
