#!/usr/bin/env python3
"""Launch tool_single_v3 GRPO; default is CPU preflight only."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', default='0,1', help='Comma-separated physical GPU IDs')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--steps', type=int, default=60, help='Optional maximum optimizer updates')
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--model-path', default=os.environ.get("GRPO_BASE_MODEL", "Qwen/Qwen3-1.7B"))
    parser.add_argument('--smoke', action='store_true', help='Two updates with a small batch')
    parser.add_argument('--run', action='store_true', help='Start training after preflight')
    parser.add_argument('--output', type=Path, help='New directory; existing directories are refused')
    args = parser.parse_args()
    gpu_ids = args.gpus.split(',')
    if any(not x.isdigit() for x in gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
        parser.error('--gpus must be unique numeric IDs')
    if args.epochs < 1 or args.batch_size < 1 or (args.steps is not None and args.steps < 1):
        parser.error('Epochs, batch size and steps must be positive')
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpus, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                      HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    import verl
    import pyarrow.parquet as pq
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from transformers import AutoTokenizer
    from verl.utils.config import validate_config
    from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn

    os.environ['SINGLE_V3_VERL_CONFIG'] = str(Path(verl.__file__).parent / 'trainer/config')
    os.environ["GRPO_ROOT"] = str(HERE.parents[1])
    with initialize_config_dir(config_dir=str(HERE / 'config'), version_base=None):
        cfg = compose(config_name='train')
    cfg.actor_rollout_ref.model.path = str(Path(args.model_path).resolve())
    cfg.trainer.n_gpus_per_node = len(gpu_ids)
    cfg.trainer.total_epochs = args.epochs
    cfg.trainer.total_training_steps = args.steps
    cfg.data.train_batch_size = args.batch_size
    if args.smoke:
        cfg.data.train_batch_size = max(4, len(gpu_ids))
        cfg.actor_rollout_ref.actor.ppo_mini_batch_size = cfg.data.train_batch_size
        cfg.actor_rollout_ref.actor.use_dynamic_bsz = False
        cfg.actor_rollout_ref.actor.fsdp_config.param_offload = True
        cfg.actor_rollout_ref.actor.fsdp_config.optimizer_offload = True
        cfg.actor_rollout_ref.rollout.gpu_memory_utilization = 0.35
        cfg.trainer.total_epochs = 1
        cfg.trainer.total_training_steps = 2
        cfg.trainer.val_before_train = False
        cfg.trainer.test_freq = -1
        cfg.trainer.save_freq = 1
    validate_config(cfg, use_reference_policy=True, use_critic=False)
    model = Path(cfg.actor_rollout_ref.model.path)
    if json.loads((model / 'config.json').read_text())['model_type'] != 'qwen3':
        raise ValueError('This recipe requires a Qwen3 model/template')
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    prefix = tokenizer.apply_chat_template([{'role': 'user', 'content': 'test'}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True)
    if not prefix.endswith('<|im_start|>assistant\n'):
        raise ValueError('Unexpected generation prefix; this reward expects the complete generated think block')
    reward_path = Path(cfg.custom_reward_function.path)
    spec = importlib.util.spec_from_file_location('single_v3_reward', reward_path)
    reward = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reward)
    report = {}
    for split, path in [('train', cfg.data.train_files), ('dev', cfg.data.val_files)]:
        rows = pq.read_table(path).to_pylist()
        if not rows:
            raise ValueError(f'Empty {split} dataset')
        lengths = []
        for row in rows:
            if row['data_source'] != 'tool_single_v3':
                raise ValueError('Wrong dataset/reward pairing')
            target = json.loads(row['reward_model']['ground_truth'])
            response = ('<tool_call>\n' + json.dumps(target['calls'][0]) + '\n</tool_call>'
                        if target['action'] == 'call' else 'No supported action is available.')
            kwargs = dict(data_source=row['data_source'], ground_truth=row['reward_model']['ground_truth'],
                          extra_info=row['extra_info'], reward_mode='partial_v1')
            if reward.compute_score(solution_str=response, **kwargs)['score'] != 1:
                raise ValueError(f'Invalid reference: {row["extra_info"]["index"]}')
            if reward.compute_score(solution_str='', **kwargs)['score'] != 0:
                raise ValueError('Empty response must receive zero reward')
            lengths.append(len(tokenizer.apply_chat_template(row['prompt'], add_generation_prompt=True,
                                                             enable_thinking=True)))
        if max(lengths) > cfg.data.max_prompt_length:
            raise ValueError(f'{split} prompt exceeds configured length; no truncation or dropping allowed')
        dataset = RLHFDataset(path, tokenizer=tokenizer, config=cfg.data)
        collate_fn([dataset[0], dataset[len(dataset)-1]])
        report[split] = dict(rows=len(rows), max_prompt_tokens=max(lengths), sha256=digest(path))
    updates_per_epoch = report['train']['rows'] // cfg.data.train_batch_size
    if updates_per_epoch < 1:
        raise ValueError('Training batch is larger than the dataset')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out = (args.output or HERE / ('runs' if args.run else 'checks') / stamp).resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg.trainer.default_local_dir = str(out / 'checkpoints')
    cfg.trainer.experiment_name = f'qwen3_single_v3_{"smoke" if args.smoke else "grpo"}_{stamp}'
    OmegaConf.save(OmegaConf.create(OmegaConf.to_container(cfg, resolve=True)), out / 'resolved.yaml')
    budget = updates_per_epoch * cfg.trainer.total_epochs
    if cfg.trainer.total_training_steps is not None:
        budget = min(budget, cfg.trainer.total_training_steps)
    manifest = dict(status='cpu_checks_passed', data=report, gpu_ids=gpu_ids, smoke=args.smoke,
                    updates_per_epoch=updates_per_epoch, planned_updates=budget,
                    dropped_tail_per_epoch=report['train']['rows'] % cfg.data.train_batch_size,
                    reward_sha256=digest(reward_path), launcher_sha256=digest(__file__),
                    config_sha256=digest(out / 'resolved.yaml'), model_path=str(model))
    def save_manifest():
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    save_manifest()
    command = [sys.executable, '-u', '-m', 'verl.trainer.main_ppo', '--config-path', str(out),
               '--config-name', 'resolved']
    print(json.dumps(dict(output=str(out), **manifest), indent=2), flush=True)
    print('Training command:', shlex.join(command), flush=True)
    if not args.run:
        print('CPU checks passed. No GPU training started; use --run to launch.')
        return
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != len(gpu_ids):
        raise RuntimeError('Selected GPUs unavailable; training was not started')
    manifest['status'] = 'training'
    save_manifest()
    try:
        with (out / 'train.log').open('w') as log:
            child = subprocess.Popen(command, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, start_new_session=True)
            try:
                for line in child.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                code = child.wait()
            except BaseException:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                raise
        manifest.update(status='complete' if code == 0 else 'failed', returncode=code)
    except BaseException:
        manifest['status'] = 'interrupted_or_failed'
        raise
    finally:
        save_manifest()
    sys.exit(code)


if __name__ == '__main__':
    main()
