import json
import os
import time
from datetime import datetime
from types import SimpleNamespace
import jax
import torch
from mujoco_playground import registry, wrapper_torch
from mujoco_playground.config import manipulation_params
from rsl_rl.runners import OnPolicyRunner
jax.config.update('jax_default_matmul_precision', 'highest')
import sys, random, numpy as np
from pathlib import Path
params = json.loads(Path(sys.argv[1]).read_text())
NUM_ENVS = params['num_envs']
MAX_ITERS = params['iterations']
SAVE_INTERVAL = 50
SEED = 1
EXP_NAME = params['name']
RESUME = os.environ.get("PANDA_RESUME")
DEVICE = 'cuda:0'
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
from config import ENV_NAME, build_runner_cfg
args = SimpleNamespace(exp_name=EXP_NAME, num_envs=NUM_ENVS, max_iters=MAX_ITERS, device=DEVICE, resume=RESUME, save_interval=SAVE_INTERVAL, seed=SEED)
device = args.device
device_rank = int(device.split(':')[-1]) if 'cuda' in device else 0
log_dir = str(Path(sys.argv[1]).parent)
print(f'Среда:            {ENV_NAME}')
print(f'Устройство:       {device}')
print(f'Параллельных сред: {args.num_envs}')
print(f'Итерации:         {args.max_iters}')
print(f'Лог/чекпоинты:    {log_dir}')
print()
env_cfg = registry.get_default_config(ENV_NAME)
scales = env_cfg.reward_config.scales
if params['key']:
    assert params['key'] in scales
    scales[params['key']] = params['value']
Path(log_dir, 'environment.json').write_text(json.dumps(env_cfg.to_dict(), default=str, indent=2))
raw_env = registry.load(ENV_NAME, config=env_cfg)
brax_env = wrapper_torch.RSLRLBraxWrapper(raw_env, num_actors=args.num_envs, seed=args.seed, episode_length=env_cfg.episode_length, action_repeat=1, device_rank=device_rank)
brax_env.device = torch.device(device)
brax_env.cfg = {}
cfg_dict = build_runner_cfg(raw_env.observation_size)
cfg_dict['seed'] = args.seed
cfg_dict['max_iterations'] = args.max_iters
cfg_dict['save_interval'] = args.save_interval
config_path = os.path.join(log_dir, 'config.json')
with open(config_path, 'w') as f:
    json.dump(cfg_dict, f, indent=2, default=str)
print(f'Конфиг сохранён: {config_path}')
runner = OnPolicyRunner(brax_env, cfg_dict, log_dir, device=device)
if args.resume:
    print(f'Загрузка чекпоинта: {args.resume}')
    runner.load(args.resume)
    saved_iteration = int(Path(args.resume).stem.split("_")[-1])
    runner.current_learning_iteration = saved_iteration + 1
print('=' * 60)
print('  Начинаю обучение...')
print('=' * 60)
print()
t_start = time.time()
remaining = args.max_iters - runner.current_learning_iteration if args.resume else args.max_iters
assert remaining > 0
runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=False)
elapsed = time.time() - t_start
print()
print('=' * 60)
print(f'  Обучение завершено за {elapsed:.0f} с ({elapsed / 60:.1f} мин)')
print(f'  Логи и чекпоинты: {log_dir}')
print('=' * 60)
Path(log_dir, 'seconds.txt').write_text(str(elapsed + float(os.environ.get('PANDA_PRIOR_SECONDS', '0'))))
