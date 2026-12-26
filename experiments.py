import json, os, shutil, subprocess as sp, sys, tempfile, time, zipfile
from pathlib import Path
plan = [('baseline', 1001, None, None), ('max_iters_500', 500, None, None), ('box_target_strong', 1001, 'box_target', 40.0), ('qpos_strong', 1001, 'robot_target_qpos', 30.0), ('no_floor_collision_2_5', 1001, 'no_floor_collision', 2.5)]
import pandas as pd, matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from IPython.display import display, Image

def run(args, d, log):
    with (d / log).open('w') as f:
        p = sp.Popen([python, '-u', *map(str, args)], env=env, stdout=sp.PIPE, stderr=sp.STDOUT, text=True)
        last = time.time()
        for line in p.stdout:
            f.write(line)
            if 'iteration' in line.lower() and time.time() - last > 10 or time.time() - last > 60 or 'Эпизод ' in line:
                print(line.strip()[:170], flush=True)
                f.flush()
                last = time.time()
        if p.wait():
            f.flush()
            print('Код выхода:', p.returncode)
            print((d / log).read_text()[-3500:])
            raise RuntimeError(f'Ошибка в {log}. См. последние строки выше.')

def curve(d):
    ev = EventAccumulator(str(d), size_guidance={'scalars': 0}).Reload()
    tags = ev.Tags()['scalars']
    tag = next((k for k in tags if k.lower() == 'train/mean_reward'), None)
    if not tag:
        raise ValueError(f'Нет Train/mean_reward. Есть {tags}')
    df = pd.DataFrame([(v.step, v.value) for v in ev.Scalars(tag)], columns=['iteration', 'mean_reward'])
    df = df.drop_duplicates('iteration', keep='last').sort_values('iteration')
    df.to_csv(d / 'curve.csv', index=False)
    fig, ax = plt.subplots(figsize=(8, 3.7))
    ax.plot(df.iteration, df.mean_reward, color='#007870')
    ax.set(title=d.parent.name, xlabel='Итерация', ylabel='Train/mean_reward')
    ax.grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(d / 'curve.png', dpi=135)
    plt.close(fig)
    return float(df.mean_reward.iloc[-1])

def experiment(name, it, key, val):
    parent = root / name
    parent.mkdir(exist_ok=True)
    spec = dict(name=name, iterations=it, key=key, value=val, num_envs=4096, seed=1, episodes=10, test_seed=42)
    ready = [p for p in sorted(parent.glob('run_*')) if (p / 'trained').exists()]
    if ready:
        d = ready[-1]
        assert json.loads((d / 'settings.json').read_text()) == spec
    elif name == 'no_floor_collision_2_5':
        d = parent / 'run_20261225_215807'
        assert json.loads((d / 'settings.json').read_text()) == spec
        ck = d / 'model_750.pt'
        assert ck.is_file() and ck.stat().st_size > 0
        ev = EventAccumulator(str(d), size_guidance={'scalars': 0}).Reload()
        tag = next(k for k in ev.Tags()['scalars'] if k.lower() == 'train/mean_reward')
        old = [v for v in ev.Scalars(tag) if v.step <= 750]
        assert len(old) > 1
        prior = max(v.wall_time for v in old) - min(v.wall_time for v in old)
        (d / 'resume_info.json').write_text(json.dumps(dict(checkpoint=ck.name, prior_seconds_estimated=prior, method='TensorBoard wall time span before interruption', remaining_iterations=250), indent=2))
        if (d / 'training.log').exists() and not (d / 'training_before_resume.log').exists():
            shutil.copyfile(d / 'training.log', d / 'training_before_resume.log')
        env['PANDA_RESUME'] = str(ck)
        env['PANDA_PRIOR_SECONDS'] = str(prior)
        try:
            print('Продолжаю с model_750.pt: 250 итераций', flush=True)
            run(['train.py', d / 'settings.json'], d, 'training_resume.log')
        finally:
            env.pop('PANDA_RESUME', None)
            env.pop('PANDA_PRIOR_SECONDS', None)
        assert (d / 'model_1000.pt').is_file() and (d / 'seconds.txt').exists()
        (d / 'trained').touch()
    else:
        raise RuntimeError(f'Нет сохранённого завершённого опыта: {name}. Повторное обучение запрещено.')
    checkpoint = max(d.glob('model_*.pt'), key=lambda x: int(x.stem.split('_')[-1]))
    reward = curve(d)
    if not (d / 'evaluated').exists():
        run(['inference.py', '--checkpoint', checkpoint, '--episodes', 10, '--seed', 42, '--record', d / 'video.mp4'], d, 'inference.log')
        assert (d / 'video.mp4').stat().st_size > 0
        (d / 'evaluated').touch()
    rows = json.loads((d / 'episodes.json').read_text())
    assert len(rows) == 10 and [r['seed'] for r in rows] == list(range(42, 52))
    k = sum((r['success'] for r in rows))
    change = f'env_cfg.reward_config.scales.{key} = {val}' if key else 'MAX_ITERS = 500' if it == 500 else '—'
    result = dict(experiment=name, change=change, command='', iterations=it, mean_reward=reward, seconds=float((d / 'seconds.txt').read_text()), SR=f'{k}/10', SR_percent=k * 10, grasps=sum((r['grasp'] for r in rows)), checkpoint=checkpoint.name, behavior='')
    return (d, result)

def export(results, dirs):
    df = pd.DataFrame(results)
    df['delta_reward'] = df.mean_reward - df.mean_reward.iloc[0]
    df['delta_SR_pp'] = df.SR_percent - df.SR_percent.iloc[0]
    df.to_csv(root / 'summary.csv', index=False, encoding='utf-8-sig')
    from plot_results import summarize
    summarize(root, dirs)
    out = root / 'results.zip'
    with zipfile.ZipFile(work / 'results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for file in ['summary.csv', 'report.md', 'learning_curves.png']:
            z.write(root / file, file)
        for name in ['config.py', 'device_utils.py', 'inference.py', 'train.py', 'hypothesis.md', 'plot_results.py', 'README.md', 'experiments.py']:
            z.write(work / name, name)
        for d in dirs:
            for file in ['settings.json', 'environment.json', 'config.json', 'curve.png', 'curve.csv', 'video.mp4', 'episodes.json', 'inference.log', 'versions.txt']:
                z.write(d / file, 'logs/' + d.parent.name + '/' + file)
            if (d / 'resume_info.json').exists():
                z.write(d / 'resume_info.json', 'logs/' + d.parent.name + '/resume_info.json')
    shutil.copyfile(work / 'results.zip', root / 'pending.zip')
    (root / 'pending.zip').replace(out)
    display(df)
    print('Сохранено:', out)

def prepare(directory, destination, interpreter, environment, installer):
    global work, root, python, env, uv
    work, root, python, env, uv = (directory, destination, interpreter, environment, installer)
    root.mkdir(exist_ok=True)
    if not (root / 'hypothesis.md').exists():
        shutil.copyfile(work / 'hypothesis.md', root / 'hypothesis.md')
    import tempfile
    if not (work / 'verified').exists():
        print('Короткий тест обучения и инференса. Первый запуск скачивает модели и компилирует среду.', flush=True)
        tmp = Path(tempfile.mkdtemp(dir=work))
        (tmp / 'settings.json').write_text(json.dumps(dict(name='test', num_envs=64, iterations=2, key=None, value=None)))
        run(['train.py', tmp / 'settings.json'], tmp, 'training.log')
        ck = max(tmp.glob('model_*.pt'), key=lambda x: int(x.stem.split('_')[-1]))
        run(['inference.py', '--checkpoint', ck, '--episodes', 1, '--record', tmp / 'test.mp4'], tmp, 'inference.log')
        assert len(json.loads((tmp / 'episodes.json').read_text())) == 1 and (tmp / 'test.mp4').stat().st_size > 0
        (work / 'verified').touch()
        print('Тест пройден')

def run_all():
    LIMIT = 5
    results, dirs = ([], [])
    for item in plan[:LIMIT]:
        print('Запуск или чтение сохранённых данных:', item[0], flush=True)
        folder, result = experiment(*item)
        results.append(result)
        dirs.append(folder)
        export(results, dirs)
        display(Image(filename=str(folder / 'curve.png'), width=740))
    print('Готово. Скачайте results.zip из папки PandaPractice2_v1 на Google Диске.')
