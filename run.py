import argparse
import csv
import datetime
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

from octic import CONDITIONS, SOURCE
from octic.data import file_hash, prepare, write_json
from octic.experiment import (
    MODEL_NAMES,
    evaluate_trials,
    report,
    reviewed_models,
    train,
    verify_pairs,
)
from octic.models import SETTINGS

MODELS = ('resnet18', 'vit_b_16')


def log(message):
    print(datetime.datetime.now().isoformat(timespec='seconds'), message, flush=True)


def cpu_sensor():
    for chip in Path('/sys/class/hwmon').glob('hwmon*'):
        if (chip / 'name').read_text().strip() == 'k10temp':
            return chip / 'temp1_input'
    raise RuntimeError('AMD CPU sensor missing check cooling')


def temperature(sensor):
    value = int(sensor.read_text()) / 1000
    if not 0 < value < 130:
        raise ValueError('Invalid CPU temperature')
    return value


def supervise(jobs, sensor):
    paused = False
    next_log = 0
    failures = []

    while jobs:
        for name, process in list(jobs.items()):
            if process.poll() is not None:
                log(f'{name} finished with exit code {process.returncode}')
                if process.returncode:
                    failures.append(name)
                del jobs[name]

        if not jobs:
            break
        try:
            degrees = temperature(sensor)
        except (OSError, ValueError):
            degrees = None

        # Resume below 76 Celsius
        stop = degrees is None or degrees >= (76 if paused else 83)
        if stop != paused:
            for process in jobs.values():
                process.send_signal(signal.SIGSTOP if stop else signal.SIGCONT)
            paused = stop
            next_log = 0

        if time.monotonic() >= next_log:
            status = 'paused for cooling or unavailable sensor' if paused else 'running'
            log(f'CPU {degrees} °C, {status}: {", ".join(jobs)}')
            next_log = time.monotonic() + 300
        time.sleep(3)

    if failures:
        raise RuntimeError(f'Check logs for failed jobs {", ".join(failures)}')


def launch(root, name, threads, args):
    env = dict(
        os.environ,
        OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS='1',
        OMP_WAIT_POLICY='PASSIVE',
        PYTHONUNBUFFERED='1',
    )
    with (root / f'{name}.log').open('a') as handle:
        return subprocess.Popen(
            [sys.executable, '-m', 'octic', *args], env=env, stdout=handle, stderr=subprocess.STDOUT
        )


def unattended(root, resume_on_cpu=False):
    sensor = cpu_sensor()
    log(f'CPU before startup {temperature(sensor)} °C')

    manifest = root / 'dataset/manifest.json'
    dataset = json.loads(manifest.read_text())
    if dataset.get('split_method') != 'patient_grouped':
        raise ValueError('Use manifest grouped by patient')
    if (root / 'evaluation').exists():
        raise ValueError('Results exist check before restarting')

    jobs = {}
    try:
        for name, threads in zip(MODELS, (1, 2)):
            folder = root / name
            if not (folder / 'best_validation.json').is_file():
                jobs[name] = launch(
                    root,
                    name,
                    threads,
                    [
                        'train',
                        '--model',
                        name,
                        '--manifest',
                        manifest,
                        '--out',
                        folder,
                        '--device',
                        'cpu',
                        '--microbatch',
                        '8',
                        '--resumable',
                        *(['--resume-on-cpu'] if resume_on_cpu else []),
                    ],
                )
        supervise(jobs, sensor)
        log('Both models finished. Checking best checkpoints and running all 21 paired conditions.')
        jobs['evaluation'] = launch(
            root,
            'evaluation',
            3,
            [
                'workflow',
                '--data',
                dataset['root'],
                '--out',
                root,
                '--device',
                'cpu',
                '--microbatch',
                '8',
                '--finish-after-review',
            ],
        )
        supervise(jobs, sensor)
        log('Complete. See evaluation/results.md')
    finally:
        for process in jobs.values():
            process.terminate()
            process.send_signal(signal.SIGCONT)


def ask(prompt, default=''):
    answer = input(prompt + (f' [{default}]' if default else '') + ' > ').strip()
    if answer.lower() == 'q':
        raise EOFError
    return answer or default


def read(path):
    return json.loads(path.read_text())


def setup(run):
    manifest = run / 'dataset/manifest.json'
    if not manifest.exists():
        if run.exists() and any(run.iterdir()):
            raise ValueError('Choose an empty run folder')
        print(
            '1–3  Give a cleaned manifest.json to group by patient, or a raw folder to keep published splits.'
        )
        print('224×224 grayscale, range 0–1.')

        data = Path(ask('OCT2026 folder or manifest.json', 'data/OCT2026')).expanduser()
        if not data.is_dir() and not data.is_file():
            raise ValueError(f'Missing {data} choose folder with train val and test')
        patients = ask('Patient CSV if you have one, or Enter to skip')
        if data.is_file():
            from octic.data import resplit

            resplit(data, manifest.parent, patients or None)
        else:
            prepare(data, manifest.parent, SOURCE, patients or None, exclude_conflicts=True)

    audit = read(manifest.parent / 'audit.json')
    print('Patient check', audit['patient_audit'])
    for split, count in audit['totals'].items():
        print(f'{split}: {count} scans ({audit["fractions"][split]:.2%})', audit['counts'][split])
    print(len(audit['excluded']), 'excluded. Details in', manifest.parent / 'audit.json')
    print('4  ResNet18 and ViT-B/16 use CNV=0, DME=1, DRUSEN=2, NORMAL=3.')
    print('5  From scratch, seed 42, AdamW, cross entropy, effective batch 32.')
    print('Five warmup epochs, cosine decay, stop after 15 epochs without improvement.')

    config = run / 'guide.json'
    if not config.exists():
        while True:
            size = ask('Microbatch for both models (1–32)', '8')
            if size.isdecimal() and 1 <= int(size) <= 32:
                break
            print('Enter a whole number from 1 to 32')
        write_json(config, {'microbatch': int(size)})

    batch = read(config)['microbatch']
    print('Microbatch', batch)
    print('6  Clean training pixels', audit['normalization'])
    print('Normalize once, repeat across 3 channels.')
    return manifest, batch


def testing(run, manifest, batch, device):
    if (run / 'evaluation/pairing_check.json').is_file() and read(
        run / 'evaluation/pairing_check.json'
    )['passed']:
        print('All trials are done. Choose 4 to view your results.')
        return

    checkpoints = reviewed_models(run)
    for name in SETTINGS:
        review = read(run / name / 'best_validation.json')
        print(
            MODEL_NAMES[name], 'validation Macro F1', review['macro_f1'], review['predicted_counts']
        )
        print(run / name / 'learning_curves.png')

    if ask('Reviewed validation and ready to test? (y/n)', 'n').lower() not in ('y', 'yes'):
        return

    parts = run / 'trials'
    parts.mkdir(exist_ok=True)
    folders = sorted(p for p in parts.iterdir() if p.is_dir() and p.name.isdecimal())
    done = 0
    hashes = {name: file_hash(path) for name, path in zip(SETTINGS, checkpoints)}
    digest = file_hash(manifest)

    # Match data and weights
    for folder in folders:
        if int(folder.name) != done:
            raise ValueError('Missing saved trial folder')
        metadata = read(folder / 'evaluation.json')
        if metadata['manifest_sha256'] != digest or any(
            metadata['models'][name]['sha256'] != hashes[name] for name in SETTINGS
        ):
            raise ValueError('Trial data or models differ start a new run')
        done += len(read(folder / 'condition_metrics.json')) // 2
    while done < len(CONDITIONS):
        sigma, seed = CONDITIONS[done]
        if not done:
            print('11  Clean control. Both models test the original scans once.')
            if ask('Run the control? (y/n)', 'y').lower() not in ('y', 'yes'):
                return
            count = 1
        else:
            print(
                '12–16  Add clipped multiplicative noise to each clean scan before normalization.'
            )
            print('Shared pixels, seeds 101–105 per level.')
            print(f'Next trial {done}/20   σ = {sigma:.2f}   seed {seed}')
            choice = ask('1 one trial, 2 finish this level, 3 all remaining, b back', '1')
            if choice == 'b':
                return
            if choice not in ('1', '2', '3'):
                print('Pick 1 to 3 or b')
                continue
            count = {'1': 1, '2': 106 - seed, '3': len(CONDITIONS) - done}[choice]
        folder = parts / f'{done:02d}'

        # Isolate partial trials
        pending = parts / f'pending-{done:02d}'
        if pending.exists():
            raise ValueError(f'Move unfinished folder {pending} before retrying')
        evaluate_trials(
            manifest, checkpoints, pending, batch, device, CONDITIONS[done : done + count]
        )
        pending.rename(folder)
        folders.append(folder)
        done += count
    print('17  Checking matched images, probabilities and scores.')

    out = run / 'evaluation'
    out.mkdir(exist_ok=True)
    metadata = read(folders[0] / 'evaluation.json')
    metadata['noise_bytes'] = sum(read(p / 'evaluation.json')['noise_bytes'] for p in folders)
    write_json(out / 'evaluation.json', metadata)
    write_json(
        out / 'condition_metrics.json',
        [r for p in folders for r in read(p / 'condition_metrics.json')],
    )

    for name in SETTINGS:
        filename = f'{name}_predictions.csv'
        with (out / filename).open('wb') as target:
            for index, folder in enumerate(folders):
                with (folder / filename).open('rb') as source:
                    if index:
                        next(source)
                    shutil.copyfileobj(source, target)
    verify_pairs(out)
    print('All 21 conditions matched. Choose 4 to make the final report.')


def main():
    print('OCTic   Enter accepts a default. Type q to quit at any prompt.')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Using', device)
    while True:
        try:
            name = ask('New or existing run name', 'experiment')
            if name in ('.', '..') or Path(name).name != name:
                print('Use a simple folder name')
                continue
            run = Path('runs') / name
            manifest, batch = setup(run)
            break
        except (OSError, ValueError, KeyError) as error:
            print('Check setup', error)
    while True:
        for number, model in enumerate(SETTINGS, 1):
            settings = SETTINGS[model]
            status = 'done' if (run / model / 'best_validation.json').exists() else 'train'
            print(
                f'{number}   Steps {6 + number} and {8 + number}   {MODEL_NAMES[model]}   '
                f'lr {settings["lr"]:g}, up to {settings["epochs"]} epochs   {status}'
            )
        print('3   Steps 11–17   Control and noise trials')
        print('4   Steps 18–20   Averages, sample SD, paired differences, tables and graphs')
        try:
            choice = ask('Pick a number or q')
            if choice in ('1', '2'):
                model = list(SETTINGS)[int(choice) - 1]
                train(manifest, model, run / model, batch, device)
            elif choice == '3':
                testing(run, manifest, batch, device)
            elif choice == '4':
                out = run / 'evaluation'
                if not (out / 'condition_metrics.json').exists():
                    print('Finish trials with option 3 first')
                    continue
                report(out)
                with (out / 'summary.csv').open() as f:
                    for row in csv.DictReader(f):
                        print(
                            row['model'],
                            'σ',
                            row['sigma'],
                            'Macro F1',
                            round(float(row['macro_f1_mean']), 4),
                        )
                print('Open', out / 'results.md')
            else:
                print('Pick 1 to 4')
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            print('Step failed', error)


def launch_unattended():
    import fcntl

    parser = argparse.ArgumentParser()
    parser.add_argument('--unattended', type=Path, required=True)
    parser.add_argument('--resume-on-cpu', action='store_true')

    args = parser.parse_args()
    root = args.unattended
    # One supervisor per run
    with (root / 'unattended.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        unattended(root, resume_on_cpu=args.resume_on_cpu)


if __name__ == '__main__':
    try:
        if len(sys.argv) > 1:
            launch_unattended()
        else:
            main()
    except (EOFError, KeyboardInterrupt):
        print('\nStopped. Completed steps are saved.')
