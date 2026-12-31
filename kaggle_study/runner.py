import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

from octic import CONDITIONS, SOURCE
from octic.data import build_cache, prepare, resplit
from octic.experiment import evaluate_trials, report, reviewed_models, train
from octic.models import SETTINGS

INPUT = Path('/kaggle/input')
OUT = Path('/kaggle/working/octic-study')
ROOT = Path('/tmp/octic-images')
CACHE = Path('/tmp/octic-cache')
MANIFEST = OUT / 'dataset/manifest.json'


def restore(inputs, out):
    previous = [p.parent for p in inputs.rglob('octic-progress.json')]
    if len(previous) > 1:
        raise ValueError('Attach only the latest notebook output')
    if previous:
        shutil.copytree(previous[0], out, ignore=shutil.ignore_patterns('*.tmp'))
        return
    seeds = list(inputs.rglob('vit_b_16-latest.pt'))
    if len(seeds) > 1:
        raise ValueError('Attach one snapshot set')
    if not seeds:
        print(
            'No checkpoint dataset attached. Preparing the grouped split from scratch.', flush=True
        )
        prepare(ROOT, '/tmp/octic-base', SOURCE, exclude_conflicts=True)
        resplit('/tmp/octic-base/manifest.json', out / 'dataset')
        return
    source = seeds[0].parent
    (out / 'dataset').mkdir(parents=True)
    for file in ('manifest.json', 'audit.json'):
        shutil.copyfile(source / file, out / 'dataset' / file)
    for name in SETTINGS:
        (out / name).mkdir()
        for kind in ('latest', 'best'):
            src = source / f'{name}-{kind}.pt'
            if src.exists():
                shutil.copyfile(src, out / name / f'{kind}.pt')


def main():
    if not INPUT.is_dir() or not OUT.parent.is_dir():
        raise RuntimeError('Run notebook on Kaggle')

    devices = torch.cuda.device_count() if torch.cuda.is_available() else 0
    device = 'cuda' if devices else 'cpu'

    # Muhammad Ghauri jobs
    if len(sys.argv) > 1:
        name = sys.argv[1]
        train(
            MANIFEST,
            name,
            OUT / name,
            8,
            device,
            snapshots=True,
            resume=True,
            gpu_cache=CACHE if devices else None,
        )
        return

    workers = devices or len(SETTINGS)
    print('Kaggle training device', device, 'workers', workers, flush=True)
    if devices:
        print('Available GPUs', [torch.cuda.get_device_name(i) for i in range(devices)], flush=True)

    # Allow checkpoint time
    os.environ['OCTIC_PAUSE_AT'] = str(time.time() + 10.5 * 3600)

    roots = [
        p.parent
        for p in INPUT.rglob('balanced_dataset_metadata.json')
        if (p.parent / 'train_balanced').is_dir()
    ]
    if len(roots) != 1:
        raise ValueError('Attach OCT2026 once using Add Input')

    if not ROOT.exists():
        ROOT.symlink_to(roots[0], target_is_directory=True)
    if ROOT.resolve() != roots[0].resolve():
        raise ValueError('Restart after changing datasets')

    if not OUT.exists():
        restore(INPUT, OUT)
    data = json.loads(MANIFEST.read_text())
    if data.get('split_method') != 'patient_grouped' or Path(data['root']) != ROOT:
        raise ValueError('Use portable manifest grouped by patient')

    marker = OUT / 'octic-progress.json'
    waiting = [n for n in SETTINGS if not (OUT / n / 'best_validation.json').exists()]
    if waiting:
        marker.write_text(json.dumps({'training': waiting}))
        if devices:
            build_cache(MANIFEST, CACHE)

        for i in range(0, len(waiting), workers):
            jobs = []
            for gpu, name in enumerate(waiting[i : i + workers]):
                if time.time() >= float(os.environ['OCTIC_PAUSE_AT']):
                    break

                (OUT / name / 'paused').unlink(missing_ok=True)
                env = os.environ.copy()

                # One GPU per worker
                if devices:
                    env['CUDA_VISIBLE_DEVICES'] = str(gpu)
                jobs.append(subprocess.Popen([sys.executable, '-u', __file__, name], env=env))

            codes = [job.wait() for job in jobs]
            if any(codes):
                raise RuntimeError(
                    f'Check worker logs for exit codes {codes}'
                )

        if devices:
            shutil.rmtree(CACHE)

    # Wait for both models
    if (
        any(not (OUT / n / 'best_validation.json').exists() for n in SETTINGS)
        or time.time() > float(os.environ['OCTIC_PAUSE_AT']) - 3600
    ):
        marker.write_text(json.dumps({'paused': True}))
        print('Attach this saved output to the next run to continue automatically.')
        return

    checkpoints = reviewed_models(OUT)
    evaluation = OUT / 'evaluation'
    if not evaluation.exists():
        evaluate_trials(MANIFEST, checkpoints, evaluation, 32, device, CONDITIONS, compact=True)
    report(evaluation)
    marker.write_text(json.dumps({'complete': True}))
    print((evaluation / 'results.md').read_text())


if __name__ == '__main__':
    main()
