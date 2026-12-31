import csv
import importlib.metadata
import json
import math
import os
import platform
import random
import shutil
import subprocess
import time
from collections import defaultdict
from contextlib import ExitStack
from itertools import groupby, zip_longest
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Sampler

from . import CONDITIONS, SIGMAS, SOURCE
from .data import (
    CLASSES,
    IMAGE_SIZE,
    Scans,
    file_hash,
    generate_condition,
    load_manifest,
    pause_due,
    prepare,
    write_json,
)
from .models import SETTINGS, analyze, build_model, metrics


def seed_everything():
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def provenance():
    root = Path(__file__).resolve().parent
    commit = dirty = None
    if shutil.which('git'):
        result = subprocess.run(
            ['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True, text=True
        )
        if result.returncode == 0:
            commit = result.stdout.strip()
            status = subprocess.run(['git', 'status', '--porcelain'], cwd=root, capture_output=True)
            dirty = bool(status.stdout.strip())
    return dict(
        python=platform.python_version(),
        packages={
            p: importlib.metadata.version(p)
            for p in ('torch', 'torchvision', 'numpy', 'Pillow', 'scikit-learn', 'matplotlib')
        },
        git_commit=commit,
        git_dirty=dirty,
        code_sha256={p.name: file_hash(p) for p in root.glob('*.py')},
    )


class EffectiveBatches(Sampler):
    def __init__(self, size, microbatch):
        self.size, self.microbatch, self.epoch = size, microbatch, 0
        self.offset = 0

    def __iter__(self):
        # Repeat shuffle on resume
        order = torch.randperm(
            self.size, generator=torch.Generator().manual_seed(42 + self.epoch)
        ).tolist()
        for start in range(self.offset, self.size, 32):
            group = order[start : start + 32]
            for offset in range(0, len(group), self.microbatch):
                yield group[offset : offset + self.microbatch]

    def __len__(self):
        full, tail = divmod(self.size - self.offset, 32)
        return full * math.ceil(32 / self.microbatch) + math.ceil(tail / self.microbatch)


def lr_factor(epoch, epochs):
    if epoch < 5:
        return (epoch + 1) / 5
    return 0.5 * (1 + math.cos(math.pi * (epoch + 1 - 5) / (epochs - 5)))


def train_epoch(model, loader, optimizer, device, progress=None, previous_loss=0.0, scaler=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    used = getattr(loader.batch_sampler, 'offset', 0)
    total_loss, group_seen = previous_loss * used, 0

    for images, labels, *_ in loader:
        # Use actual batch size
        group_size = min(32, len(loader.dataset) - (used - group_seen))
        images, labels = images.to(device), labels.to(device)

        with torch.autocast('cuda', enabled=scaler is not None):
            loss_sum = nn.functional.cross_entropy(model(images), labels, reduction='sum')
            loss = loss_sum / group_size

        (scaler.scale(loss) if scaler is not None else loss).backward()

        count = len(labels)
        total_loss += loss_sum.item()
        used += count
        group_seen += count

        if group_seen == group_size:
            if scaler is None:
                optimizer.step()
            else:
                scaler.step(optimizer)
                scaler.update()
            optimizer.zero_grad(set_to_none=True)
            group_seen = 0
            if progress:
                progress(used, total_loss / used)
    return total_loss / used


@torch.inference_mode()
def predict(model, loader, device, writer=None, sigma=0.0, trial=0):
    model.eval()
    truth, probabilities, total_loss = [], [], 0.0
    for images, labels, ids, hashes in loader:
        logits = model(images.to(device))
        if logits.shape != (len(labels), 4):
            raise ValueError('Expected four scores per image')
        total_loss += nn.functional.cross_entropy(logits, labels.to(device), reduction='sum').item()
        probs = logits.softmax(1).cpu().numpy()
        truth.extend(labels.tolist())
        probabilities.extend(probs.tolist())
        if writer:
            for image_id, y, p, digest in zip(ids, labels.tolist(), probs, hashes):
                writer.writerow(
                    [
                        image_id,
                        CLASSES[y],
                        CLASSES[int(p.argmax())],
                        int(p.argmax() == y),
                        *[float(v) for v in p],
                        sigma,
                        trial,
                        digest,
                    ]
                )
    result = metrics(truth, probabilities)
    result['loss'] = total_loss / len(truth)
    return result


def train(
    manifest_path, name, output, microbatch, device, snapshots=False, resume=False, gpu_cache=None,
    *,
    resume_on_cpu=False,
):
    if not 1 <= microbatch <= 32:
        raise ValueError('Use microbatch size 1 to 32')
    output = Path(output)
    if resume and not snapshots:
        raise ValueError('Enable snapshots to resume')
    if resume_on_cpu and (not resume or device != 'cpu'):
        raise ValueError('CPU migration needs resumable CPU training')
    if gpu_cache is not None and device != 'cuda':
        raise ValueError('GPU image cache needs CUDA')
    if output.exists() and not (
        resume
        and (output / 'latest.pt').is_file()
        and not (output / 'best_validation.json').exists()
    ):
        raise ValueError('Choose an unused run folder')
    manifest, digest = load_manifest(manifest_path)
    seed_everything()
    train_loader, val_loader, sampler = make_loaders(manifest, digest, microbatch, gpu_cache)
    training_size = len(train_loader.dataset)
    model = build_model(name).to(device)
    settings = dict(
        SETTINGS[name],
        model=name,
        weights=None,
        seed=42,
        effective_batch_size=32,
        microbatch_size=microbatch,
        weight_decay=0.01,
        patience=15,
        warmup_epochs=5,
        optimizer='AdamW',
        loss='cross_entropy',
        schedule='linear warmup then cosine',
        classes=list(CLASSES),
        manifest_sha256=digest,
        source=manifest['source'],
        preprocessing=manifest['preprocessing'],
        normalization=manifest['normalization'],
        device=str(device),
        provenance=provenance(),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda') if gpu_cache is not None else None
    if scaler is not None:
        settings['precision'] = 'CUDA AMP float16, float32 validation'
    best, stale, history, previous_loss = restore_training(
        output, settings, model, optimizer, sampler, scaler, resume, resume_on_cpu=resume_on_cpu
    )
    first_epoch = len(history)

    train_loader.generator = torch.Generator().manual_seed(42)
    val_loader.generator = torch.Generator().manual_seed(42)

    for epoch in range(first_epoch, settings['epochs']):
        sampler.epoch = epoch
        learning_rate = settings['lr'] * lr_factor(epoch, settings['epochs'])
        for group in optimizer.param_groups:
            group['lr'] = learning_rate

        progress = None
        if snapshots:
            progress = snapshot_callback(
                output, settings, history, model, optimizer, scaler, sampler, training_size
            )

        loss = train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            progress,
            previous_loss,
            scaler,
        )
        sampler.offset, previous_loss = 0, 0.0
        validation = predict(model, val_loader, device)
        history.append(
            dict(
                epoch=epoch + 1, learning_rate=learning_rate, train_loss=loss, validation=validation
            )
        )
        write_json(output / 'history.json', history)
        print(
            f'{name} epoch {epoch + 1}: loss={loss:.5f}, val MacroF1={validation["macro_f1"]:.5f}',
            flush=True,
        )

        # Keep first on ties
        if validation['macro_f1'] > best:
            best, stale = validation['macro_f1'], 0
            torch.save(
                dict(
                    model=model.state_dict(),
                    settings=settings,
                    epoch=epoch + 1,
                    validation=validation,
                ),
                output / 'best.pt.tmp',
            )
            (output / 'best.pt.tmp').replace(output / 'best.pt')
        else:
            stale += 1

        if stale >= settings['patience']:
            break
    del progress, optimizer
    validate_selected(output, name, model, val_loader, device, history)


def snapshot_callback(output, settings, history, model, optimizer, scaler, sampler, training_size):
    name = settings['model']
    epoch = sampler.epoch
    start = time.monotonic()

    def progress(used, current_loss):
        pause = pause_due()
        if not pause and used % 512 and used not in (training_size, sampler.offset + 32):
            return
        elapsed = time.monotonic() - start
        print(
            f'{name} epoch {epoch + 1}: {used}/{training_size} scans, '
            f'loss={current_loss:.5f}, {(used - sampler.offset) / elapsed:.2f} scans/s',
            flush=True,
        )
        interval = 16384 if scaler is not None else 4096
        if (
            pause
            or (used == 32 and scaler is None)
            or used % interval == 0
            or used == training_size
        ):
            temp = output / 'latest.pt.tmp'
            torch.save(
                dict(
                    model=model.state_dict(),
                    settings=settings,
                    epoch=epoch + 1,
                    scans_in_epoch=used,
                    selected=False,
                    optimizer=optimizer.state_dict(),
                    history=history,
                    train_loss=current_loss,
                    rng=torch.get_rng_state(),
                    scaler=scaler.state_dict() if scaler is not None else None,
                    cuda_rng=torch.cuda.get_rng_state() if scaler is not None else None,
                ),
                temp,
            )
            temp.replace(output / 'latest.pt')
            if pause:
                print('Saved training state for the next Kaggle session.', flush=True)
                return_marker = output / 'paused'
                return_marker.touch()
                raise SystemExit(0)

    return progress


def make_loaders(manifest, digest, microbatch, gpu_cache):
    train_data, val_data = Scans(manifest, 'train'), Scans(manifest, 'val')
    if gpu_cache is not None:
        from .data import CachedLoader

        if (Path(gpu_cache) / 'digest').read_text() != digest:
            raise ValueError('GPU cache belongs to another dataset')
        train_data = CachedLoader(gpu_cache, train_data, microbatch, True)
        val_data = CachedLoader(gpu_cache, val_data, microbatch, False)
    sampler = EffectiveBatches(len(train_data), microbatch)
    if gpu_cache is None:
        train_loader = DataLoader(train_data, batch_sampler=sampler, num_workers=0)
        val_loader = DataLoader(val_data, batch_size=microbatch, num_workers=0)
    else:
        train_data.batch_sampler = sampler
        train_loader, val_loader = train_data, val_data
    return train_loader, val_loader, sampler


def restore_training(output, settings, model, optimizer, sampler, scaler, resume, *, resume_on_cpu=False):
    name = settings['model']
    device = settings['device']
    best, stale, history = -1.0, 0, []
    first_epoch, previous_loss = 0, 0.0
    if resume and output.exists():
        saved = torch.load(output / 'latest.pt', map_location='cpu', weights_only=True)
        if 'optimizer' not in saved or any(
            saved['settings'].get(k) != v
            for k, v in settings.items()
            if k not in ('provenance', 'device', 'precision')
        ):
            raise ValueError('Snapshot data or settings differ')

        migrating = resume_on_cpu and device == 'cpu' and saved['settings']['device'] == 'cuda'
        if saved['settings']['device'] != device and scaler is None and not migrating:
            raise ValueError('Snapshot data or settings differ')
        if migrating or 'cpu_resume' in saved['settings']:
            settings['cpu_resume'] = saved['settings'].get('cpu_resume') or dict(
                previous_settings=saved['settings'],
                epoch=len(saved['history']) + 1,
                scans_in_epoch=saved['scans_in_epoch'],
                precision='CPU float32',
            )
            write_json(output / 'settings.json', settings)

        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        history = saved['history']
        first_epoch = len(history)
        sampler.offset = saved['scans_in_epoch']
        previous_loss = saved['train_loss']
        if history:
            best = max(row['validation']['macro_f1'] for row in history)
            stale = first_epoch - next(
                row['epoch'] for row in history if row['validation']['macro_f1'] == best
            )
        torch.set_rng_state(saved['rng'])
        if scaler is not None:
            if saved.get('scaler'):
                scaler.load_state_dict(saved['scaler'])
                torch.cuda.set_rng_state(saved['cuda_rng'])
            settings['initial_device'] = saved['settings'].get(
                'initial_device', saved['settings']['device']
            )
            write_json(output / 'settings.json', settings)
        del saved
        print(f'Resuming {name} at epoch {first_epoch + 1}, scan {sampler.offset}', flush=True)
    else:
        write_json(output / 'settings.json', settings)
    return best, stale, history, previous_loss


def validate_selected(output, name, model, val_loader, device, history):
    checkpoint = torch.load(output / 'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model'])
    review = predict(model, val_loader, device)
    counts = np.sum(review['confusion_matrix'], axis=0)
    review.update(
        selected_epoch=checkpoint['epoch'],
        epochs_trained=len(history),
        checkpoint_sha256=file_hash(output / 'best.pt'),
        predicted_counts=dict(zip(CLASSES, counts.tolist())),
        largest_prediction_fraction=float(counts.max() / counts.sum()),
    )

    plot_training(output)
    write_json(output / 'best_validation.json', review)
    print(
        f'{name} selected epoch {checkpoint["epoch"]}, validation predictions {review["predicted_counts"]}'
    )


def evaluate(manifest_path, checkpoints, output, batch_size, device):
    evaluate_trials(manifest_path, checkpoints, output, batch_size, device, CONDITIONS)

    report(output)


def evaluate_trials(
    manifest_path, checkpoints, output, batch_size, device, conditions, compact=False
):
    if len(checkpoints) != len(SETTINGS):
        raise ValueError('Select both saved models')
    if not 1 <= batch_size <= 32:
        raise ValueError('Use test batch size 1 to 32')
    output = Path(output)
    if output.exists():
        raise ValueError('Choose an empty results folder')
    manifest, digest = load_manifest(manifest_path)
    clean = Scans(manifest, 'test')
    noise_bytes = (
        len(clean)
        * sum(bool(s) for s, _ in conditions)
        * math.prod(IMAGE_SIZE)
        * np.dtype('float64').itemsize
    )
    if compact and noise_bytes:
        noise_bytes = len(clean) * math.prod(IMAGE_SIZE) * 8
    volume = next(p for p in output.resolve().parents if p.exists())
    if shutil.disk_usage(volume).free < noise_bytes:
        raise ValueError(
            f'Noisy scans need {noise_bytes / 1e9:.2f} GB of free space'
        )

    seed_everything()
    models, identities = load_selected_models(checkpoints, manifest, digest, device)
    write_json(
        output / 'evaluation.json',
        dict(
            manifest_sha256=digest,
            models=identities,
            test_labels={r['image_id']: CLASSES[r['label']] for r in clean.rows},
            patient_audit=manifest['patient_audit'],
            noise_bytes=noise_bytes,
            keep_noise=not compact,
            batch_size=batch_size,
            device=str(device),
            provenance=provenance(),
        ),
    )

    results = []
    with ExitStack() as stack:
        writers = {}

        for name in models:
            handle = stack.enter_context(open(output / f'{name}_predictions.csv', 'w', newline=''))
            writers[name] = csv.writer(handle)
            writers[name].writerow(
                [
                    'image_id',
                    'actual',
                    'predicted',
                    'correct',
                    *[f'p_{c}' for c in CLASSES],
                    'sigma',
                    'trial_seed',
                    'pixel_sha256',
                ]
            )
        for sigma, seed in conditions:
            cache = None
            # Share cached pixels
            if sigma:
                cache = output / 'noisy_test' / f'sigma_{sigma:.2f}_seed_{seed}'
                generate_condition(clean, cache, sigma, seed)
            data = Scans(manifest, 'test', cache)
            loader = DataLoader(data, batch_size=batch_size, num_workers=0, shuffle=False)
            for name, model in models.items():
                result = predict(model, loader, device, writers[name], sigma, seed)
                results.append(dict(model=name, sigma=sigma, trial_seed=seed, **result))
                print(
                    f'{name}, sigma={sigma}, seed={seed}: MacroF1={result["macro_f1"]:.5f}',
                    flush=True,
                )
            write_json(output / 'condition_metrics.json', results)
            if compact and cache:
                for path in cache.glob('*.npy'):
                    path.unlink()


def load_selected_models(checkpoints, manifest, digest, device):
    models, identities = {}, {}
    for name, path in zip(SETTINGS, checkpoints):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        settings = checkpoint['settings']
        if (
            checkpoint.get('selected') is False
            or settings['model'] != name
            or settings['manifest_sha256'] != digest
            or settings['classes'] != list(CLASSES)
            or settings['weights'] is not None
            or settings.get('normalization') != manifest['normalization']
        ):
            raise ValueError(
                f'{name} checkpoint settings or manifest differ'
            )
        model = build_model(name)
        model.load_state_dict(checkpoint['model'])
        models[name] = model.to(device).eval()
        identities[name] = dict(
            checkpoint=str(Path(path).resolve()),
            sha256=file_hash(path),
            selected_epoch=checkpoint['epoch'],
            settings=settings,
        )
        del checkpoint
    return models, identities


def workflow(data, out, source, microbatch, device, finish=False, patient_csv=None):
    if not 1 <= microbatch <= 32:
        raise ValueError('Use microbatch size 1 to 32')
    out = Path(out)
    manifest = out / 'dataset' / 'manifest.json'
    if finish:
        if (
            not manifest.is_file()
            or Path(json.loads(manifest.read_text())['root']) != Path(data).resolve()
        ):
            raise ValueError(
                'Train first then review with the same dataset path'
            )
        checkpoints = reviewed_models(out)
        print(
            'Steps 11–20: evaluating the clean control and 20 paired noisy conditions.', flush=True
        )
        evaluate(manifest, checkpoints, out / 'evaluation', microbatch, device)
        print(f'Finished. Open graphs and CSV tables in {out / "evaluation"}.')
        return
    if out.exists():
        raise ValueError('Choose an unused run folder')
    print(
        'Steps 1–6: checking images, preserving splits, and measuring training normalization.',
        flush=True,
    )
    prepare(data, out / 'dataset', source, patient_csv)
    for name in SETTINGS:
        print(f'Steps 7–10: training {name} from scratch.', flush=True)
        train(manifest, name, out / name, microbatch, device)
    print(
        f'Before step 11, open learning_curves.png and best_validation.json in each model folder under {out}.'
    )
    print(
        'Record your observations before testing. Then run the workflow again with --finish-after-review.'
    )


def reviewed_models(out):
    checkpoints = []
    for name in SETTINGS:
        checkpoint = out / name / 'best.pt'
        review = out / name / 'best_validation.json'
        if not checkpoint.is_file() or not review.is_file():
            raise ValueError(
                f'Finish {name} training and validation review'
            )
        if json.loads(review.read_text()).get('checkpoint_sha256') != file_hash(checkpoint):
            raise ValueError(f'{name} checkpoint differs from validation')
        checkpoints.append(checkpoint)
    return checkpoints


MODEL_NAMES = {'resnet18': 'ResNet18', 'vit_b_16': 'ViT-B/16'}


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_training(folder):
    folder = Path(folder)
    history = json.loads((folder / 'history.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = [r['epoch'] for r in history]
    axes[0].plot(epochs, [r['train_loss'] for r in history], label='Training')
    axes[0].plot(epochs, [r['validation']['loss'] for r in history], label='Validation')
    axes[0].set(xlabel='Epoch', ylabel='Cross entropy loss', title='Clean-image learning curves')
    axes[0].legend()

    scores = [r['validation']['macro_f1'] for r in history]
    best = np.argmax(scores)
    axes[1].plot(epochs, scores)
    axes[1].scatter(
        epochs[best],
        scores[best],
        color='darkorange',
        zorder=3,
        label=f'Selected epoch {epochs[best]}',
    )
    axes[1].legend()
    axes[1].set(xlabel='Epoch', ylabel='Validation Macro F1 (0–1)', title='Checkpoint selection')
    fig.tight_layout()
    fig.savefig(folder / 'learning_curves.png', dpi=160)
    plt.close(fig)


def prediction_groups(folder, name):
    with open(folder / f'{name}_predictions.csv', newline='') as f:
        reader = csv.DictReader(f)
        required = {
            'image_id',
            'actual',
            'predicted',
            'sigma',
            'trial_seed',
            'pixel_sha256',
            *(f'p_{c}' for c in CLASSES),
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Missing prediction columns for {name}')

        def condition(row):
            return float(row['sigma']), int(row['trial_seed'])

        for key, rows in groupby(reader, key=condition):
            inputs, labels, probabilities = {}, [], []
            for row in rows:
                image_id = row['image_id']
                if not image_id or image_id in inputs:
                    raise ValueError(f'Missing or duplicate image for {name} at {key}')
                if row['actual'] not in CLASSES or not row['pixel_sha256']:
                    raise ValueError(f'Invalid label or pixel hash for {image_id}')
                inputs[image_id] = (row['actual'], row['pixel_sha256'])
                labels.append(CLASSES.index(row['actual']))
                probs = [float(row[f'p_{c}']) for c in CLASSES]
                if row['predicted'] != CLASSES[np.argmax(probs)]:
                    raise ValueError(
                        f'Predicted class differs from probabilities for {image_id}'
                    )
                if 'correct' in row and row['correct'] != str(int(row['predicted'] == row['actual'])):
                    raise ValueError(f'Incorrect prediction flag for {image_id}')
                probabilities.append(probs)
            yield key, inputs, metrics(labels, probabilities), probabilities


def verify_pairs(folder, arrays=None, *, write_check=True):
    folder = Path(folder)
    check_path = folder / 'pairing_check.json'
    if write_check:
        write_json(check_path, dict(passed=False))

    metadata = folder / 'evaluation.json'
    expected = json.loads(metadata.read_text()).get('test_labels') if metadata.exists() else None
    left = prediction_groups(folder, 'resnet18')
    right = prediction_groups(folder, 'vit_b_16')
    results = []

    # Detect missing or extra trials
    for key, a, b in zip_longest(CONDITIONS, left, right):
        if key is None or a is None or b is None or a[0] != key or b[0] != key:
            raise ValueError(
                'Expected control then 20 noise trials in order'
            )
        if a[1] != b[1]:
            raise ValueError(f'Image IDs labels or pixel hashes differ at {key}')

        labels = {image_id: value[0] for image_id, value in a[1].items()}
        if expected is None:
            expected = labels
        if labels != expected or set(labels.values()) != set(CLASSES):
            raise ValueError(f'Expected matching test images and four classes at {key}')
        if arrays is not None:
            if not arrays:
                ids = sorted(labels)
                arrays.extend([ids, np.array([CLASSES.index(labels[i]) for i in ids]), [[], []]])
            for model, group in enumerate((a, b)):
                by_id = dict(zip(group[1], group[3]))
                arrays[2][model].append(np.asarray([by_id[i] for i in arrays[0]]))
        for name, scores in [('resnet18', a[2]), ('vit_b_16', b[2])]:
            results.append(dict(model=name, sigma=key[0], trial_seed=key[1], **scores))

    if write_check:
        write_json(
            check_path,
            dict(
                passed=True,
                image_evaluations_per_model=len(expected) * len(CONDITIONS),
                conditions=len(CONDITIONS),
                test_images=len(expected),
            ),
        )
    return results


def format_score(row, key):
    value = f'{row[key + "_mean"]:.4f}'
    if row['trials'] > 1:
        value += f' ± {row[key + "_sd"]:.4f}'
    return value


def write_overview(folder, summaries, diseases, analysis):
    metadata = json.loads((folder / 'evaluation.json').read_text())
    source = metadata['models']['resnet18']['settings']['source']
    dataset = f'[OCT2026]({SOURCE})' if source == SOURCE else source
    scores = {(r['model'], r['sigma']): r['macro_f1_mean'] for r in summaries}
    main_result = ' '.join(
        f'{label} scored {scores[name, 0]:.3f} on clean scans and '
        f'{scores[name, SIGMAS[-1]]:.3f} at the highest noise level.'
        for name, label in MODEL_NAMES.items()
    )
    lines = [
        '# OCTic speckle-noise results',
        '',
        'Macro F1 ranges from 0 to 1. Higher is better. ' + main_result,
        '',
        f'ResNet18 and ViT-B/16 were trained from scratch using only the training partition of {dataset}.',
        'We picked each model using its best F1 on clean validation scans.',
        f'Patient separation was {metadata.get("patient_audit", "unverified")}.',
        '',
        'Each model saw the same test images once at σ = 0 and five times at each higher noise level.',
        'The ± values show how much scores varied across five noise patterns.',
        'Positive F1 loss means the score fell from the clean control.',
        '',
        '| Model | σ | Macro F1 | F1 loss | Accuracy (%) | Macro AUROC |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]

    for row in summaries:
        lines.append(
            f'| {MODEL_NAMES[row["model"]]} | {row["sigma"]:.2f} | {format_score(row, "macro_f1")} | '
            f'{row["macro_f1_loss"]:.4f} | {format_score(row, "accuracy_percent")} | {format_score(row, "macro_auroc")} |'
        )
    lines.extend(
        [
            '',
            '![Mean Macro F1 and sample SD by noise level](macro_f1.png)',
            '',
            f'## Class performance from the control to σ = {SIGMAS[-1]:.2f}',
            '',
            '| Model | Class | Clean recall | Mean noisy recall | Clean F1 | Mean noisy F1 |',
            '| --- | --- | ---: | ---: | ---: | ---: |',
        ]
    )

    clean = {(r['model'], r['disease']): r for r in diseases if r['sigma'] == 0}
    for r in diseases:
        if r['sigma'] == SIGMAS[-1]:
            base = clean[r['model'], r['disease']]
            lines.append(
                f'| {MODEL_NAMES[r["model"]]} | {r["disease"]} | {base["recall_mean"]:.4f} | '
                f'{r["recall_mean"]:.4f} | {base["f1_mean"]:.4f} | {r["f1_mean"]:.4f} |'
            )
    lines.extend(
        [
            '',
            'See [paired differences](paired_differences.csv) for ResNet18 minus ViT-B/16 '
            'by seed and [class scores](disease_summary.csv) for every noise level.',
        ]
    )
    lines.extend(disease_recall_table(diseases))
    lines.extend(analysis)
    (folder / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def disease_recall_table(diseases):
    lines = [
        '',
        '## Disease recall by noise level',
        '',
        'Recall is the percentage of scans in each true class classified correctly. '
        'Rankings use mean recall across trials and include ties. NORMAL is shown separately.',
        '',
        '| Model | σ | CNV | DME | DRUSEN | NORMAL | Highest disease recall | Lowest disease recall |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |',
    ]
    recall = {
        (row['model'], row['sigma'], row['disease']): row['recall_mean']
        for row in diseases
    }
    for model, label in MODEL_NAMES.items():
        for sigma in SIGMAS:
            values = {c: recall[model, sigma, c] for c in CLASSES}
            diagnoses = {c: v for c, v in values.items() if c != 'NORMAL'}
            highest = max(diagnoses.values())
            lowest = min(diagnoses.values())
            top = ', '.join(c for c, v in diagnoses.items() if v == highest)
            bottom = ', '.join(c for c, v in diagnoses.items() if v == lowest)
            scores = ' | '.join(f'{v:.2%}' for v in values.values())
            lines.append(f'| {label} | {sigma:.2f} | {scores} | {top} | {bottom} |')
    return lines


def report(folder):
    folder = Path(folder)
    arrays = []
    results = verify_pairs(folder, arrays)

    saved = json.loads((folder / 'condition_metrics.json').read_text())
    if len(saved) != len(results):
        raise ValueError('Missing or duplicate condition metrics')
    for row, recorded in zip(results, saved):
        if any(recorded.get(k) != value for k, value in row.items()):
            raise ValueError(
                f'Metrics differ for {row["model"]} at sigma {row["sigma"]} seed {row["trial_seed"]}'
            )

    keys = ('accuracy_percent', 'macro_f1', 'macro_auroc')
    controls = {r['model']: r for r in results if r['sigma'] == 0}
    trials, diseases = [], []
    for r in results:
        trials.append({k: r[k] for k in ('model', 'sigma', 'trial_seed', *keys)})
        for c, values in r['per_class'].items():
            diseases.append(
                dict(
                    model=r['model'],
                    sigma=r['sigma'],
                    trial_seed=r['trial_seed'],
                    disease=c,
                    **values,
                )
            )

    summaries, matrices = summarize_conditions(results, controls, keys)
    paired = paired_differences(results, controls)
    disease_summary = summarize_classes(diseases, controls)
    write_csv(folder / 'trial_metrics.csv', trials)
    write_csv(folder / 'summary.csv', summaries)
    write_csv(folder / 'disease_metrics.csv', diseases)
    write_csv(folder / 'disease_summary.csv', disease_summary)
    write_csv(folder / 'paired_differences.csv', paired)
    write_json(folder / 'confusion_matrices.json', matrices)
    plot_confusions(folder, controls, matrices)
    plot_scores(folder, controls, summaries)

    analysis = analyze(folder, results, arrays, write_csv)
    _, truth, probabilities = arrays
    confidence = save_confidence(folder, truth, probabilities)
    analysis.extend(confident_errors(confidence))
    analysis.extend(
        [
            '',
            '## Does lower confidence identify mistakes?',
            '',
            'Error detection AUROC measures how often a wrong prediction has a lower top-class '
            'score than a correct one, counting ties as half. A value of 0.50 indicates chance '
            'ranking. Each panel groups scans by their true label. Gaps indicate at least one '
            'trial without both correct and incorrect predictions.',
            '',
            '![Error detection by class](confidence/error_detection.png)',
            '',
            'Raising the score cutoff flags more scans. Compare the remaining error rate '
            'with the fraction retained. The scores are uncalibrated and no reviewer was tested.',
            '',
            '![Confidence thresholds](confidence/confidence.png)',
            '',
            '[Exploratory means and seed counts](confidence/summary.csv) · '
            '[Per-trial errors and flags](confidence/trials.csv)',
        ]
    )

    if (folder / 'evaluation.json').is_file():
        write_overview(folder, summaries, disease_summary, analysis)


def summarize_conditions(results, controls, keys):
    summaries, matrices = [], {}
    for model in controls:
        for sigma in SIGMAS:
            group = [r for r in results if r['model'] == model and r['sigma'] == sigma]
            row = dict(model=model, sigma=sigma, trials=len(group))
            for key in keys:
                values = [r[key] for r in group]
                row[f'{key}_mean'] = float(np.mean(values))
                row[f'{key}_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            row['macro_f1_loss'] = controls[model]['macro_f1'] - row['macro_f1_mean']
            summaries.append(row)
            matrices[f'{model}_sigma_{sigma:.2f}'] = dict(
                trial_seeds=[r['trial_seed'] for r in group],
                trial_matrices=[r['confusion_matrix'] for r in group],
                mean_counts=np.mean([r['confusion_matrix'] for r in group], axis=0).tolist(),
                summed_counts=np.sum([r['confusion_matrix'] for r in group], axis=0).tolist(),
            )
    return summaries, matrices


def paired_differences(results, controls):
    paired = []
    lookup = {(r['model'], r['sigma'], r['trial_seed']): r for r in results}

    for (name, sigma, seed), left in lookup.items():
        if name != 'resnet18':
            continue
        right = lookup['vit_b_16', sigma, seed]
        paired.append(
            dict(
                sigma=sigma,
                trial_seed=seed,
                resnet_minus_vit_macro_f1=left['macro_f1'] - right['macro_f1'],
                resnet_control_loss=controls['resnet18']['macro_f1'] - left['macro_f1'],
                vit_control_loss=controls['vit_b_16']['macro_f1'] - right['macro_f1'],
            )
        )
    return paired


def summarize_classes(diseases, controls):
    disease_summary = []
    for model in controls:
        for sigma in SIGMAS:
            for c in CLASSES:
                group = [
                    r
                    for r in diseases
                    if r['model'] == model and r['sigma'] == sigma and r['disease'] == c
                ]
                row = dict(model=model, sigma=sigma, disease=c)
                for key in ('precision', 'recall', 'f1'):
                    vals = [r[key] for r in group]
                    row[f'{key}_mean'] = float(np.mean(vals))
                    row[f'{key}_sd'] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
                disease_summary.append(row)
    return disease_summary


def plot_confusions(folder, controls, matrices):
    for model in controls:
        for sigma in SIGMAS:
            fig, ax = plt.subplots(figsize=(6, 5))
            matrix = np.asarray(matrices[f'{model}_sigma_{sigma:.2f}']['mean_counts'])
            ax.set_xlim(-0.5, 3.5)
            ax.set_ylim(3.5, -0.5)
            ax.set_aspect('equal')
            ax.set_xticks(np.arange(5) - 0.5, minor=True)
            ax.set_yticks(np.arange(5) - 0.5, minor=True)
            ax.grid(which='minor', color='0.85', linewidth=0.7)
            ax.tick_params(which='both', length=0)
            ax.set(
                xticks=range(4),
                yticks=range(4),
                xticklabels=CLASSES,
                yticklabels=CLASSES,
                xlabel='Predicted disease',
                ylabel='Actual disease',
                title=f'{MODEL_NAMES[model]}, σ={sigma:.2f} mean confusion counts',
            )
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, f'{matrix[i, j]:g}', ha='center', va='center')
            fig.tight_layout()
            fig.savefig(folder / f'confusion_{model}_{sigma:.2f}.png', dpi=160)
            plt.close(fig)


def plot_scores(folder, controls, summaries):
    for key, label in [
        ('macro_f1', 'Macro F1 (0–1)'),
        ('accuracy_percent', 'Accuracy (%)'),
        ('macro_auroc', 'Macro AUROC (one vs rest)'),
        ('macro_f1_loss', 'Macro F1 loss from control'),
    ]:
        fig, ax = plt.subplots(figsize=(7, 4))
        for model in controls:
            rows = [r for r in summaries if r['model'] == model]
            means = [r[key if key == 'macro_f1_loss' else f'{key}_mean'] for r in rows]
            sd_key = 'macro_f1_sd' if key == 'macro_f1_loss' else f'{key}_sd'
            errors = [r[sd_key] if r[sd_key] is not None else np.nan for r in rows]
            style = 'o-' if model == 'resnet18' else 's--'
            ax.errorbar(SIGMAS, means, yerr=errors, fmt=style, capsize=3, label=MODEL_NAMES[model])
        ax.set(
            xlabel='Speckle noise standard deviation σ (unitless)',
            ylabel=label,
            title=f'{label} (mean ± sample SD)',
            xticks=SIGMAS,
        )
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / f'{key}.png', dpi=160)
        plt.close(fig)


CUTOFFS = (0.0, 0.50, 0.70, 0.80, 0.90, 0.95)
HIGH_CONFIDENCE = 0.90
RATES = ('coverage_pct', 'retained_error_pct', 'errors_flagged_pct', 'wrong_among_all_pct')


def percentage(numerator, denominator):
    return 100 * numerator / denominator if denominator else None


def count_outcomes(correct, confidence, cutoff):
    retained = confidence >= cutoff
    scans = len(correct)
    kept = int(retained.sum())
    errors = int((~correct).sum())
    retained_errors = int((retained & ~correct).sum())

    return {
        'scans': scans,
        'retained': kept,
        'flagged': scans - kept,
        'errors': errors,
        'retained_errors': retained_errors,
        'flagged_errors': errors - retained_errors,
        'wrong_among_all_pct': percentage(retained_errors, scans),
        'coverage_pct': percentage(kept, scans),
        'retained_error_pct': percentage(retained_errors, kept),
        'errors_flagged_pct': percentage(errors - retained_errors, errors),
    }


def error_detection_auc(correct, confidence):
    # AUROC needs both outcomes
    if correct.all() or not correct.any():
        return None
    return float(roc_auc_score(~correct, 1 - confidence))


def trial_rows(truth, probabilities):
    masks = {'All': np.ones(len(truth), dtype=bool)}
    masks.update({name: truth == i for i, name in enumerate(CLASSES)})

    for model, trials in zip(MODEL_NAMES, probabilities, strict=True):
        for (sigma, seed), scores in zip(CONDITIONS, trials, strict=True):
            correct = scores.argmax(axis=1) == truth
            confidence = scores.max(axis=1)

            for label, mask in masks.items():
                subset = correct[mask], confidence[mask]
                auc = error_detection_auc(*subset)
                for cutoff in CUTOFFS:
                    yield {
                        'model': model,
                        'sigma': sigma,
                        'trial_seed': seed,
                        'actual': label,
                        'cutoff': cutoff,
                        'error_detection_auc': auc,
                        **count_outcomes(*subset, cutoff),
                    }


def summaries(rows):
    groups = defaultdict(list)
    keys = ('model', 'sigma', 'actual', 'cutoff')
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)

    for key, group in groups.items():
        summary = dict(zip(keys, key))
        summary['trials'] = len(group)
        for rate in (*RATES, 'error_detection_auc'):
            values = [r[rate] for r in group if r[rate] is not None]
            summary[f'{rate}_n'] = len(values)
            summary[f'{rate}_mean'] = np.mean(values) if values else None
            summary[f'{rate}_sd'] = np.std(values, ddof=1) if len(values) > 1 else None
        yield summary


def plot_summary(rows, output):
    index = {(r['model'], r['sigma'], r['cutoff']): r for r in rows if r['actual'] == 'All'}
    fig, panels = plt.subplots(2, 2, figsize=(11, 7), layout='constrained', sharex=True)

    for column, (model, name) in enumerate(MODEL_NAMES.items()):
        for ax, rate, title in zip(
            panels[:, column], RATES[:2], ('Scans retained (%)', 'Errors among retained scans (%)')
        ):
            for sigma in SIGMAS:
                group = [index[model, sigma, threshold] for threshold in CUTOFFS]
                values = [
                    r[f'{rate}_mean'] if r[f'{rate}_n'] == r['trials'] else np.nan for r in group
                ]
                ax.plot(range(len(CUTOFFS)), values, marker='o', label=f'σ = {sigma:.2f}')
            ax.set(
                xticks=range(len(CUTOFFS)),
                xticklabels=['All', *(f'{value:.2f}' for value in CUTOFFS[1:])],
                ylabel=title,
                ylim=(-3, 103),
            )
            ax.grid(axis='y', alpha=0.25)
        panels[0, column].set_title(name)
        panels[1, column].set_xlabel('Minimum top-class score')
    fig.legend(
        *panels[0, 0].get_legend_handles_labels(), loc='outside lower center', ncols=len(SIGMAS)
    )
    fig.savefig(output / 'confidence.png', dpi=160)
    plt.close(fig)


def confidence_report(folder):
    folder = Path(folder)
    arrays = []
    verify_pairs(folder, arrays, write_check=False)
    _, truth, probabilities = arrays
    save_confidence(folder, truth, probabilities)


def save_confidence(folder, truth, probabilities):
    trials = list(trial_rows(truth, probabilities))
    summary = list(summaries(trials))

    output = folder / 'confidence'
    output.mkdir(exist_ok=True)
    write_csv(output / 'trials.csv', trials)
    write_csv(output / 'summary.csv', summary)
    plot_summary(summary, output)
    plot_detection(summary, output)
    print(f'Exploratory confidence analysis saved in {output}')
    return summary


def confident_errors(rows):
    rates = {
        (row['model'], row['sigma']): row['wrong_among_all_pct_mean']
        for row in rows
        if row['actual'] == 'All' and row['cutoff'] == HIGH_CONFIDENCE
    }

    lines = [
        '',
        '## Which model stays confidently wrong as noise increases?',
        '',
        f'Percentage of all scans misclassified with a top score of at least {HIGH_CONFIDENCE:.0%}. '
        'Each noisy level averages five seeds. This exploratory cutoff does not imply calibration.',
        '',
        '| Noise σ | ResNet18 | ViT-B/16 |',
        '| ---: | ---: | ---: |',
    ]

    for sigma in SIGMAS:
        values = [f'{rates[name, sigma]:.2f}%' for name in MODEL_NAMES]
        lines.append(f'| {sigma:.2f} | {values[0]} | {values[1]} |')
    return lines


def plot_detection(rows, output):
    index = {(r['actual'], r['model'], r['sigma']): r for r in rows if r['cutoff'] == 0}
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained', sharey=True)
    for ax, label in zip(axes.flat, ('All', *CLASSES)):
        ax.axhline(0.5, color='gray', linestyle='--', label='Chance')
        for model, name in MODEL_NAMES.items():
            points = [index[label, model, sigma] for sigma in SIGMAS]
            values = [
                r['error_detection_auc_mean']
                if r['error_detection_auc_n'] == r['trials']
                else np.nan
                for r in points
            ]
            ax.plot(SIGMAS, values, marker='o', label=name)
        ax.set(title=label, xticks=SIGMAS, ylim=(-0.03, 1.03))
        ax.grid(axis='y', alpha=0.2)
    axes.flat[-1].axis('off')
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc='center')
    fig.suptitle('Does lower confidence identify errors?')
    fig.supxlabel('Simulated speckle noise σ')
    fig.supylabel('Error detection AUROC')
    fig.savefig(output / 'error_detection.png', dpi=160)
    plt.close(fig)
