import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch import nn
from torchvision.models import resnet18, vit_b_16

from . import CONDITIONS, SIGMAS, TRIAL_SEEDS
from .data import CLASSES, file_hash

SETTINGS = {
    'resnet18': {'lr': 0.0003, 'epochs': 100},
    'vit_b_16': {'lr': 0.00001, 'epochs': 50},
}


def build_model(name):
    if name == 'resnet18':
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 4)
    elif name == 'vit_b_16':
        model = vit_b_16(weights=None)
        model.heads.head = nn.Linear(model.heads.head.in_features, 4)
    else:
        raise ValueError(f'Unknown model {name}')
    return model


NAMES = ('resnet18', 'vit_b_16')
LABELS = ('ResNet18', 'ViT-B/16')
COLORS = ('#12638b', '#bb4d18')
LEVELS = SIGMAS[1:]
LOSS_LIMIT = 0.05


def patients(folder, ids):
    manifest = folder.parent / 'dataset/manifest.json'
    metadata = folder / 'evaluation.json'
    if not manifest.is_file() or not metadata.is_file():
        return None, 'Patient overlap could not be checked without the original run files.'
    if file_hash(manifest) != json.loads(metadata.read_text()).get('manifest_sha256'):
        return (
            None,
            'The nearby manifest differs from the one used for evaluation. Patient overlap is unknown.',
        )

    dataset = json.loads(manifest.read_text())
    rows = dataset['records']
    supplied = all(r.get('patient_id') for r in rows)
    groups = {}
    seen = set()

    for r in rows:
        if supplied:
            group = r['patient_id']
        else:
            match = re.fullmatch(
                r'(?:CNV|DME|DRUSEN|NORMAL)-(\d+)-\d+\.\w+', Path(r['image_id']).name, re.I
            )
            if not match:
                return (
                    None,
                    'Patient IDs could not be inferred consistently. Patient overlap is unknown.',
                )
            group = match[1]
        if r['split'] == 'test':
            groups[r['image_id']] = group
        elif r['split'] == 'train':
            seen.add(group)

    if set(groups) != set(ids):
        return None, 'Test IDs differ from the manifest. Patient overlap is unknown.'

    ordered = [groups[i] for i in ids]
    overlap = sum(g in seen for g in ordered)
    inferred = not supplied or dataset.get('patient_id_source') == 'filename'
    source = 'patient IDs inferred from filenames' if inferred else 'supplied patient IDs'
    note = (
        f'Using {source}, {overlap:,} of {len(ids):,} test scans ({overlap / len(ids):.2%}) '
        f'share an ID with training. The test set contains {len(set(ordered)):,} distinct IDs.'
    )
    if overlap:
        note += ' Treat this as a within-dataset comparison. Performance on new patients remains unknown.'
    return np.unique(ordered, return_inverse=True)[1], note


def bootstrap_gap(y, pred, groups, repetitions=1000):
    n = int(groups.max()) + 1

    # Flatten confusion matrices
    cells = np.zeros((n, 2, len(CONDITIONS), 16), dtype=np.float64)
    for m, model in enumerate(pred):
        for j, guesses in enumerate(model):
            np.add.at(cells[:, m, j], (groups, 4 * y + guesses), 1)

    # Sample whole patients
    rng = np.random.default_rng(42)
    gaps = []
    for start in range(0, repetitions, 50):
        # Share draws across trials and models
        weights = rng.multinomial(n, np.full(n, 1 / n), size=min(50, repetitions - start))
        counts = (weights.astype(float) @ cells.reshape(n, -1)).reshape(
            -1, 2, len(CONDITIONS), 4, 4
        )

        support = counts.sum(-1)

        # Require all classes
        keep = (support[:, 0, 0] > 0).all(1)
        f1 = 2 * counts.diagonal(axis1=-2, axis2=-1) / np.maximum(1, support + counts.sum(-2))
        scores = f1[keep].mean(-1)

        # Positive gap means greater ResNet loss
        loss = scores[:, :, :1] - scores[:, :, 1:].reshape(
            len(scores), 2, len(LEVELS), len(TRIAL_SEEDS)
        ).mean(-1)
        gaps.extend(loss[:, 0] - loss[:, 1])
    return np.asarray(gaps).reshape(-1, len(LEVELS))


def threshold_rows(scores):
    rows = []
    for m, name in enumerate(NAMES):
        for k, label in enumerate(('Macro F1', *CLASSES)):
            clean = scores[m, 0, k]
            trials = scores[m, 1:, k].reshape(len(LEVELS), len(TRIAL_SEEDS))
            losses = clean - trials
            steps = np.vstack([np.full(len(TRIAL_SEEDS), clean), trials[:-1]]) - trials
            for j, sigma in enumerate(LEVELS):
                rows.append(
                    dict(
                        model=name,
                        metric=label,
                        sigma=sigma,
                        clean_f1=clean,
                        mean_f1=trials[j].mean(),
                        loss=losses[j].mean(),
                        loss_sd=losses[j].std(ddof=1),
                        previous_sigma=SIGMAS[j],
                        step_loss=steps[j].mean(),
                        step_sd=steps[j].std(ddof=1),
                        seeds_at_limit=int((losses[j] >= LOSS_LIMIT - 1e-12).sum()),
                    )
                )
    return rows


def diagnostics(y, probs):
    pred = probs.argmax(-1)
    shared = (pred[:, 0] == y).all(0)
    rows = []
    for m, name in enumerate(NAMES):
        true_p = probs[m, :, np.arange(len(y)), y].T
        rival = np.where(np.arange(4) == y[:, None], -1, probs[m]).max(-1)
        margins = true_p - rival

        for j, (sigma, seed) in enumerate(CONDITIONS):
            for k, label in enumerate((*CLASSES, 'All')):
                mask = y == k if k < 4 else np.ones(len(y), bool)
                common = mask & shared
                wrong = pred[m, j] != y
                clean_wrong = pred[m, 0] != y
                both = common & wrong
                changes = np.bincount(pred[m, j, both], minlength=4)
                rows.append(
                    dict(
                        model=name,
                        sigma=sigma,
                        seed=seed,
                        actual=label,
                        scans=int(mask.sum()),
                        both_clean_correct=int(common.sum()),
                        newly_wrong=int((mask & ~clean_wrong & wrong).sum()),
                        recovered=int((mask & clean_wrong & ~wrong).sum()),
                        common_failure_pct=100 * both.sum() / common.sum()
                        if common.any()
                        else None,
                        exclusive_errors=int((both & (pred[1 - m, j] == y)).sum()),
                        mean_margin=margins[j, mask].mean(),
                        margin_loss=(margins[0, mask] - margins[j, mask]).mean(),
                        brier=np.square(probs[m, j, mask] - np.eye(4)[y[mask]]).sum(1).mean(),
                        **{f'common_to_{c}': int(changes[i]) for i, c in enumerate(CLASSES)},
                    )
                )
    return rows


def save(fig, output):
    fig.savefig(output, dpi=165, bbox_inches='tight')
    plt.close(fig)


def analyze(folder, results, arrays, write_csv):
    ids, y, probabilities = arrays
    probs = np.asarray(probabilities)
    scores = (
        np.array([[r['macro_f1'], *(r['per_class'][c]['f1'] for c in CLASSES)] for r in results])
        .reshape(len(CONDITIONS), 2, 5)
        .transpose(1, 0, 2)
    )
    thresholds = threshold_rows(scores)
    behavior = diagnostics(y, probs)
    write_csv(folder / 'noise_steps.csv', thresholds)
    write_csv(folder / 'error_paths.csv', behavior)
    groups, note = patients(folder, ids)
    gaps = bootstrap_gap(y, probs.argmax(-1), groups) if groups is not None else None
    losses = scores[:, :1, 0] - scores[:, 1:, 0]
    paired = (losses[0] - losses[1]).reshape(len(LEVELS), -1)
    comparisons = []

    for j, sigma in enumerate(LEVELS):
        lo, hi = (
            np.percentile(gaps[:, j], [2.5, 97.5])
            if gaps is not None and len(gaps) >= 950
            else (None, None)
        )
        comparisons.append(
            dict(
                sigma=sigma,
                resnet_minus_vit_loss=paired[j].mean(),
                paired_seed_sd=paired[j].std(ddof=1),
                patient_ci_low=lo,
                patient_ci_high=hi,
                valid_bootstraps=len(gaps) if gaps is not None else 0,
            )
        )
    write_csv(folder / 'f1_loss_gap.csv', comparisons)
    lines = [
        '',
        '## Which model loses more F1?',
        '',
        note,
        '',
        'Gap = ResNet loss − ViT loss. '
        'Loss is the macro F1 drop from clean. '
        'Five seeds, one training run per model.',
        '',
        '![Paired loss gap](f1_loss_gap.png)',
        '',
    ]
    lines.extend(
        [
            'Average F1 drop from one noise level to the next. A negative value means F1 went up.',
            '',
            '| Noise interval | ResNet18 | ViT-B/16 |',
            '| --- | ---: | ---: |',
        ]
    )

    for previous, sigma in zip(SIGMAS[:-1], LEVELS, strict=True):
        drops = {
            r['model']: r['step_loss']
            for r in thresholds
            if r['metric'] == 'Macro F1' and r['sigma'] == sigma
        }
        lines.append(
            f'| {previous:.2f} → {sigma:.2f} | {drops[NAMES[0]]:.4f} | {drops[NAMES[1]]:.4f} |'
        )
    lines.append('')
    plot_gap(folder, paired, comparisons, lines)
    class_comparison(folder, thresholds, lines)
    lines.extend(
        [
            '',
            '![Class F1 changes](class_loss.png)',
            '',
            '## Errors and margins',
            '',
            'Left panel uses shared clean successes. '
            'Right panel shows true class probability minus the strongest rival on all scans. '
            'Bars show sample SD across seeds. No causal inference.',
            '',
            '![Error mechanisms](error_paths.png)',
            '',
            '[Error paths](error_paths.csv) include new errors, recoveries, destination labels on shared clean successes, '
            'and multiclass Brier scores. [Noise steps](noise_steps.csv) and [paired loss gaps](f1_loss_gap.csv) give the underlying values.',
        ]
    )
    plot_errors(folder, behavior)
    return lines


def plot_gap(folder, paired, comparisons, lines):
    fig, ax = plt.subplots(figsize=(8, 3.6), layout='constrained')
    ax.axhline(0, color='#64748b', lw=1)
    ax.scatter(
        np.array(LEVELS)[:, None] + np.linspace(-0.009, 0.009, len(TRIAL_SEEDS)),
        paired,
        color='#788ca4',
        alpha=0.7,
        label='Individual seeds',
    )
    ax.plot(LEVELS, paired.mean(1), 'D-', color='#43278c', label='Mean loss gap')

    if comparisons[0]['patient_ci_low'] is not None:
        ax.vlines(
            LEVELS,
            [r['patient_ci_low'] for r in comparisons],
            [r['patient_ci_high'] for r in comparisons],
            color='#43278c',
            lw=3,
            label='95% patient bootstrap',
        )
        lines.extend(
            [
                'We sampled patients together for both models at every noise level. '
                'The intervals show how the gap varies across patient samples. '
                'They apply to these two trained models and five noise seeds.',
                '',
            ]
        )
    ax.set(
        xticks=LEVELS,
        xlabel='Noise σ',
        ylabel='ResNet loss − ViT loss',
        title='Difference in Macro F1 loss',
    )
    ax.legend(fontsize=8)
    save(fig, folder / 'f1_loss_gap.png')


def class_comparison(folder, thresholds, lines):
    lines.extend(
        [
            '## When does F1 drop by 0.05?',
            '',
            'We marked the first noise level where F1 fell at least 0.05 below its clean score. '
            'Scores can rise again at later levels. '
            'The largest drop compares neighboring levels using the same seeds.',
            '',
            '| Model | Score | First crossing | Largest decline | F1 drop |',
            '| --- | --- | --- | --- | ---: |',
        ]
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained', sharey=True)
    scale = max(0.05, max(abs(r['loss']) for r in thresholds))

    for name, label, ax in zip(NAMES, LABELS, axes):
        matrix = []
        for metric in ('Macro F1', *CLASSES):
            rows = [r for r in thresholds if r['model'] == name and r['metric'] == metric]
            matrix.append([r['loss'] for r in rows])
            crossing = next(
                (f'{r["sigma"]:.2f}' for r in rows if r['loss'] >= LOSS_LIMIT - 1e-12), 'None'
            )
            worst = max(rows, key=lambda r: r['step_loss'])
            span = (
                f'{worst["previous_sigma"]:.2f} → {worst["sigma"]:.2f}'
                if worst['step_loss'] > 1e-12
                else 'None'
            )
            lines.append(
                f'| {label} | {metric} | {crossing} | {span} | {max(0, worst["step_loss"]):.4f} |'
            )
        image = ax.imshow(matrix, cmap='RdBu_r', vmin=-scale, vmax=scale, aspect='auto')
        ax.set(
            xticks=range(4),
            xticklabels=LEVELS,
            yticks=range(5),
            yticklabels=['Macro F1', *CLASSES],
            title=label,
            xlabel='Noise σ',
        )

        for (i, j), value in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                f'{value:+.3f}',
                ha='center',
                va='center',
                color='white' if abs(value) > 0.62 * scale else '#172033',
            )
    fig.colorbar(image, ax=axes, label='F1 loss from clean')
    save(fig, folder / 'class_loss.png')
    lines.extend(['', '## Which diseases reach the loss threshold first?', ''])
    for model, label in zip(NAMES, LABELS, strict=True):
        lines.append(f'- {label} — {first_diseases(thresholds, model)}')
    lines.extend(
        [
            '',
            '### Largest class F1 losses at each level',
            '',
            '| Noise σ | ResNet18 | ViT-B/16 |',
            '| ---: | --- | --- |',
        ]
    )

    for sigma in LEVELS:
        cells = []
        for name in NAMES:
            values = {
                r['metric']: r['loss']
                for r in thresholds
                if r['metric'] in CLASSES and r['model'] == name and r['sigma'] == sigma
            }
            worst = max(values.values())
            tied = ', '.join(c for c, v in values.items() if abs(v - worst) < 1e-12)
            cells.append(f'{tied} ({worst:.4f})' if worst > 1e-12 else 'No decline')
        lines.append(f'| {sigma:.2f} | {cells[0]} | {cells[1]} |')


def plot_errors(folder, behavior):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for ax, key, title in zip(
        axes,
        ('common_failure_pct', 'mean_margin'),
        ('Shared clean successes lost (%)', 'True class probability margin'),
    ):
        for m, name in enumerate(NAMES):
            values = [
                [
                    r[key]
                    for r in behavior
                    if r['actual'] == 'All' and r['model'] == name and r['sigma'] == s
                ]
                for s in SIGMAS
            ]
            if values[0][0] is None:
                continue
            ax.errorbar(
                SIGMAS,
                [np.mean(v) for v in values],
                yerr=[np.std(v, ddof=1) if len(v) > 1 else 0 for v in values],
                color=COLORS[m],
                fmt=('o-', 's--')[m],
                label=LABELS[m],
                capsize=3,
            )
        ax.set(title=title, xticks=SIGMAS, xlabel='Noise σ')

        if ax.lines:
            ax.legend()
        else:
            ax.text(0.5, 0.5, 'No shared clean successes', transform=ax.transAxes, ha='center')
    save(fig, folder / 'error_paths.png')


def metrics(labels, probabilities):
    labels, probabilities = np.asarray(labels), np.asarray(probabilities, dtype=np.float64)
    if labels.ndim != 1 or not labels.size or not np.isin(labels, range(4)).all():
        raise ValueError('Expected nonempty labels from 0 to 3')
    if probabilities.shape != (len(labels), 4) or not np.isfinite(probabilities).all():
        raise ValueError('Expected four valid probabilities per scan')
    if (probabilities < 0).any() or not np.allclose(probabilities.sum(1), 1, atol=1e-5):
        raise ValueError('Probabilities must be nonnegative and sum to one')
    predictions = probabilities.argmax(1)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=range(4), zero_division=0
    )
    auc = (
        float(
            roc_auc_score(
                labels,
                probabilities / probabilities.sum(1, keepdims=True),
                labels=range(4),
                multi_class='ovr',
                average='macro',
            )
        )
        if len(np.unique(labels)) == 4
        else None
    )
    return dict(
        accuracy_percent=100 * float(accuracy_score(labels, predictions)),
        macro_f1=float(f1.mean()),
        macro_auroc=auc,
        confusion_matrix=confusion_matrix(labels, predictions, labels=range(4)).tolist(),
        per_class={
            c: dict(
                precision=float(precision[i]),
                recall=float(recall[i]),
                f1=float(f1[i]),
                support=int(support[i]),
            )
            for i, c in enumerate(CLASSES)
        },
    )


def first_diseases(rows, model):
    crossings = [
        r
        for r in rows
        if r['model'] == model
        and r['metric'] in CLASSES
        and r['metric'] != 'NORMAL'
        and r['loss'] >= LOSS_LIMIT - 1e-12
    ]

    if not crossings:
        return 'No disease crossed at the tested levels'
    first = min(r['sigma'] for r in crossings)
    names = sorted({r['metric'] for r in crossings if r['sigma'] == first})
    return f'{", ".join(names)} at σ = {first:.2f}'
