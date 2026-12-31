import csv
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

CLASSES = ('CNV', 'DME', 'DRUSEN', 'NORMAL')
IMAGE_SIZE = (224, 224)
PREPROCESSING = (
    'PIL L; bilinear 224x224; float64 /255; normalize with clean '
    'training mean and population SD; repeat grayscale into three channels'
)
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def resized_pixels(grayscale):
    return np.asarray(grayscale.resize(IMAGE_SIZE, Image.Resampling.BILINEAR))


def gray_image(path):
    with Image.open(path) as image:
        return resized_pixels(image.convert('L')) / 255.0


def training_normalization(histogram):
    if np.count_nonzero(histogram) < 2:
        raise ValueError('Training pixels have zero variance')

    # Scale to unit range
    levels = np.arange(256, dtype=np.float64) / 255.0
    mean = np.average(levels, weights=histogram)
    variance = np.average((levels - mean) ** 2, weights=histogram)
    return dict(mean=float(mean), std=float(np.sqrt(variance)))


def speckle(image, sigma, standard_noise):
    return np.clip(image + image * sigma * standard_noise, 0.0, 1.0)


def to_tensor(gray, mean, std):
    normalized = ((gray - mean) / std).astype(np.float32)
    return torch.from_numpy(normalized).unsqueeze(0).expand(3, -1, -1)


def patient_from_name(image_id):
    match = re.fullmatch(r'(?:CNV|DME|DRUSEN|NORMAL)-(\d+)-\d+\.\w+', Path(image_id).name, re.I)
    if not match:
        raise ValueError(f'Supply patient CSV for {image_id}')
    return str(int(match[1]))


def read_patients(path):
    patients = {}
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not {'image_id', 'patient_id'}.issubset(reader.fieldnames or []):
            raise ValueError('Patient CSV needs image_id and patient_id')

        for row in reader:
            image_id = row['image_id']
            patient_id = (row['patient_id'] or '').strip()
            if not image_id or not patient_id or image_id in patients:
                raise ValueError(
                    f'Missing or duplicate mapping on CSV line {reader.line_num}'
                )
            patients[image_id] = patient_id
    return patients


def prepare(root, output, source, patient_csv=None, exclude_conflicts=False):
    root, output = Path(root).resolve(), Path(output)
    if output.exists():
        raise ValueError('Choose an unused folder')

    patients = read_patients(patient_csv) if patient_csv else {}
    histogram = np.zeros(256, dtype=np.int64)
    records, excluded, seen, groups = [], [], {}, {}
    conflicts = set()

    for split, aliases in [
        ('test', ('test', 'test_balanced')),
        ('val', ('val', 'validation', 'val_balanced', 'validation_balanced')),
        ('train', ('train', 'train_balanced')),
    ]:
        choices = [p for p in root.iterdir() if p.is_dir() and p.name.lower() in aliases]
        if len(choices) != 1:
            raise ValueError(f'Expected one {split} folder in {root}')

        folder = choices[0]
        folders = [p for p in folder.iterdir() if p.is_dir()]
        class_dirs = {p.name.upper(): p for p in folders}
        if len(folders) != len(CLASSES) or set(class_dirs) != set(CLASSES):
            raise ValueError(f'Expected class folders {CLASSES} in {folder}')

        for label, name in enumerate(CLASSES):
            for path in sorted(class_dirs[name].rglob('*')):
                if not path.is_file() or path.name.startswith('.'):
                    continue
                image_id = path.relative_to(root).as_posix()
                if path.suffix.lower() not in EXTENSIONS:
                    excluded.append({'image_id': image_id, 'reason': 'unsupported file'})
                    continue
                try:
                    with Image.open(path) as im:
                        im.load()
                        im = im.convert('L')
                        pixel_hash = hashlib.sha256(
                            str(im.size).encode() + im.tobytes()
                        ).hexdigest()
                except (OSError, UnidentifiedImageError, ValueError) as error:
                    excluded.append({'image_id': image_id, 'reason': f'corrupt: {error}'})
                    continue
                if pixel_hash in seen:
                    prior = seen[pixel_hash]
                    if prior['label'] != label and exclude_conflicts:
                        conflicts.add(prior['image_id'])
                    elif prior['label'] != label:
                        raise ValueError(f'Conflicting labels for {image_id} and {prior["image_id"]}')
                    excluded.append(
                        {'image_id': image_id, 'reason': 'duplicate', 'kept': prior['image_id']}
                    )
                    continue
                patient = patients.get(image_id)
                if patient_csv and not patient:
                    raise ValueError(f'Missing patient ID for {image_id}')
                if patient and patient in groups and groups[patient] != split:
                    raise ValueError(
                        f'Patient {patient} appears in multiple splits'
                    )
                if patient:
                    groups[patient] = split
                if split == 'train':
                    histogram += np.bincount(resized_pixels(im).ravel(), minlength=256)
                row = dict(
                    image_id=image_id,
                    split=split,
                    label=label,
                    sha256=file_hash(path),
                    patient_id=patient,
                )
                seen[pixel_hash] = row
                records.append(row)

    # Drop first copy too
    if conflicts:
        for item in excluded:
            if item.get('kept') in conflicts:
                item['reason'] = 'conflicting labels'
                item['matches'] = item.pop('kept')
        for row in records:
            if row['image_id'] in conflicts:
                excluded.append(dict(image_id=row['image_id'], reason='conflicting labels'))
                if row['split'] == 'train':
                    with Image.open(root / row['image_id']) as image:
                        pixels = resized_pixels(image.convert('L'))
                        histogram -= np.bincount(pixels.ravel(), minlength=256)
        records = [r for r in records if r['image_id'] not in conflicts]
    records.sort(key=lambda r: r['image_id'])

    counts = {
        s: {
            c: sum(r['split'] == s and r['label'] == i for r in records)
            for i, c in enumerate(CLASSES)
        }
        for s in ('train', 'val', 'test')
    }
    if any(n == 0 for v in counts.values() for n in v.values()):
        raise ValueError(f'Each clean split needs four classes {counts}')

    manifest = dict(
        root=str(root),
        source=source,
        classes=list(CLASSES),
        records=records,
        preprocessing=PREPROCESSING,
        normalization=training_normalization(histogram),
        patient_audit='verified'
        if patient_csv
        else 'unverified because patient IDs were not supplied',
    )
    write_json(output / 'manifest.json', manifest)

    totals = {s: sum(v.values()) for s, v in counts.items()}
    write_json(
        output / 'audit.json',
        dict(
            counts=counts,
            totals=totals,
            fractions={s: n / sum(totals.values()) for s, n in totals.items()},
            excluded=excluded,
            patient_audit=manifest['patient_audit'],
            normalization=manifest['normalization'],
            training_pixels=int(histogram.sum()),
        ),
    )
    print(json.dumps(counts, indent=2))
    print(f'Manifest saved to {output}; patient split audit: {manifest["patient_audit"]}')


def load_manifest(path):
    path = Path(path)
    manifest = json.loads(path.read_text())
    if manifest['classes'] != list(CLASSES):
        raise ValueError('Labels changed rerun prepare')

    norm = manifest.get('normalization')
    if (
        manifest.get('preprocessing') != PREPROCESSING
        or not isinstance(norm, dict)
        or not all(type(norm.get(k)) in (int, float) for k in ('mean', 'std'))
        or not 0 <= norm['mean'] <= 1
        or not 0 < norm['std'] <= 0.5
    ):
        raise ValueError('Invalid training mean or SD rerun prepare')

    labels = {split: set() for split in ('train', 'val', 'test')}
    seen = set()
    patient_splits = {}
    grouped = manifest.get('split_method') == 'patient_grouped'

    for row in manifest['records']:
        if grouped:
            patient = row.get('patient_id')
            if not patient or patient_splits.setdefault(patient, row['split']) != row['split']:
                raise ValueError(
                    'Missing or shared patient ID rebuild split'
                )
            if manifest['patient_id_source'] == 'filename':
                if patient != patient_from_name(row['image_id']):
                    raise ValueError(
                        'Patient ID differs from filename rebuild split'
                    )
        if row['split'] not in labels or row['image_id'] in seen:
            raise ValueError(f'Invalid split or duplicate image {row["image_id"]}')
        seen.add(row['image_id'])
        labels[row['split']].add(row['label'])

    if any(values != set(range(len(CLASSES))) for values in labels.values()):
        raise ValueError('Each split needs four classes')

    for row in manifest['records']:
        if file_hash(Path(manifest['root']) / row['image_id']) != row['sha256']:
            raise ValueError(f'Image changed since preparation {row["image_id"]}')
    return manifest, file_hash(path)


class Scans(Dataset):
    def __init__(self, manifest, split, cache=None):
        self.root = Path(manifest['root'])
        self.normalization = manifest['normalization']
        self.split = split
        self.rows = sorted(
            [r for r in manifest['records'] if r['split'] == split], key=lambda r: r['image_id']
        )
        self.cache = Path(cache) if cache else None

        if self.cache:
            condition = json.loads((self.cache / 'condition.json').read_text())
            if split != 'test' or condition['image_ids'] != [r['image_id'] for r in self.rows]:
                raise ValueError('Noisy image IDs differ from test IDs')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        gray = (
            np.load(self.cache / f'{index:08d}.npy', allow_pickle=False)
            if self.cache
            else gray_image(self.root / row['image_id'])
        )

        if self.cache and (
            gray.shape != IMAGE_SIZE
            or gray.dtype != np.float64
            or not (0 <= gray.min() and gray.max() <= 1)
        ):
            raise ValueError(f'Invalid cached pixels for {row["image_id"]}')

        # Hash before normalization
        digest = hashlib.sha256(gray.tobytes()).hexdigest() if self.split == 'test' else ''
        tensor = to_tensor(gray, self.normalization['mean'], self.normalization['std'])
        return tensor, row['label'], row['image_id'], digest


def generate_condition(dataset, folder, sigma, seed):
    if dataset.split != 'test' or dataset.cache:
        raise ValueError('Use original test images for noise')

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)

    # Reset seed per level
    rng = np.random.default_rng(seed)
    for i, row in enumerate(dataset.rows):
        original = gray_image(dataset.root / row['image_id'])
        noisy = speckle(original, sigma, rng.standard_normal(original.shape))
        np.save(folder / f'{i:08d}.npy', noisy, allow_pickle=False)
    write_json(
        folder / 'condition.json',
        dict(
            sigma=sigma, seed=seed, image_ids=[r['image_id'] for r in dataset.rows], dtype='float64'
        ),
    )


SPLITS = ('train', 'val', 'test')
TARGET = (0.70, 0.15, 0.15)


def assign_groups(records):
    groups = {}
    for row in records:
        counts = groups.setdefault(row['patient_id'], np.zeros(len(CLASSES) + 1, dtype=int))
        counts[row['label']] += 1
        counts[-1] = 1

    patients = sorted(groups)
    sizes = np.stack([groups[p] for p in patients])
    if (np.count_nonzero(sizes, axis=0) < 3).any():
        raise ValueError('Each class needs three distinct patients')

    shares = sizes / sizes.sum(axis=0)

    # Shuffle ties before sorting
    order = np.random.default_rng(42).permutation(len(patients))
    order = order[np.argsort(-shares[order].max(axis=1), kind='stable')]
    remaining = np.zeros((len(SPLITS), shares.shape[1]))
    assignment = {}

    for i in order:
        remaining += np.asarray(TARGET)[:, None] * shares[i]
        choice = int(np.argmax(remaining @ shares[i]))
        remaining[choice] -= shares[i]
        assignment[patients[i]] = SPLITS[choice]

    for row in records:
        row['split'] = assignment[row['patient_id']]
    return assignment


def resplit(manifest_path, output, patient_csv=None):
    output = Path(output)
    if output.exists():
        raise ValueError('Choose an unused folder')
    manifest, digest = load_manifest(manifest_path)

    audit = json.loads(Path(manifest_path).with_name('audit.json').read_text())
    records = manifest['records']
    patients = read_patients(patient_csv) if patient_csv else {}

    for row in records:
        image = row['image_id']
        row['patient_id'] = patients.get(image) if patient_csv else patient_from_name(image)
        if not row['patient_id']:
            raise ValueError(f'Missing patient ID for {image}')
        row['original_split'] = row['split']
    assign_groups(records)

    counts = {s: dict.fromkeys(CLASSES, 0) for s in SPLITS}
    for row in records:
        counts[row['split']][CLASSES[row['label']]] += 1
    if any(0 in c.values() for c in counts.values()):
        raise ValueError('Missing class check patient groups')
    print(counts, flush=True)

    # Recompute training statistics
    histogram = np.zeros(256, dtype=np.int64)
    for row in records:
        if row['split'] == 'train':
            with Image.open(Path(manifest['root']) / row['image_id']) as image:
                histogram += np.bincount(resized_pixels(image.convert('L')).ravel(), minlength=256)

    partition_ids = {s: {r['patient_id'] for r in records if r['split'] == s} for s in SPLITS}
    overlaps = {
        f'{a}_{b}': len(partition_ids[a] & partition_ids[b])
        for i, a in enumerate(SPLITS)
        for b in SPLITS[i + 1 :]
    }

    if any(overlaps.values()):
        raise ValueError('Patient groups overlap')
    origin = 'CSV' if patient_csv else 'filename'
    manifest.update(
        normalization=training_normalization(histogram),
        split_method='patient_grouped',
        patient_id_source=origin,
        parent_sha256=digest,
        patient_audit=f'checked using {origin} IDs with no overlap across the three splits',
    )
    totals = {s: sum(c.values()) for s, c in counts.items()}
    audit.update(
        counts=counts,
        totals=totals,
        fractions={s: n / len(records) for s, n in totals.items()},
        patient_counts={s: len(ids) for s, ids in partition_ids.items()},
        patient_overlap=overlaps,
        patient_audit=manifest['patient_audit'],
        parent_sha256=digest,
        normalization=manifest['normalization'],
        training_pixels=int(histogram.sum()),
        target_fractions=dict(zip(SPLITS, TARGET)),
        split_seed=42,
    )
    output.mkdir(parents=True)
    with (output / 'assignments.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=['image_id', 'patient_id', 'original_split', 'split', 'label'],
            extrasaction='ignore',
        )
        writer.writeheader()
        writer.writerows(records)
    write_json(output / 'audit.json', audit)
    write_json(output / 'manifest.json', manifest)
    print('Saved patient groups and training normalization in', output)


def build_cache(manifest_path, folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    manifest, digest = load_manifest(manifest_path)
    for split in ('train', 'val'):
        data = Scans(manifest, split)
        path = folder / f'{split}.npy'
        cache = np.lib.format.open_memmap(
            path, mode='w+', dtype=np.uint8, shape=(len(data), *IMAGE_SIZE)
        )
        for i, row in enumerate(data.rows):
            with Image.open(data.root / row['image_id']) as image:
                cache[i] = resized_pixels(image.convert('L'))
            if (i + 1) % 10000 == 0:
                print('Cached', split, i + 1, flush=True)
        cache.flush()
        del cache
    (folder / 'digest').write_text(digest)


class CachedLoader:
    def __init__(self, folder, dataset, batch_size, training, device='cuda'):
        pixels = np.load(Path(folder) / f'{dataset.split}.npy', mmap_mode='c')

        if pixels.shape != (len(dataset), *IMAGE_SIZE) or pixels.dtype != np.uint8:
            raise ValueError('Rebuild grayscale cache for this split')
        self.images = torch.from_numpy(pixels).to(device)
        self.dataset = dataset
        self.device = device
        self.training = training
        self.batch_size = batch_size
        norm = dataset.normalization
        # Cache grayscale values
        levels = ((np.arange(256) / 255.0 - norm['mean']) / norm['std']).astype(np.float32)
        self.levels = torch.as_tensor(levels, device=device)
        self.labels = torch.tensor(
            [r['label'] for r in dataset.rows], device=device if training else 'cpu'
        )

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        batches = (
            self.batch_sampler
            if self.training
            else (
                list(range(i, min(i + self.batch_size, len(self))))
                for i in range(0, len(self), self.batch_size)
            )
        )
        for indexes in batches:
            idx = torch.tensor(indexes, device=self.device)
            x = self.levels[self.images.index_select(0, idx).long()]
            x = x.unsqueeze(1).expand(-1, 3, -1, -1).contiguous()
            yield x, self.labels[idx if self.training else indexes], (), ()


def pause_due():
    return time.time() >= float(os.environ.get('OCTIC_PAUSE_AT', 'inf'))
