import argparse
import base64
import datetime
import hashlib
import io
import json
import shutil
import time
import tokenize
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

project = Path(__file__).resolve().parents[1]


def build(user=None, *, output=None):
    import nbformat as nb

    out = Path(output) if output else project / 'runs/kaggle-kernel'
    out.mkdir(exist_ok=True, parents=True)

    # Pack offline code
    payload = io.BytesIO()
    with ZipFile(payload, 'w', compression=ZIP_DEFLATED) as z:
        paths = sorted((project / 'octic').glob('*.py')) + [project / 'kaggle_study/runner.py']
        for path in paths:
            tokens = tokenize.tokenize(io.BytesIO(path.read_bytes()).readline)
            source = tokenize.untokenize(t for t in tokens if t.type != tokenize.COMMENT)
            name = path.name if path.name == 'runner.py' else 'octic/' + path.name
            z.writestr(name, source)
    encoded = base64.b64encode(payload.getvalue()).decode('ascii')
# from docs: https://www.kaggle.com/docs/kernels
    notebook = nb.v4.new_notebook(
        cells=[
            nb.v4.new_code_cell("""import os, sys, subprocess
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2', CUBLAS_WORKSPACE_CONFIG=':4096:8')"""),
            nb.v4.new_code_cell(f"""import base64, io, zipfile
code = Path('/tmp/octic-source')
with zipfile.ZipFile(io.BytesIO(base64.b64decode('{encoded}'))) as source:
    source.extractall(code)
print('OCTic source extracted', code)"""),
            nb.v4.new_code_cell(
                """subprocess.run([sys.executable, '-u', str(code/'runner.py')], check=True)"""
            ),
            nb.v4.new_code_cell("""from IPython.display import Image, display
results = Path('/kaggle/working/octic-study/evaluation')
for chart in ('macro_f1','class_loss','f1_loss_gap','error_paths','confidence/error_detection','confidence/confidence'):
    if (results/f'{chart}.png').exists():
        display(Image(filename=str(results/f'{chart}.png')))"""),
        ],
        metadata={
            'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
        },
    )
    nb.validate(notebook)
    for c in notebook.cells:
        if c.cell_type == 'code':
            compile(c.source, '<notebook>', 'exec')
    nb.write(notebook, out / 'OCTic.ipynb')

    if user:
        dataset = f'{user}/octic-resume-patient-dec15'
        meta = dict(
            id=f'{user}/octic-patient-gpu-dec15',
            title='OCTic Patient GPU Dec15',
            code_file='OCTic.ipynb',
            language='python',
            kernel_type='notebook',
            is_private=True,
            enable_gpu=True,
            docker_image_pinning_type='latest',
            enable_internet=False,
            dataset_sources=[
                'nafeesalmahadi/oct2026-retinal-oct2017-balanced-701515-split',
                dataset,
            ],
        )
        (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
        upload = project / 'runs/kaggle-upload'
        upload.mkdir(parents=True, exist_ok=True)
        (upload / 'dataset-metadata.json').write_text(
            json.dumps(
                dict(id=dataset, title='OCTic Resume Patient Dec15', licenses=[dict(name='other')]),
                indent=2,
            )
        )


def export(root, dest):
    import torch

    dest.mkdir(parents=True, exist_ok=True)
    manifest = (root / 'dataset/manifest.json').read_bytes()
    digest = hashlib.sha256(manifest).hexdigest()
    data = json.loads(manifest)
    assert data['split_method'] == 'patient_grouped'

    # Kaggle scan path
    data['root'] = '/tmp/octic-images'
    portable = (json.dumps(data, indent=2) + '\n').encode()
    (dest / 'manifest.json').write_bytes(portable)
    shutil.copyfile(root / 'dataset/audit.json', dest / 'audit.json')

    for name in ('resnet18', 'vit_b_16'):
        history = []
        for kind in ('latest', 'best'):
            path = root / name / f'{kind}.pt'
            if not path.exists() and kind == 'best' and not history:
                continue
            obj = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
            assert obj['settings']['manifest_sha256'] == digest and obj['settings']['model'] == name
            obj['settings']['manifest_sha256'] = hashlib.sha256(portable).hexdigest()
            if kind == 'latest':
                history = obj['history']
                print(name, 'epoch', obj['epoch'], 'scans', obj['scans_in_epoch'], flush=True)
            elif history:
                assert obj['validation']['macro_f1'] == max(
                    r['validation']['macro_f1'] for r in history
                )
            torch.save(obj, dest / f'{name}-{kind}.pt')
            del obj


def submit():
    from kaggle import api

    user = api.config_values['username']
    build(user)

    upload = project / 'runs/kaggle-upload'
    kernel = project / 'runs/kaggle-kernel'
    metadata = json.loads((kernel / 'kernel-metadata.json').read_text())
    dataset = metadata['dataset_sources'][1]

    # Study files only
    allowed = {
        'dataset-metadata.json',
        'manifest.json',
        'audit.json',
        'resnet18-latest.pt',
        'resnet18-best.pt',
        'vit_b_16-latest.pt',
        'vit_b_16-best.pt',
    }
    if any(p.name not in allowed or not p.is_file() or p.is_symlink() for p in upload.iterdir()):
        raise ValueError('Remove extra files or links from upload folder')
    if not metadata['is_private'] or not metadata['enable_gpu']:
        raise ValueError('Use a private notebook with GPU enabled')

    flag = project / 'runs' / f'{user}-upload.json'
    if not flag.exists():
        print('Uploading saved models to a private dataset', flush=True)
        created = api.dataset_create_new(
            str(upload), public=False, quiet=True, convert_to_csv=False
        )
        if created.error:
            raise RuntimeError(created.error)
        flag.write_text(json.dumps({'dataset': dataset}))

    for _ in range(80):
        status = api.dataset_status(dataset)
        print('Dataset', status, flush=True)
        if status.lower() == 'ready':
            break
        if 'error' in status.lower():
            raise RuntimeError('Dataset processing failed')
        time.sleep(10)
    else:
        raise TimeoutError('Retry when Kaggle finishes preparing data')

    if 'kernel' in json.loads(flag.read_text()):
        raise ValueError('Already submitted check Kaggle')
    response = api.kernels_push(str(kernel), acc='NvidiaTeslaT4')
    if response.error:
        raise RuntimeError(response.error)
    print('Notebook', response.url, flush=True)
    flag.write_text(json.dumps({'dataset': dataset, 'kernel': metadata['id'], 'url': response.url}))


def log(message):
    print(datetime.datetime.now().isoformat(timespec='seconds'), message, flush=True)


def checksum(folder):
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()
    }


def retry():
    from kaggle import api

    root = Path(__file__).resolve().parents[1] / 'runs'
    folder = root / 'kaggle-kernel'
    metadata = json.loads((folder / 'kernel-metadata.json').read_text())
    ref = metadata['id']
    if (
        not metadata['is_private']
        or not metadata['enable_gpu']
        or ref.split('/')[0] != api.config_values['username']
    ):
        raise ValueError('Check Kaggle account and notebook settings')

    # Retry same notebook
    initial = checksum(folder)

    def current():
        return next(k.last_run_time for k in api.kernels_list(mine=True) if k.ref == ref)

    saved = current()
    log(f'Waiting to retry {ref}. Last run: {saved}')
    started = time.monotonic()

    for minutes in (20, 60, 180, 360, 720, 1080, 1440):
        time.sleep(max(0, started + minutes * 60 - time.monotonic()))
        if time.monotonic() - started > 25 * 3600:
            break
        try:
            if (
                checksum(folder) != initial
                or current() != saved
                or api.kernels_status(ref).status.name != 'COMPLETE'
            ):
                log('Notebook or run status changed. Stopping.')
                return
        except Exception as exc:
            log(f'Kaggle check failed {type(exc).__name__} retrying')
            continue

        result = api.kernels_push(str(folder), acc='NvidiaTeslaT4')
        if not result.error:
            log(f'Submitted version {result.version_number} at {result.url}')
            return
        if 'account is too new' not in result.error.lower():
            log('Kaggle error check notebook')
            return
        log('This Kaggle account is still too new.')
    log('Retries ended. No new run was confirmed.')


def main():
    parser = argparse.ArgumentParser(description='Build or run a private Kaggle notebook')
    parser.add_argument('user', nargs='?', help='Kaggle username for the notebook')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--export', nargs=2, type=Path, metavar=('RUN', 'DEST'))
    action.add_argument('--submit', action='store_true')
    action.add_argument('--retry', action='store_true')

    args = parser.parse_args()
    if args.user and (args.export or args.submit or args.retry):
        parser.error('Use username only for notebook builds')

    if args.export:
        export(*args.export)
    elif args.submit:
        submit()
    elif args.retry:
        retry()
    else:
        build(args.user)


if __name__ == '__main__':
    main()
