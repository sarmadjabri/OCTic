import argparse
from pathlib import Path

import torch

from . import SOURCE
from .data import prepare
from .experiment import evaluate, report, train, workflow


def main():
    parser = argparse.ArgumentParser(
        prog='python -m octic',
        description='Four-class clean training and paired speckle experiment',
    )
    sub = parser.add_subparsers(dest='command', required=True)

    prep = sub.add_parser('prepare', help='Audit splits and freeze manifest')
    prep.add_argument('--data', type=Path, required=True)
    prep.add_argument('--out', type=Path, required=True)
    prep.add_argument('--source', default=SOURCE, help='Dataset URL/version for the audit trail')
    prep.add_argument(
        '--exclude-conflicts',
        action='store_true',
        help='Skip every copy of images with conflicting labels',
    )

    split = sub.add_parser('resplit', help='Group a cleaned dataset by patient for a new run')
    split.add_argument('--manifest', type=Path, required=True)
    split.add_argument('--out', type=Path, required=True)
    split.add_argument(
        '--patient-csv', type=Path, help='Use a patient CSV instead of OCT filenames'
    )

    fit = sub.add_parser('train', help='Train from scratch')
    fit.add_argument('--manifest', type=Path, required=True)
    fit.add_argument('--model', choices=('resnet18', 'vit_b_16'), required=True)
    fit.add_argument('--out', type=Path, required=True)
    fit.add_argument('--microbatch', type=int, default=32)
    fit.add_argument(
        '--resumable', action='store_true', help='Save or resume CPU training snapshots'
    )
    fit.add_argument(
        '--resume-on-cpu', action='store_true', help='Continue a CUDA snapshot on CPU with --resumable'
    )

    test = sub.add_parser(
        'evaluate', help='Test both best checkpoints on 21 paired conditions'
    )
    test.add_argument('--manifest', type=Path, required=True)
    test.add_argument('--resnet', type=Path, required=True)
    test.add_argument('--vit', type=Path, required=True)
    test.add_argument('--out', type=Path, required=True)
    test.add_argument('--batch-size', type=int, default=32)

    flow = sub.add_parser(
        'workflow', help='Prepare and train both models, then review before testing'
    )
    flow.add_argument('--data', type=Path, required=True)
    flow.add_argument('--out', type=Path, required=True)
    flow.add_argument('--microbatch', type=int, default=8)
    flow.add_argument(
        '--finish-after-review',
        action='store_true',
        help='Confirm validation review and run all test conditions',
    )
    for command in (prep, flow):
        command.add_argument(
            '--patient-csv',
            type=Path,
            help='Verify disjoint patients during preparation using image_id,patient_id',
        )
    for command in (fit, test, flow):
        command.add_argument(
            '--device',
            choices=('cpu', 'cuda'),
            default='cuda' if torch.cuda.is_available() else 'cpu',
        )

    graphs = sub.add_parser(
        'report', help='Regenerate tables and figures from completed evaluation'
    )
    graphs.add_argument('--results', type=Path, required=True)

    confidence = sub.add_parser(
        'confidence', help='Explore confidence cutoffs on paired predictions'
    )
    confidence.add_argument('--results', type=Path, required=True)

    args = parser.parse_args()
    if getattr(args, 'device', None) == 'cuda' and not torch.cuda.is_available():
        parser.error('No CUDA GPU use --device cpu')

    try:
        if args.command == 'workflow':
            workflow(
                args.data,
                args.out,
                SOURCE,
                args.microbatch,
                args.device,
                args.finish_after_review,
                args.patient_csv,
            )
        elif args.command == 'prepare':
            prepare(args.data, args.out, args.source, args.patient_csv, args.exclude_conflicts)
        elif args.command == 'resplit':
            from .data import resplit

            resplit(args.manifest, args.out, args.patient_csv)
        elif args.command == 'train':
            train(
                args.manifest,
                args.model,
                args.out,
                args.microbatch,
                args.device,
                snapshots=args.resumable,
                resume=args.resumable,
                resume_on_cpu=args.resume_on_cpu,
            )
        elif args.command == 'evaluate':
            evaluate(args.manifest, [args.resnet, args.vit], args.out, args.batch_size, args.device)
        elif args.command == 'confidence':
            from .experiment import confidence_report

            confidence_report(args.results)
        else:
            report(args.results)
    except (ValueError, OSError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
