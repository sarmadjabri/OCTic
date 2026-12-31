import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from octic.data import gray_image, speckle


def main():
    parser = argparse.ArgumentParser(description='Preview speckle noise on one scan')
    parser.add_argument('image', type=Path)
    parser.add_argument('output', type=Path, help='Output PNG preview')
    parser.add_argument('--sigma', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=101)
    args = parser.parse_args()

    if args.sigma < 0 or not np.isfinite(args.sigma):
        parser.error('Noise level must be finite and nonnegative')
    if args.seed < 0:
        parser.error('Seed must be nonnegative')

    try:
        # Protect input aliases/refs
        if args.output.exists() and args.image.samefile(args.output):
            parser.error('Choose a separate preview file')

        gray = gray_image(args.image)
        noisy = speckle(
            gray, args.sigma, np.random.default_rng(args.seed).standard_normal(gray.shape)
        )

        args.output.parent.mkdir(parents=True, exist_ok=True)
        # Round preview pixels
        Image.fromarray(np.rint(noisy * 255).astype(np.uint8)).save(args.output, format='PNG')
    except OSError as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
