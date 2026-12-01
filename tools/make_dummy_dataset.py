"""Generate a small synthetic gesture dataset for smoke-testing the pipeline.

Each class is a different motion of a coloured "hand" blob (wave, circle,
swipe, ...). Videos get random backgrounds, colours, sizes, speeds and a few
still frames before and after the gesture, so the model has to use motion
rather than appearance.

Usage:
    python tools/make_dummy_dataset.py --out data_dummy
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

GESTURES = {
    'wave':       lambda t: (0.5 + 0.3 * np.sin(4 * np.pi * t), 0.35),
    'circle':     lambda t: (0.5 + 0.28 * np.cos(2 * np.pi * t),
                             0.5 + 0.28 * np.sin(2 * np.pi * t)),
    'swipe_up':   lambda t: (0.5, 0.85 - 0.7 * t),
    'swipe_down': lambda t: (0.5, 0.15 + 0.7 * t),
    'swipe_right': lambda t: (0.15 + 0.7 * t, 0.5),
    'zigzag':     lambda t: (0.15 + 0.7 * t,
                             0.5 + 0.25 * np.sign(np.sin(6 * np.pi * t)) *
                             (2 * abs((3 * t) % 1 - 0.5))),
}


def make_video(path, gesture, rng, size=128, fps=30):
    n_move = int(rng.integers(30, 60))
    n_pre, n_post = rng.integers(3, 10, size=2)
    bg = rng.integers(0, 120, size=3).tolist()
    colour = rng.integers(140, 256, size=3).tolist()
    radius = int(rng.integers(size // 14, size // 8))
    jitter = rng.uniform(-0.06, 0.06, size=2)
    noise = rng.integers(0, 25, size=(size, size, 3), dtype=np.uint8)

    ts = np.concatenate([np.zeros(n_pre), np.linspace(0, 1, n_move),
                         np.ones(n_post)])
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'),
                             fps, (size, size))
    for t in ts:
        frame = np.full((size, size, 3), bg, np.uint8)
        frame = cv2.add(frame, noise)
        x, y = GESTURES[gesture](t)
        centre = (int((x + jitter[0]) * size), int((y + jitter[1]) * size))
        cv2.circle(frame, centre, radius, colour, -1, cv2.LINE_AA)
        # a "forearm" so the blob looks attached to something
        cv2.line(frame, centre, (centre[0], size), colour, max(2, radius // 2))
        writer.write(frame)
    writer.release()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=Path('data_dummy'))
    p.add_argument('--per-class', type=int, nargs=3, default=[16, 4, 6],
                   metavar=('TRAIN', 'VAL', 'TEST'))
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    total = 0
    for split, count in zip(('train', 'val', 'test'), args.per_class):
        for gesture in GESTURES:
            folder = args.out / split / gesture
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                make_video(folder / f'{gesture}_{i:03d}.mp4', gesture, rng)
                total += 1
    print(f'Wrote {total} videos ({len(GESTURES)} classes) to {args.out}')


if __name__ == '__main__':
    main()
