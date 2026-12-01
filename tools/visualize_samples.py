"""Draw the frames the pipeline feeds to the model (no model or training needed).

Writes two images:
  frame_sampling.png  one row per class: the 10 frames sampled from a video
  augmentation.png    one clip shown raw and with a few random augmentations

Usage:
    python tools/visualize_samples.py --data data_dummy/train --out docs/figures
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_utils import labels_to_number, videos_to_dict  # noqa: E402
from frame_generator import (AUGMENTATIONS, augment_sequence,  # noqa: E402
                             load_video_clip, read_video_frames,
                             sample_frame_indices)

PAD = 4
LABEL_W = 175
BG = (255, 255, 255)


def labelled_row(frames, text):
    strip = np.concatenate([cv2.copyMakeBorder(f, PAD, PAD, PAD, PAD,
                                               cv2.BORDER_CONSTANT, value=BG)
                            for f in frames], axis=1)
    label = np.full((strip.shape[0], LABEL_W, 3), 255, np.uint8)
    cv2.putText(label, text, (8, strip.shape[0] // 2 + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    return np.concatenate([label, strip], axis=1)


def header(width, text):
    bar = np.full((34, width, 3), 255, np.uint8)
    cv2.putText(bar, text, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (30, 30, 30), 1, cv2.LINE_AA)
    return bar


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path('data_dummy/train'))
    p.add_argument('--out', type=Path, default=Path('docs/figures'))
    p.add_argument('--size', type=int, default=96)
    p.add_argument('--frames', type=int, default=10)
    p.add_argument('--seed', type=int, default=3)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    dim = (args.size, args.size)

    labels = labels_to_number(args.data)
    videos = videos_to_dict(args.data, labels)
    first_per_class = {}
    for path, label in videos.items():
        first_per_class.setdefault(label, path)

    # 1. frame sampling, one row per class
    rows = []
    for label_id, path in sorted(first_per_class.items()):
        name = Path(path).parent.name
        n = len(read_video_frames(path, dim))
        idx = sample_frame_indices(n, args.frames)
        clip = load_video_clip(path, dim, args.frames)
        rows.append(labelled_row(list(clip), f'{name} ({n}f)'))
        print(f'{name:<12} {n:>3} frames -> sampled {idx}')
    grid = np.concatenate(rows, axis=0)
    grid = np.concatenate([header(grid.shape[1],
                                  f'{args.frames} frames sampled per video '
                                  '(sampling mode 2: first/last 1/12 dropped)'),
                           grid], axis=0)
    cv2.imwrite(str(args.out / 'frame_sampling.png'),
                cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))

    # 2. augmentation: same clip, raw and augmented
    path = first_per_class[sorted(first_per_class)[1]]
    clip = load_video_clip(path, dim, args.frames)
    rng = np.random.default_rng(args.seed)
    rows = [labelled_row(list(clip), 'original')]
    for i in range(3):
        aug = augment_sequence(clip, AUGMENTATIONS, rng)
        rows.append(labelled_row(list(aug), f'augmented #{i + 1}'))
    grid = np.concatenate(rows, axis=0)
    grid = np.concatenate([header(grid.shape[1],
                                  'Same random transform applied to every '
                                  'frame of a clip'), grid], axis=0)
    cv2.imwrite(str(args.out / 'augmentation.png'),
                cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(f'Wrote frame_sampling.png and augmentation.png to {args.out}')


if __name__ == '__main__':
    main()
