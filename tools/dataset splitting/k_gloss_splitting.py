"""Copy the first K glosses of a dataset into a train/val/test folder layout.

The metadata JSON uses the WLASL format: a list of glosses, each with
`gloss` (class name) and `instances` (videos with `video_id` and `split`).

Usage:
    python k_gloss_splitting.py VIDEO_DIR K --json splits.json [--out DIR]

    VIDEO_DIR  folder holding every video as <video_id>.mp4
    K          number of glosses to keep (taken in JSON order)
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
from tqdm import tqdm

SPLITS = ('train', 'val', 'test')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('video_dir', type=Path)
    p.add_argument('glosses', type=int)
    p.add_argument('--json', type=Path, default=Path('aug24_200.json'),
                   help='metadata file (default: aug24_200.json)')
    p.add_argument('--out', type=Path,
                   help='output folder (default: ./BDSL<K>)')
    p.add_argument('--ext', default='.mp4', help='video file extension')
    p.add_argument('--overwrite', action='store_true',
                   help='replace the output folder if it already exists')
    return p.parse_args(argv)


def select_videos(metadata, glosses):
    """Return [(video_id, split, gloss)] for the first `glosses` glosses."""
    videos = []
    for entry in metadata[:glosses]:
        for inst in entry['instances']:
            if inst['split'] not in SPLITS:
                raise ValueError(f"Unknown split {inst['split']!r} for "
                                 f"video {inst['video_id']}")
            videos.append((str(inst['video_id']), inst['split'], entry['gloss']))
    return videos


def copy_videos(videos, video_dir, out, ext):
    missing = []
    for video_id, split, gloss in tqdm(videos, desc='Copying'):
        src = video_dir / f'{video_id}{ext}'
        if not src.exists():
            missing.append(src)
            continue
        dst = out / split / gloss
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst / src.name)
    return missing


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return path.name, (frames / fps if fps else 0.0), frames


def show_info(out):
    counts = {s: sum(1 for p in (out / s).rglob('*') if p.is_file())
              for s in SPLITS}
    total = sum(counts.values()) or 1
    print('\nDataset summary:')
    print(f'Total videos: {total}')
    for s in SPLITS:
        print(f'  {s:<5} {counts[s]:>6}  ({counts[s] / total:.0%})')

    infos = sorted((video_info(p) for p in tqdm(list(out.rglob('*.*')),
                                                 desc='Reading metadata')),
                   key=lambda x: x[1])
    if infos:
        print(f'Shortest: {infos[0][0]} - {infos[0][1]:.2f}s, {infos[0][2]} frames')
        print(f'Longest:  {infos[-1][0]} - {infos[-1][1]:.2f}s, {infos[-1][2]} frames')


def main(argv=None):
    args = parse_args(argv)
    metadata = json.loads(args.json.read_text(encoding='utf-8'))
    if not 1 <= args.glosses <= len(metadata):
        sys.exit(f'glosses must be between 1 and {len(metadata)}')

    out = args.out or Path(f'BDSL{args.glosses}')
    if out.exists():
        if not args.overwrite:
            sys.exit(f'{out} already exists; pass --overwrite to replace it')
        shutil.rmtree(out)
    for split in SPLITS:  # create every class folder, even if empty
        for entry in metadata[:args.glosses]:
            (out / split / entry['gloss']).mkdir(parents=True, exist_ok=True)

    videos = select_videos(metadata, args.glosses)
    missing = copy_videos(videos, args.video_dir, out, args.ext)
    if missing:
        print(f'\nWarning: {len(missing)} videos listed in the JSON were not '
              f'found, e.g. {missing[0]}')
    show_info(out)


if __name__ == '__main__':
    main()
