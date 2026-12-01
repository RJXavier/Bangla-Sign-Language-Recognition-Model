"""Helpers for reading a `<split>/<class>/<video>` dataset layout."""
import json
from pathlib import Path

VIDEO_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v'}


def labels_to_number(path):
    """Map each class folder name under `path` to an integer id (sorted)."""
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f'Dataset folder not found: {path}')
    classes = sorted(p.name for p in path.iterdir() if p.is_dir())
    if not classes:
        raise ValueError(f'No class folders found in {path}')
    return {label: i for i, label in enumerate(classes)}


def videos_to_dict(path, labels):
    """
    Return {video_path: class_id} for every video under `path/<class>/`.

    Videos whose class is not in `labels` raise an error, so a test split
    can never silently use a different label mapping from training.
    """
    path = Path(path)
    videos = {}
    for video in sorted(path.rglob('*')):
        if video.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        label = video.parent.name
        if label not in labels:
            raise KeyError(f'Class "{label}" ({video}) is not in the training '
                           f'label map')
        videos[str(video)] = labels[label]
    return videos


def save_labels(labels, file_path):
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)


def load_labels(file_path):
    with open(file_path, encoding='utf-8') as f:
        return json.load(f)
