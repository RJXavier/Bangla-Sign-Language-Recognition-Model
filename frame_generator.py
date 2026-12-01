"""Video loading, frame sampling and augmentation for SignVision."""
import math
from pathlib import Path

import cv2
import keras
import numpy as np

AUGMENTATIONS = ('rotate', 'shift', 'zoom', 'flip', 'brightness')
# The paper (Sec. 3.3) used rotation, flipping and shifting only; brightness
# was deliberately left out. Zoom is available but off by default.
DEFAULT_AUGMENTATIONS = ('rotate', 'shift', 'flip')


# --------------------------------------------------------------------------
# Frame sampling
# --------------------------------------------------------------------------
def get_chunks(items, n):
    """Split `items` into `n` contiguous chunks whose sizes differ by <= 1."""
    k, m = divmod(len(items), n)
    return [items[i * k + min(i, m):(i + 1) * k + min(i + 1, m)]
            for i in range(n)]


def _pick_from_chunks(chunks):
    """Last frame of the first two chunks, first frame of the last two,
    centre frame of the others (biases sampling toward the sign itself)."""
    picks = []
    for i, chunk in enumerate(chunks):
        if i < 2:
            picks.append(chunk[-1])
        elif i >= len(chunks) - 2:
            picks.append(chunk[0])
        else:
            picks.append(chunk[len(chunk) // 2])
    return picks


def sample_frame_indices(n_frames, n_sequence, mode='2'):
    """
    Choose `n_sequence` frame indices from a video with `n_frames` frames.

    mode '1': split the whole video into `n_sequence` chunks and pick one
              frame from each.
    mode '2': split into 12 chunks, drop the first and last (usually no
              signing there), then apply mode '1' to what is left.

    Videos too short for the chosen mode fall back to evenly spaced indices
    (with repeats when there are fewer frames than `n_sequence`).
    """
    if n_frames <= 0:
        raise ValueError('Video has no frames')
    frames = list(range(n_frames))

    if mode == '2' and n_frames >= 12:
        frames = [f for chunk in get_chunks(frames, 12)[1:-1] for f in chunk]
    elif mode not in ('1', '2'):
        raise ValueError(f'Unknown sampling mode: {mode}')

    if len(frames) < n_sequence:
        return np.linspace(frames[0], frames[-1], n_sequence).round() \
            .astype(int).tolist()
    return _pick_from_chunks(get_chunks(frames, n_sequence))


# --------------------------------------------------------------------------
# Video reading and preprocessing
# --------------------------------------------------------------------------
def read_video_frames(path, dim):
    """Read every frame of a video, resized to `dim` (width, height), as RGB
    uint8. Reading sequentially avoids unreliable seeking and frame counts."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f'Cannot open video: {path}')
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, dim, interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames:
        raise IOError(f'No frames could be read from: {path}')
    return frames


def preprocess(frames):
    """uint8 RGB -> float32 in [-1, 1], the range MobileNetV2 was trained on."""
    return frames.astype(np.float32) / 127.5 - 1.0


def load_video_clip(path, dim, n_sequence, sampling_mode='2'):
    """Return a (n_sequence, height, width, 3) uint8 array for one video."""
    frames = read_video_frames(path, dim)
    idx = sample_frame_indices(len(frames), n_sequence, sampling_mode)
    return np.stack([frames[i] for i in idx])


def augment_sequence(sequence, enabled=DEFAULT_AUGMENTATIONS, rng=None):
    """Apply the same random 2-3 transformations to every frame of a clip."""
    rng = rng or np.random.default_rng()
    enabled = list(enabled)
    if not enabled:
        return sequence
    n = min(len(enabled), int(rng.integers(2, 4)))
    chosen = set(rng.choice(enabled, size=n, replace=False))

    h, w = sequence.shape[1:3]
    angle = rng.uniform(-5, 5) if 'rotate' in chosen else 0.0
    scale = rng.uniform(0.8, 1.05) if 'zoom' in chosen else 1.0
    tx = rng.uniform(-0.05, 0.05) * w if 'shift' in chosen else 0.0
    ty = rng.uniform(-0.07, 0.07) * h if 'shift' in chosen else 0.0
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    matrix[:, 2] += (tx, ty)
    brightness = rng.uniform(0.6, 1.3) if 'brightness' in chosen else 1.0

    out = np.empty_like(sequence)
    for i, frame in enumerate(sequence):
        frame = cv2.warpAffine(frame, matrix, (w, h),
                               borderMode=cv2.BORDER_REFLECT)
        if 'flip' in chosen:
            frame = cv2.flip(frame, 1)
        if brightness != 1.0:
            frame = cv2.convertScaleAbs(frame, alpha=brightness)
        out[i] = frame
    return out


# --------------------------------------------------------------------------
# Keras data pipeline
# --------------------------------------------------------------------------
class VideoFrameGenerator(keras.utils.PyDataset):
    """Yields batches of (clips, labels) from a list of video paths."""

    def __init__(self, list_IDs, labels, batch_size=6, dim=(224, 224),
                 n_channels=3, n_sequence=10, shuffle=True, type_gen='train',
                 sampling_mode='2', augmentations=DEFAULT_AUGMENTATIONS,
                 seed=None, **kwargs):
        super().__init__(**kwargs)
        if not list_IDs:
            raise ValueError(f'No videos given to the {type_gen} generator')
        self.list_IDs = list(list_IDs)
        self.labels = labels
        self.batch_size = batch_size
        self.dim = tuple(dim)  # (width, height)
        self.n_channels = n_channels
        self.n_sequence = n_sequence
        self.shuffle = shuffle
        self.type_gen = type_gen
        self.sampling_mode = sampling_mode
        self.augmentations = augmentations if type_gen == 'train' else ()
        self.rng = np.random.default_rng(seed)
        print(f'{type_gen}: {len(self.list_IDs)} videos, '
              f'{len(self)} batches per epoch')
        self.on_epoch_end()

    def __len__(self):
        # Keep the last partial batch so evaluation sees every video.
        return math.ceil(len(self.list_IDs) / self.batch_size)

    def on_epoch_end(self):
        self.indexes = np.arange(len(self.list_IDs))
        if self.shuffle:
            self.rng.shuffle(self.indexes)

    @property
    def ordered_labels(self):
        """Labels in the order batches are produced (useful when shuffle=False)."""
        return np.array([self.labels[self.list_IDs[i]] for i in self.indexes])

    def __getitem__(self, index):
        batch = self.indexes[index * self.batch_size:
                             (index + 1) * self.batch_size]
        width, height = self.dim
        X = np.empty((len(batch), self.n_sequence, height, width,
                      self.n_channels), dtype=np.float32)
        y = np.empty(len(batch), dtype=np.int32)
        for i, k in enumerate(batch):
            path = self.list_IDs[k]
            clip = load_video_clip(path, self.dim, self.n_sequence,
                                   self.sampling_mode)
            if self.augmentations:
                clip = augment_sequence(clip, self.augmentations, self.rng)
            X[i] = preprocess(clip)
            y[i] = self.labels[path]
        return X, y

    def save_frame_sampling(self, index, out_dir='sampling_test'):
        """Debug helper: write the sampled frames of one video as a strip."""
        path = self.list_IDs[index]
        clip = load_video_clip(path, self.dim, self.n_sequence,
                               self.sampling_mode)
        strip = cv2.cvtColor(np.concatenate(list(clip), axis=1),
                             cv2.COLOR_RGB2BGR)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        p = Path(path)
        name = f'{self.type_gen}_{p.parent.name}_{p.stem}.jpg'
        cv2.imwrite(str(out / name), strip)
        return out / name
