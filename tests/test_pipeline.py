import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

from data_utils import labels_to_number, videos_to_dict  # noqa: E402
from frame_generator import (VideoFrameGenerator, augment_sequence,  # noqa: E402
                             sample_frame_indices)
from make_dummy_dataset import main as make_dummy  # noqa: E402


@pytest.mark.parametrize('n_frames', [1, 5, 11, 12, 20, 60, 181])
@pytest.mark.parametrize('mode', ['1', '2'])
def test_sampling_returns_valid_indices(n_frames, mode):
    idx = sample_frame_indices(n_frames, 10, mode)
    assert len(idx) == 10
    assert all(0 <= i < n_frames for i in idx)
    assert idx == sorted(idx)


def test_mode_2_skips_start_and_end():
    idx = sample_frame_indices(120, 10, '2')
    assert min(idx) >= 10 and max(idx) < 110


def test_augmentation_keeps_shape_and_dtype():
    clip = np.random.randint(0, 255, (10, 32, 32, 3), dtype=np.uint8)
    out = augment_sequence(clip, rng=np.random.default_rng(0))
    assert out.shape == clip.shape and out.dtype == np.uint8


@pytest.fixture(scope='module')
def dummy_data(tmp_path_factory):
    out = tmp_path_factory.mktemp('data')
    make_dummy(['--out', str(out), '--per-class', '2', '1', '1'])
    return out


def test_labels_and_generator(dummy_data):
    labels = labels_to_number(dummy_data / 'train')
    assert list(labels) == sorted(labels)
    videos = videos_to_dict(dummy_data / 'train', labels)
    assert len(videos) == 2 * len(labels)

    gen = VideoFrameGenerator(list(videos), videos, batch_size=5, dim=(48, 48),
                              n_sequence=8, shuffle=False)
    assert len(gen) == 3  # last partial batch is kept
    X, y = gen[len(gen) - 1]
    assert X.shape == (2, 8, 48, 48, 3)
    assert X.min() >= -1.0 and X.max() <= 1.0
    assert list(y) == list(gen.ordered_labels[-2:])


def test_unknown_class_is_rejected(dummy_data):
    with pytest.raises(KeyError):
        videos_to_dict(dummy_data / 'test', {'wave': 0})
