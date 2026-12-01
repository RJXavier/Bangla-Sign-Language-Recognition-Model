# SignVision — Gesture Recognition with a CNN-RNN Model

Word-level sign language recognition from RGB video, using a hybrid CNN-RNN
model ("SignVision"): **MobileNetV2** extracts features from each frame and two
stacked **Bidirectional LSTMs** model how they change over time, followed by a
small feed-forward classifier.

This is the code for the SignVision model in the paper
[*Bangla Sign Language Recognition: Comparing Deep Learning Approaches using a
Custom Dataset*](JAIR_Sign_Revised.pdf). The paper also compares I3D and TGCN
models. Those were trained separately in PyTorch and are not part of this repo.
The paper's dataset ("SHOBDO", 200 Bangla Sign Language words) is proprietary
and is not included. A synthetic dataset generator is provided so the whole
pipeline can be run and tested without it.

## Model

![SignVision architecture](docs/figures/signvision_architecture.png)

*Figure 6 from the paper.*

| Stage | Layer | Output shape (10 frames, 224×224) |
|---|---|---|
| Input | 10 sampled RGB frames, scaled to [-1, 1] | (10, 224, 224, 3) |
| CNN | `TimeDistributed(MobileNetV2)` (ImageNet weights) | (10, 7, 7, 1280) |
| | `TimeDistributed(GlobalAveragePooling2D)` | (10, 1280) |
| RNN | `Bidirectional(LSTM(128, return_sequences=True))` | (10, 256) |
| | `BatchNormalization` | (10, 256) |
| | `Bidirectional(LSTM(128))` | (256,) |
| Classifier | `Dense(200, relu)` → `Dropout(0.5)` → `Dense(150, relu)` → `Dropout(0.5)` | (150,) |
| | `Dense(n_classes, softmax)` | (n_classes,) |

**Frame sampling.** Each video is split into 12 equal chunks. The first and
last chunks, where the signer is usually still, are dropped. The rest is split
into 10 chunks and one frame is taken from each. Videos that are too short fall
back to evenly spaced frames.

**Augmentation (training only).** The same random 2–3 transformations are
applied to every frame of a clip. The default set is rotation (±5°), shifting
and horizontal flip, the set used in the paper. Zoom and brightness can be
turned on with `--augment`.

## Project layout

```
models.py                  SignVision model definition
frame_generator.py         video reading, frame sampling, augmentation, Keras data pipeline
data_utils.py              class/label mapping and dataset indexing
train_model.py             training (checkpointing, early stopping, learning curves)
evaluate_model.py          test metrics, per-class report, confusion matrix
tools/make_dummy_dataset.py         synthetic gesture videos for smoke tests
tools/visualize_samples.py          draw sampled frames and augmentations (no model needed)
tools/dataset splitting/k_gloss_splitting.py   build train/val/test folders from a WLASL-style JSON
tests/test_pipeline.py     unit tests (pytest)
```

## Setup

Python 3.10–3.13 and TensorFlow 2.18+ (Keras 3).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Windows, TensorFlow runs on CPU. To train on an NVIDIA GPU, use WSL2 or Linux
with `pip install "tensorflow[and-cuda]"`.

## Dataset layout

```
data/
  train/<class name>/<video>.mp4
  val/<class name>/<video>.mp4
  test/<class name>/<video>.mp4
```

Class ids come from the sorted folder names in `train/` and are saved to
`labels.json` next to the model. Evaluation reuses that file, so the test
labels always match the training labels.

To build this layout from a WLASL-style metadata JSON (a list of
`{"gloss": ..., "instances": [{"video_id": ..., "split": ...}]}`):

```powershell
python "tools/dataset splitting/k_gloss_splitting.py" path\to\all_videos 200 --json aug24_200.json --out data
```

## Training

```powershell
python train_model.py --data data --output-dir runs/bdsl200
```

Useful options (`python train_model.py -h` lists them all):

| Option | Default | Notes |
|---|---|---|
| `--img-size` | 224 | frame size fed to MobileNetV2 |
| `--frames` | 10 | frames sampled per video |
| `--batch-size` | 6 | |
| `--epochs` | 100 | upper limit; early stopping usually ends sooner |
| `--lr` | 1e-4 | the paper's Table 2 lists 1e-3 |
| `--patience` | 15 | early stopping: epochs without a `val_accuracy` gain |
| `--freeze-backbone` | off | train only the LSTM and dense layers (much faster) |
| `--weights` | imagenet | `none` to train MobileNetV2 from scratch |
| `--augment` | rotate shift flip | any of `rotate shift zoom flip brightness`, or none |

Training saves the following to `--output-dir`:
- `best_model.keras`: checkpoint with the best validation accuracy
- `labels.json`, `config.json`
- `history.csv` and `learning_curves.png`

Early stopping restores the best weights when it ends training.

## Evaluation

```powershell
python evaluate_model.py --run-dir runs/bdsl200 --data data
```

Every test video is evaluated, including the last partial batch. The script
writes these files to `<run-dir>/eval_test/`:

| File | Contents |
|---|---|
| `metrics.json` | accuracy, top-k accuracy, precision / recall / F1 (macro and weighted) |
| `classification_report.csv` | per-class precision, recall, F1, support |
| `confusion_matrix.csv` / `.png` | counts, and a plot normalised per true class |
| `predictions.csv` | predicted class and confidence for every video |

## Smoke test on synthetic data

`tools/make_dummy_dataset.py` writes short videos of a coloured "hand" making
six different motions:
- wave
- circle
- swipe up
- swipe down
- swipe right
- zig-zag

Background, colour, size, position, speed and the still frames at either end
are all random. The classes differ only in how the hand moves, so the model
has to use the LSTM's temporal modelling to tell them apart.

None of the outputs below need a trained model.

```powershell
python tools/make_dummy_dataset.py --out data_dummy      # 6 classes, 16/4/6 videos each
python tools/visualize_samples.py --data data_dummy/train --out docs/figures
python -m pytest -v tests
```

**Frame sampling.** These are the 10 frames the model sees for one video of
each class. The still frames at the start and end are skipped, and the motion
is spread evenly across the 10 frames.

![Frame sampling on synthetic videos](docs/figures/frame_sampling.png)

**Augmentation.** One random transform is applied identically to all frames,
so the motion stays consistent within a clip. This example uses every
available augmentation. Training uses only rotate, shift and flip unless told
otherwise.

![Augmentation examples](docs/figures/augmentation.png)

**Unit tests** (Python 3.13.14, TensorFlow 2.22, Keras 3.15):

```
tests/test_pipeline.py::test_sampling_returns_valid_indices[1-1] PASSED  [  5%]
...                                       (14 sampling cases: modes 1/2 × 1–181 frames)
tests/test_pipeline.py::test_mode_2_skips_start_and_end PASSED           [ 83%]
tests/test_pipeline.py::test_augmentation_keeps_shape_and_dtype PASSED   [ 88%]
tests/test_pipeline.py::test_labels_and_generator PASSED                 [ 94%]
tests/test_pipeline.py::test_unknown_class_is_rejected PASSED            [100%]

============================= 18 passed in 8.65s ==============================
```

**Model summary** (10 frames, 224×224, 200 classes):

```
Model: "SignVision"
 frames (InputLayer)                        (None, 10, 224, 224, 3)
 mobilenetv2 (TimeDistributed)              (None, 10, 7, 7, 1280)
 frame_pooling (TimeDistributed)            (None, 10, 1280)
 bilstm_1 (Bidirectional)                   (None, 10, 256)
 batch_normalization (BatchNormalization)   (None, 10, 256)
 bilstm_2 (Bidirectional)                   (None, 256)
 dense (Dense)                              (None, 200)
 dropout (Dropout)                          (None, 200)
 dense_1 (Dense)                            (None, 150)
 dropout_1 (Dropout)                        (None, 150)
 predictions (Dense)                        (None, 200)
 Total params: 4,207,814 (16.05 MB)
 Trainable params: 4,173,190 (15.92 MB)
 Non-trainable params: 34,624 (135.25 KB)
```

To train on the synthetic data as an end-to-end check, add
`--freeze-backbone --img-size 128` so it runs quickly on a CPU:

```powershell
python train_model.py --data data_dummy --output-dir runs/dummy --img-size 128 --freeze-backbone --batch-size 8 --epochs 40 --patience 10 --lr 1e-3
python evaluate_model.py --run-dir runs/dummy --data data_dummy
```

## Results reported in the paper

On the 200-word SHOBDO dataset (4 signers, augmented to 24 videos per word,
80/10/10 split), the paper reports:

| Model | 100 words | 200 words |
|---|---|---|
| I3D | 0.69 | 0.58 |
| TGCN | 0.79 | 0.67 |
| **SignVision** | **0.93** | **0.85** |

![Learning curves from the paper](docs/figures/paper_learning_curves.png)

*Figure 9 from the paper: SignVision learning curves on the 100- and 200-word
subsets. Top row: non-augmented data (200 epochs). Bottom row: augmented data
(100 epochs).*

Caveats when comparing:
- The paper's augmented copies were made *before* the train/val/test split.
  Variants of the same recording can therefore end up in both train and test.
- The TGCN figures in the paper's comparison table are validation accuracies.
  The SignVision figures are test accuracies.

<details>
<summary>Overall pipeline from the paper (all three models)</summary>

![Methodology flowchart](docs/figures/methodology_flowchart.png)

</details>

## Changes from the original code

- Ported from TensorFlow 2.3 / Python 3.8 to TensorFlow 2.18+ / Keras 3 /
  Python 3.13, with a minimal `requirements.txt`.
- All settings are command-line options; hard-coded `E:\slproject` paths and
  Windows-only path handling are gone.
- **Fixed:**
  - Frames were fed as BGR and scaled to [0, 1]. They are now RGB in [-1, 1],
    as MobileNetV2 expects.
  - The class list depended on path depth.
  - Evaluation rebuilt the label map from the test folder.
  - Unreadable frames crashed `cv2.resize`.
  - Short videos crashed frame sampling.
  - The last partial batch was silently skipped.
- **Augmentation:** the default now matches the paper (rotate, shift, flip;
  no brightness). It is implemented with OpenCV, since `ImageDataGenerator` is
  deprecated.
- **Added:**
  - Early stopping on validation accuracy, with checkpoints chosen on
    validation accuracy.
  - Precision, recall, F1, top-k accuracy, a per-class report and a confusion
    matrix.
  - A synthetic dataset generator, a sample visualiser and unit tests.
- **Splitting tool:** it no longer deletes an existing output folder unless
  `--overwrite` is passed, and it reports missing videos.

## License

See [LICENSE](LICENSE).
