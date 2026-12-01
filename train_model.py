"""Train SignVision on a `<data>/{train,val}/<class>/<video>` dataset.

Example:
    python train_model.py --data data --output-dir runs/bdsl200
"""
import argparse
import json
from pathlib import Path

import keras
import matplotlib
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from data_utils import labels_to_number, save_labels, videos_to_dict  # noqa: E402
from frame_generator import (AUGMENTATIONS, DEFAULT_AUGMENTATIONS,  # noqa: E402
                             VideoFrameGenerator)
from models import create_model_BDslr  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', default='data',
                   help='folder containing train/ and val/ (default: data)')
    p.add_argument('--output-dir', default='runs/latest',
                   help='where the model, labels, logs and plots are saved')
    p.add_argument('--img-size', type=int, default=224)
    p.add_argument('--frames', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=6)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--lr', type=float, default=1e-4,
                   help='Adam learning rate (paper Table 2 lists 1e-3)')
    p.add_argument('--patience', type=int, default=15,
                   help='early stopping: epochs without val_accuracy gain')
    p.add_argument('--weights', default='imagenet',
                   help="MobileNetV2 weights: 'imagenet' or 'none'")
    p.add_argument('--freeze-backbone', action='store_true',
                   help='do not fine-tune MobileNetV2 (faster, less memory)')
    p.add_argument('--dense-units', type=int, nargs='+', default=[200, 150])
    p.add_argument('--dropout', type=float, default=0.5)
    p.add_argument('--augment', nargs='*', default=list(DEFAULT_AUGMENTATIONS),
                   choices=AUGMENTATIONS,
                   help='augmentations for training clips (pass none to disable)')
    p.add_argument('--sampling-mode', choices=['1', '2'], default='2')
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args(argv)


def plot_history(history, out_file):
    df = pd.DataFrame(history)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    df[['loss', 'val_loss']].plot(ax=ax1, title='Loss')
    df[['accuracy', 'val_accuracy']].plot(ax=ax2, title='Accuracy')
    ax2.set_ylim(0, 1.02)
    for ax in (ax1, ax2):
        ax.set_xlabel('epoch')
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_file, dpi=120)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    keras.utils.set_random_seed(args.seed)
    data = Path(args.data)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Labels come from the training folders and are saved for evaluation.
    labels = labels_to_number(data / 'train')
    save_labels(labels, out / 'labels.json')
    print(f'{len(labels)} classes')

    train_videos = videos_to_dict(data / 'train', labels)
    val_videos = videos_to_dict(data / 'val', labels)

    dim = (args.img_size, args.img_size)
    common = dict(batch_size=args.batch_size, dim=dim,
                  n_sequence=args.frames, sampling_mode=args.sampling_mode)
    train_gen = VideoFrameGenerator(list(train_videos), train_videos,
                                    shuffle=True, type_gen='train',
                                    augmentations=args.augment,
                                    seed=args.seed, **common)
    val_gen = VideoFrameGenerator(list(val_videos), val_videos,
                                  shuffle=False, type_gen='val', **common)

    weights = None if args.weights.lower() == 'none' else args.weights
    model = create_model_BDslr(args.frames, args.img_size, args.img_size, 3,
                               len(labels), weights=weights,
                               dense_units=args.dense_units,
                               dropout=args.dropout,
                               train_backbone=not args.freeze_backbone)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=args.lr),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    model.summary()

    with open(out / 'config.json', 'w') as f:
        json.dump(vars(args), f, indent=2)

    callbacks = [
        keras.callbacks.ModelCheckpoint(out / 'best_model.keras',
                                        monitor='val_accuracy', mode='max',
                                        save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor='val_accuracy', mode='max',
                                      patience=args.patience,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.CSVLogger(out / 'history.csv'),
    ]

    history = model.fit(train_gen, validation_data=val_gen,
                        epochs=args.epochs, callbacks=callbacks)

    plot_history(history.history, out / 'learning_curves.png')
    best = max(history.history['val_accuracy'])
    print(f'\nBest val_accuracy: {best:.4f}')
    print(f'Saved model, labels, history and plots to {out}')


if __name__ == '__main__':
    main()
