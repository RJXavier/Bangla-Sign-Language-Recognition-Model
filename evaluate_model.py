"""Evaluate a trained SignVision model on the test split.

Reports accuracy, top-k accuracy, precision, recall and F1 (macro and
weighted), a per-class report and a confusion matrix.

Example:
    python evaluate_model.py --run-dir runs/bdsl200 --data data
"""
import argparse
import json
from pathlib import Path

import keras
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support,
                             top_k_accuracy_score)

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from data_utils import load_labels, videos_to_dict  # noqa: E402
from frame_generator import VideoFrameGenerator  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', default='runs/latest',
                   help='folder written by train_model.py')
    p.add_argument('--model', help='model file (default: <run-dir>/best_model.keras)')
    p.add_argument('--data', default='data', help='folder containing test/')
    p.add_argument('--split', default='test')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--top-k', type=int, default=5)
    return p.parse_args(argv)


def plot_confusion_matrix(cm, class_names, out_file):
    n = len(class_names)
    with np.errstate(invalid='ignore', divide='ignore'):
        norm = np.nan_to_num(cm / cm.sum(axis=1, keepdims=True))
    size = min(max(6, n * 0.45), 30)
    fig, ax = plt.subplots(figsize=(size + 1.5, size))
    im = ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                 label='fraction of true class')
    if n <= 40:
        ax.set_xticks(range(n), class_names, rotation=90)
        ax.set_yticks(range(n), class_names)
        if n <= 20:
            for i in range(n):
                for j in range(n):
                    if cm[i, j]:
                        ax.text(j, i, cm[i, j], ha='center', va='center',
                                color='white' if norm[i, j] > 0.5 else 'black')
    ax.set_xlabel('Predicted label')
    ax.set_ylabel('True label')
    ax.set_title('Confusion matrix')
    fig.tight_layout()
    fig.savefig(out_file, dpi=120)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    run = Path(args.run_dir)
    labels = load_labels(run / 'labels.json')  # same mapping as training
    config = json.loads((run / 'config.json').read_text())
    class_names = [name for name, _ in sorted(labels.items(), key=lambda kv: kv[1])]

    model = keras.models.load_model(args.model or run / 'best_model.keras')

    videos = videos_to_dict(Path(args.data) / args.split, labels)
    gen = VideoFrameGenerator(list(videos), videos,
                              batch_size=args.batch_size,
                              dim=(config['img_size'], config['img_size']),
                              n_sequence=config['frames'],
                              sampling_mode=config['sampling_mode'],
                              shuffle=False, type_gen=args.split)

    probs = model.predict(gen, verbose=1)
    y_true = gen.ordered_labels
    y_pred = probs.argmax(axis=1)
    all_ids = list(range(len(class_names)))

    k = min(args.top_k, len(class_names) - 1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=all_ids, average='macro', zero_division=0)
    w_precision, w_recall, w_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=all_ids, average='weighted', zero_division=0)
    metrics = {
        'videos': int(len(y_true)),
        'classes': len(class_names),
        'accuracy': accuracy_score(y_true, y_pred),
        f'top_{k}_accuracy': top_k_accuracy_score(y_true, probs, k=k,
                                                  labels=all_ids),
        'precision_macro': precision, 'recall_macro': recall, 'f1_macro': f1,
        'precision_weighted': w_precision, 'recall_weighted': w_recall,
        'f1_weighted': w_f1,
    }

    out = run / f'eval_{args.split}'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))

    report = classification_report(y_true, y_pred, labels=all_ids,
                                   target_names=class_names, zero_division=0,
                                   output_dict=True)
    pd.DataFrame(report).T.to_csv(out / 'classification_report.csv')

    cm = confusion_matrix(y_true, y_pred, labels=all_ids)
    pd.DataFrame(cm, index=class_names, columns=class_names) \
        .to_csv(out / 'confusion_matrix.csv')
    plot_confusion_matrix(cm, class_names, out / 'confusion_matrix.png')

    pd.DataFrame({'video': [gen.list_IDs[i] for i in gen.indexes],
                  'true': [class_names[i] for i in y_true],
                  'predicted': [class_names[i] for i in y_pred],
                  'confidence': probs.max(axis=1)}) \
        .to_csv(out / 'predictions.csv', index=False)

    print('\n' + classification_report(y_true, y_pred, labels=all_ids,
                                       target_names=class_names,
                                       zero_division=0, digits=3))
    print(f'{"Metric":<22}Value')
    for name, value in metrics.items():
        print(f'{name:<22}{value:.4f}' if isinstance(value, float)
              else f'{name:<22}{value}')
    print(f'\nSaved metrics, report and confusion matrix to {out}')


if __name__ == '__main__':
    main()
