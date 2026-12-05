
import numpy as np
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score
)


def evaluate_model(model, X, y, cv, groups=None):

    metrics = {
        'accuracy': accuracy_score,
        'recall': recall_score,
        'precision': precision_score,
        'f1': f1_score
    }

    scores = {
        f'{metric}_{split}': []
        for metric in metrics
        for split in ['train', 'test']
    }

    for train_idx, test_idx in cv.split(X, y, groups=groups):

        model_fold = clone(model)

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model_fold.fit(X_train, y_train)

        y_pred_train = model_fold.predict(X_train)
        y_pred_test = model_fold.predict(X_test)

        for metric, func in metrics.items():

            if metric == 'accuracy':
                train_score = func(y_train, y_pred_train)
                test_score = func(y_test, y_pred_test)
            else:
                train_score = func(
                    y_train, y_pred_train,
                    average='macro', zero_division=0
                )
                test_score = func(
                    y_test, y_pred_test,
                    average='macro', zero_division=0
                )

            scores[f'{metric}_train'].append(train_score)
            scores[f'{metric}_test'].append(test_score)

    return scores


def plot_cv_scores(scores):

    metrics = ['accuracy', 'recall', 'precision', 'f1']

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)

    axes = axes.flatten()
    folds = np.arange(1, len(scores['f1_train']) + 1)

    for ax, metric in zip(axes, metrics):

        ax.plot(folds, scores[f'{metric}_train'],
                marker='o', linewidth=2, label='Train')

        ax.plot(folds, scores[f'{metric}_test'],
                marker='s', linewidth=2, label='Validation')

        ax.set_title(metric.capitalize())
        ax.set_xlabel('CV Fold')
        ax.set_ylabel('Score')
        ax.set_xticks(folds)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle('Training vs Validation Performance Across CV Folds')
    plt.tight_layout()
    plt.show()


def summarize_scores(scores):

    summary = {}

    for metric in ['accuracy', 'recall', 'precision', 'f1']:
        for split in ['train', 'test']:

            values = scores[f'{metric}_{split}']

            summary[f'{metric}_{split}'] = (
                f'{np.mean(values):.4f} '
                f'(± {np.std(values):.4f})'
            )

    return summary


if __name__ == "__main__":

    print("Model evaluation module")
