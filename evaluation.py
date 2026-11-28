from time import perf_counter

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, log_loss, roc_auc_score


def rates(matrix):
    correct = np.diag(matrix)
    actual = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    precision = correct / np.maximum(predicted, 1)
    recall = correct / np.maximum(actual, 1)
    f1 = 2 * correct / np.maximum(actual + predicted, 1)
    return {
        "accuracy": correct.sum() / matrix.sum(),
        "balanced_accuracy": recall.mean(),
        "macro_precision": precision.mean(),
        "macro_recall": recall.mean(),
        "macro_f1": f1.mean(),
        "weighted_f1": np.average(f1, weights=actual),
        "per_class_f1": f1.tolist(),
    }


def evaluate(y, probabilities):
    labels = np.arange(probabilities.shape[1])
    predicted = probabilities.argmax(axis=1)
    matrix = confusion_matrix(y, predicted, labels=labels)
    return {
        **rates(matrix),
        "roc_auc_ovr_macro": roc_auc_score(y, probabilities, multi_class="ovr", average="macro"),
        "log_loss": log_loss(y, probabilities, labels=labels),
        "confusion_matrix": matrix.tolist(),
    }


def summarize(y, predictions, fit_times, inference_times, search_time):
    records = [evaluate(y, proba) for proba in predictions]
    keys = [key for key in records[0] if key != "confusion_matrix"]
    representative = predictions[0].argmax(axis=1)
    counts = np.asarray(records[0]["confusion_matrix"])
    rng = np.random.default_rng(42)
    metrics = [rates(draw.reshape(counts.shape))
               for draw in rng.multinomial(len(y), counts.ravel() / len(y), size=1000)]
    return {
        "mean": {key: np.mean([r[key] for r in records], axis=0).tolist() for key in keys},
        "std": {key: np.std([r[key] for r in records], axis=0, ddof=1).tolist() for key in keys},
        "first_seed": records[0],
        "first_seed_ci95": {key: np.quantile([r[key] for r in metrics], [.025, .975]).tolist()
                            for key in ("accuracy", "macro_f1")},
        "search_seconds": search_time,
        "fit_seconds": float(np.mean(fit_times)),
        "inference_ms_per_sample": 1000 * float(np.mean(inference_times)) / len(representative),
    }


def timed(call, *args):
    start = perf_counter()
    result = call(*args)
    return result, perf_counter() - start


def mcnemar(y, left, right):
    a = left.argmax(axis=1) == y
    b = right.argmax(axis=1) == y
    left_only, right_only = int((a & ~b).sum()), int((b & ~a).sum())
    return {"left_only": left_only, "right_only": right_only,
            "p_value": binomtest(left_only, left_only + right_only, .5).pvalue
            if left_only + right_only else 1.0}
