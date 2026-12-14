import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from models.features import rowwise_cosine, rowwise_dot


def text_similarity(tfidf, text_vectors, a, b):
    lexical = rowwise_dot(tfidf, tfidf, a, b)
    semantic = rowwise_cosine(text_vectors, a, b)
    return lexical, semantic


def label_thresholds(tfidf, text_vectors, quantile=0.995, n_pairs=200_000, seed=42):
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, tfidf.shape[0], (2, n_pairs))
    a, b = a[a != b], b[a != b]
    lexical, semantic = text_similarity(tfidf, text_vectors, a, b)
    return np.quantile(lexical, quantile), np.quantile(semantic, quantile)


def train_relevance(X_train, y_train, X_valid, y_valid, seed=42):
    model = CatBoostClassifier(
        iterations=1200, depth=6, learning_rate=0.05, loss_function="Logloss", eval_metric="AUC",
        l2_leaf_reg=5, random_seed=seed, thread_count=-1, allow_writing_files=False,
    )
    return model.fit(X_train, y_train, eval_set=(X_valid, y_valid), early_stopping_rounds=80, verbose=False)


def threshold_curve(labels, scores):
    y, p = np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)
    order = np.argsort(-p, kind="stable")
    y, p = y[order], p[order]
    ends = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    kept = ends + 1
    positive = np.cumsum(y)[ends]
    precision, recall = positive / kept, positive / max(1, y.sum())
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(precision), where=precision + recall > 0)
    return pd.DataFrame({"threshold": p[ends], "kept": kept, "precision": precision, "recall": recall, "f1": f1})
