import re

import numpy as np
import pandas as pd

from models.i2i import normalize_rows

RELEVANCE_FEATURES = [
    "title_similarity", "title_jaccard", "als_similarity", "cf_similarity", "log_shared_users",
    "min_title_words", "max_title_words", "min_log_length", "max_log_length", "min_log_likes", "max_log_likes",
]
ATTRACTIVENESS_FEATURES = RELEVANCE_FEATURES + [
    "anchor_log_likes", "candidate_log_likes", "candidate_log_ratings", "candidate_like_rate", "conditional_like_rate",
]


def rowwise_cosine(vectors, a, b, chunk=100_000):
    return np.concatenate([
        np.einsum("ij,ij->i", vectors[a[i:i + chunk]], vectors[b[i:i + chunk]]) for i in range(0, len(a), chunk)
    ]) if len(a) else np.zeros(0, dtype=np.float32)


def rowwise_dot(left, right, a, b, chunk=8192):
    return np.concatenate([
        np.asarray(left[a[i:i + chunk]].multiply(right[b[i:i + chunk]]).sum(axis=1)).ravel()
        for i in range(0, len(a), chunk)
    ]) if len(a) else np.zeros(0)


class PairFeatures:
    def __init__(self, meta, title_vectors, als_vectors, likes, ratings, prior_weight=20):
        self.title_vectors = normalize_rows(title_vectors)
        self.als_vectors = normalize_rows(als_vectors)
        self.item_likes = likes.T.tocsr()
        self.item_ratings = ratings.T.tocsr()
        self.likes = np.asarray(likes.sum(axis=0)).ravel()
        self.ratings = np.asarray(ratings.sum(axis=0)).ravel()
        self.prior_weight = prior_weight
        self.like_rate = (self.likes + prior_weight * self.likes.sum() / self.ratings.sum()) / (self.ratings + prior_weight)
        self.title_words = [set(re.findall(r"\w+", title.lower())) for title in meta.title]
        self.title_lengths = np.array([len(words) for words in self.title_words])
        self.log_length = np.log1p(meta.length.to_numpy())

    def relevance(self, a, b, chunk=500_000):
        a, b = np.asarray(a), np.asarray(b)
        if len(a) > chunk:
            return pd.concat([self.relevance(a[i:i + chunk], b[i:i + chunk]) for i in range(0, len(a), chunk)],
                             ignore_index=True)
        overlap = rowwise_dot(self.item_likes, self.item_likes, a, b)
        denominator = np.sqrt(self.likes[a] * self.likes[b])
        cf = np.divide(overlap, denominator, out=np.zeros_like(overlap), where=denominator > 0) * overlap / (overlap + 10)
        cf[overlap < 2] = 0
        jaccard = np.fromiter((len(self.title_words[i] & self.title_words[j]) / max(1, len(self.title_words[i] | self.title_words[j]))
                               for i, j in zip(a, b)), dtype=np.float32, count=len(a))
        log_likes = np.log1p(self.likes)
        return pd.DataFrame({
            "title_similarity": rowwise_cosine(self.title_vectors, a, b),
            "title_jaccard": jaccard,
            "als_similarity": rowwise_cosine(self.als_vectors, a, b),
            "cf_similarity": cf,
            "log_shared_users": np.log1p(overlap),
            "min_title_words": np.minimum(self.title_lengths[a], self.title_lengths[b]),
            "max_title_words": np.maximum(self.title_lengths[a], self.title_lengths[b]),
            "min_log_length": np.minimum(self.log_length[a], self.log_length[b]),
            "max_log_length": np.maximum(self.log_length[a], self.log_length[b]),
            "min_log_likes": np.minimum(log_likes[a], log_likes[b]),
            "max_log_likes": np.maximum(log_likes[a], log_likes[b]),
        }, dtype=np.float32)

    def attractiveness(self, a, b, relevance=None):
        a, b = np.asarray(a), np.asarray(b)
        frame = self.relevance(a, b) if relevance is None else relevance.reset_index(drop=True)
        both_liked = rowwise_dot(self.item_likes, self.item_likes, a, b)
        rated_after_like = rowwise_dot(self.item_likes, self.item_ratings, a, b)
        conditional = (both_liked + self.prior_weight * self.like_rate[b]) / (rated_after_like + self.prior_weight)
        return frame.assign(
            anchor_log_likes=np.log1p(self.likes[a]),
            candidate_log_likes=np.log1p(self.likes[b]),
            candidate_log_ratings=np.log1p(self.ratings[b]),
            candidate_like_rate=self.like_rate[b],
            conditional_like_rate=conditional,
        ).astype(np.float32)
