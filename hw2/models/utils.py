import re

import numpy as np
import pandas as pd
from scipy import sparse

PAIR = re.compile(r"'(-?\d+)': ([01])")


def read_ratings(path, chunksize=2000):
    parts = []
    for chunk in pd.read_csv(path, usecols=["trainRatings", "testRatings"], chunksize=chunksize):
        for is_test, column in enumerate(["trainRatings", "testRatings"]):
            for user_id, text in zip(chunk.index, chunk[column]):
                pairs = np.array(PAIR.findall(text), dtype=np.int64).reshape(-1, 2)
                parts.append((np.full(len(pairs), user_id, dtype=np.int32), pairs[:, 0],
                              pairs[:, 1].astype(np.int8), np.full(len(pairs), is_test, dtype=bool)))
    user_id, item_id, rating, is_test = (np.concatenate(column) for column in zip(*parts))
    return pd.DataFrame({"user_id": user_id, "item_id": item_id, "rating": rating, "is_test": is_test}, copy=False)


def read_meta(path, item_ids, max_chars=3000, chunksize=5000):
    parts = []
    for chunk in pd.read_csv(path, usecols=["itemId", "title", "content"], chunksize=chunksize):
        chunk = chunk[chunk.itemId.isin(item_ids)]
        content = chunk.content.fillna("").str.strip()
        parts.append(chunk.assign(content=content.str[:max_chars], length=content.str.len()))
    return pd.concat(parts).rename(columns={"itemId": "item_id"}).set_index("item_id").loc[item_ids]


def split_within_user(frame, shares=(0.6, 0.2, 0.2), names=("history", "attract", "valid"), seed=42):
    rng = np.random.default_rng(seed)
    order = frame.assign(_key=rng.random(len(frame))).groupby("user_id")._key.rank(method="first")
    position = (order - 1) / frame.groupby("user_id").user_id.transform("size")
    codes = np.searchsorted(np.cumsum(shares)[:-1], position.to_numpy(), side="right")
    return frame.assign(part=pd.Categorical.from_codes(codes, names))


def to_csr(frame, n_users, n_items, values=None):
    if values is None:
        values = np.ones(len(frame))
    return sparse.csr_matrix(
        (np.asarray(values, dtype=np.float32), (frame.user_idx.to_numpy(), frame.item_idx.to_numpy())),
        shape=(n_users, n_items),
    )


def user_items(matrix, user_idx):
    return matrix.indices[matrix.indptr[user_idx]:matrix.indptr[user_idx + 1]]


def topk(scores, k):
    k = min(k, scores.shape[1])
    positions = np.argpartition(scores, scores.shape[1] - k, axis=1)[:, -k:]
    values = np.take_along_axis(scores, positions, axis=1)
    order = np.argsort(-values, axis=1, kind="stable")
    return np.take_along_axis(values, order, axis=1), np.take_along_axis(positions, order, axis=1)


def ndcg_recall(top, relevant, k=10):
    discounts = 1 / np.log2(np.arange(2, k + 2))
    hits = np.isin(top[:k], relevant)
    ndcg = np.sum(hits * discounts[:len(hits)]) / np.sum(discounts[:min(k, len(relevant))])
    return ndcg, hits.sum() / len(relevant)


def evaluate(recommendations, heldout, k=10):
    rows = [ndcg_recall(np.asarray(recommendations.get(u, []), dtype=np.int64), items, k) for u, items in heldout.items()]
    ndcg, recall = np.mean(rows, axis=0)
    return {f"ndcg@{k}": ndcg, f"recall@{k}": recall}
