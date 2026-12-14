import numpy as np
import pandas as pd
from scipy import sparse

from models.utils import topk, user_items


def encode_texts(texts, max_length, model_name="cointegrated/rubert-tiny2", batch_size=64):
    from huggingface_hub.utils import logging as hub_logging
    from sentence_transformers import SentenceTransformer
    from transformers.utils import logging

    hub_logging.set_verbosity_error()
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    model = SentenceTransformer(model_name, device="cpu")
    model.max_seq_length = max_length
    return model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True).astype(np.float32)


def normalize_rows(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


def knn_lists(vectors, anchors, k, source, block=1000):
    vectors = normalize_rows(vectors)
    rows = []
    for start in range(0, len(anchors), block):
        batch = anchors[start:start + block]
        scores = vectors[batch] @ vectors.T
        scores[np.arange(len(batch)), batch] = -np.inf
        values, ids = topk(scores, k)
        rows.append(pd.DataFrame({
            "anchor": np.repeat(batch, k), "candidate": ids.ravel(),
            "source": source, "rank": np.tile(np.arange(1, k + 1), len(batch)), "score": values.ravel(),
        }))
    return pd.concat(rows, ignore_index=True)


def item_graph(likes, min_common=2, n_neighbors=20):
    cooccurrence = (likes.T @ likes).tocsr()
    cooccurrence.setdiag(0)
    cooccurrence.data[cooccurrence.data < min_common] = 0
    cooccurrence.eliminate_zeros()
    for i in range(cooccurrence.shape[0]):
        start, end = cooccurrence.indptr[i:i + 2]
        order = np.lexsort((cooccurrence.indices[start:end], -cooccurrence.data[start:end]))
        cooccurrence.data[start:end][order[n_neighbors:]] = 0
    cooccurrence.eliminate_zeros()
    return cooccurrence


def transition_matrix(adjacency):
    weight = np.asarray(adjacency.sum(axis=1)).ravel()
    inverse = np.divide(1, weight, out=np.zeros_like(weight, dtype=np.float64), where=weight > 0)
    return (sparse.diags(inverse) @ adjacency).tocsr().astype(np.float32), weight == 0


def ppr_lists(P, dangling, anchors, k, alpha=0.85, max_steps=30, block=1000):
    PT = P.T.tocsr()
    rows = []
    for start in range(0, len(anchors), block):
        batch = anchors[start:start + block]
        columns = np.arange(len(batch))
        rank = np.zeros((P.shape[0], len(batch)), dtype=np.float32)
        rank[batch, columns] = 1
        for _ in range(max_steps):
            mass = rank[dangling].sum(axis=0)
            rank = PT @ rank
            rank *= alpha
            rank[batch, columns] += 1 - alpha + alpha * mass
        scores = rank.T
        scores[np.arange(len(batch)), batch] = 0
        values, ids = topk(scores, k)
        keep = values.ravel() > 0
        rows.append(pd.DataFrame({
            "anchor": np.repeat(batch, k)[keep], "candidate": ids.ravel()[keep],
            "source": "ppr", "rank": np.tile(np.arange(1, k + 1), len(batch))[keep], "score": values.ravel()[keep],
        }))
    return pd.concat(rows, ignore_index=True)


def union_lists(edges):
    ranks = edges.pivot_table(index=["anchor", "candidate"], columns="source", values="rank", aggfunc="min")
    ranks.columns = [f"rank_{source}" for source in ranks.columns]
    union = ranks.reset_index().astype({"anchor": np.int32, "candidate": np.int32})
    union["n_sources"] = ranks.notna().sum(axis=1).to_numpy(dtype=np.int8)
    return union


def rrf_weights(lists, score, n_items, c=60):
    rank = lists.groupby("anchor")[score].rank(method="first", ascending=False)
    return sparse.csr_matrix((1 / (c + rank.to_numpy()), (lists.anchor, lists.candidate)), shape=(n_items, n_items))


def recommend(anchors, seen, weights, users, k, batch=500):
    result = {}
    for start in range(0, len(users), batch):
        batch_users = users[start:start + batch]
        scores = (anchors[batch_users] @ weights).toarray()
        scores[scores == 0] = -np.inf
        rows, cols = seen[batch_users].nonzero()
        scores[rows, cols] = -np.inf
        values, ids = topk(scores, k)
        for u, row_values, row_ids in zip(batch_users, values, ids):
            result[u] = row_ids[np.isfinite(row_values)]
    return result


def recommend_popular(popularity, seen, users, k):
    order = np.argsort(-popularity, kind="stable")
    result = {}
    for u in users:
        seen_items = user_items(seen, u)
        top = order[:k + len(seen_items)]
        result[u] = top[~np.isin(top, seen_items)][:k]
    return result
