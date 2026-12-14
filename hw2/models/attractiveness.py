import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from scipy import sparse

from models.utils import user_items


def list_matrix(lists, n_items):
    return sparse.csr_matrix(
        (np.ones(len(lists), dtype=np.float32), (lists.anchor, lists.candidate)), shape=(n_items, n_items)
    )


def make_groups(lists, anchors, rated, liked):
    parts = []
    for u in np.flatnonzero((np.diff(anchors.indptr) > 0) & (np.diff(rated.indptr) > 0)):
        a, r = user_items(anchors, u), user_items(rated, u)
        found = lists[a][:, r].tocoo()
        if found.nnz:
            parts.append((np.full(found.nnz, u), a[found.row], r[found.col]))
    user, anchor, candidate = (np.concatenate(column) for column in zip(*parts))
    groups = pd.DataFrame({
        "user": user, "anchor": anchor, "candidate": candidate,
        "target": np.asarray(liked[user, candidate]).ravel().astype(np.int8),
    })
    groups["group"] = groups.groupby(["user", "anchor"]).ngroup()
    both = groups.groupby("group").target.agg(["min", "max"])
    keep = both.index[(both["min"] == 0) & (both["max"] == 1)]
    return groups[groups.group.isin(keep)].sort_values(["group", "candidate"]).reset_index(drop=True)


def train_ranker(X_train, groups_train, X_valid, groups_valid, seed=42):
    train_pool = Pool(X_train, label=groups_train.target, group_id=groups_train.group)
    valid_pool = Pool(X_valid, label=groups_valid.target, group_id=groups_valid.group)
    model = CatBoostRanker(
        iterations=600, depth=6, learning_rate=0.05, loss_function="PairLogit", eval_metric="NDCG:top=10",
        l2_leaf_reg=5, random_seed=seed, thread_count=-1, allow_writing_files=False,
    )
    return model.fit(train_pool, eval_set=valid_pool, early_stopping_rounds=60, verbose=False)


def group_ndcg(groups, scores, k=10):
    frame = groups[["group", "candidate", "target"]].assign(score=np.asarray(scores))
    frame = frame.sort_values(["group", "score", "candidate"], ascending=[True, False, True])
    rank = frame.groupby("group").cumcount().to_numpy() + 1
    dcg = pd.Series(np.where(rank <= k, frame.target / np.log2(rank + 1), 0)).groupby(frame.group.to_numpy()).sum()
    ideal = np.cumsum(1 / np.log2(np.arange(2, k + 2)))[np.minimum(frame.groupby("group").target.sum().to_numpy(), k) - 1]
    return float(np.mean(dcg.to_numpy() / ideal))
