import numpy as np
import pandas as pd
from scipy import sparse

from models.attractiveness import list_matrix
from models.i2i import recommend, rrf_weights

USER_FEATURES = [
    "rrf_attractiveness", "rrf_relevance", "anchor_share", "mean_relevance", "mean_attractiveness",
    "candidate_log_likes", "candidate_like_rate", "user_log_likes",
]


def score_matrix(lists, score, n_items):
    return sparse.csr_matrix((lists[score].to_numpy(), (lists.anchor, lists.candidate)), shape=(n_items, n_items))


def take(matrix, rows, cols):
    return np.asarray(matrix[rows, cols]).ravel()


class UserFeatures:
    def __init__(self, lists, pair_features, history_likes, n_items):
        self.matrices = {
            "rrf_attractiveness": rrf_weights(lists, "attractiveness_score", n_items),
            "rrf_relevance": rrf_weights(lists, "relevance_score", n_items),
            "support": list_matrix(lists, n_items),
            "relevance": score_matrix(lists, "relevance_score", n_items),
            "attractiveness": score_matrix(lists, "attractiveness_score", n_items),
        }
        self.candidate_log_likes = np.log1p(pair_features.likes)
        self.candidate_like_rate = pair_features.like_rate
        self.user_log_likes = np.log1p(np.diff(history_likes.indptr))

    def candidates(self, anchors, seen, users, m):
        pool = recommend(anchors, seen, self.matrices["rrf_attractiveness"], users, m)
        return pd.DataFrame({
            "user": np.repeat(users, [len(pool[u]) for u in users]),
            "candidate": np.concatenate([pool[u] for u in users]),
        })

    def frame(self, anchors, pairs):
        u, i = pairs.user.to_numpy(), pairs.candidate.to_numpy()
        values = {name: take(anchors @ matrix, u, i) for name, matrix in self.matrices.items()}
        n_likes = np.diff(anchors.indptr)[u]
        return pd.DataFrame({
            "rrf_attractiveness": values["rrf_attractiveness"] / n_likes,
            "rrf_relevance": values["rrf_relevance"] / n_likes,
            "anchor_share": values["support"] / n_likes,
            "mean_relevance": values["relevance"] / values["support"],
            "mean_attractiveness": values["attractiveness"] / values["support"],
            "candidate_log_likes": self.candidate_log_likes[i],
            "candidate_like_rate": self.candidate_like_rate[i],
            "user_log_likes": self.user_log_likes[u],
        }, dtype=np.float32)


def make_user_groups(pairs, liked):
    groups = pairs.assign(target=take(liked, pairs.user.to_numpy(), pairs.candidate.to_numpy()).astype(np.int8))
    groups["group"] = groups.user
    both = groups.groupby("group").target.agg(["min", "max"])
    keep = both.index[(both["min"] == 0) & (both["max"] == 1)]
    return groups[groups.group.isin(keep)].reset_index(drop=True)


def rerank(pairs, scores, users, k):
    top = pairs.assign(score=np.asarray(scores)).sort_values(["user", "score", "candidate"], ascending=[True, False, True])
    result = {u: np.zeros(0, dtype=np.int64) for u in users}
    result.update({u: items.to_numpy() for u, items in top.groupby("user").head(k).groupby("user").candidate})
    return result
