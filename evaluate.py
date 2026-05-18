import os
import random
import numpy as np

from config import (
    FEATURE_FILE,
    NAME_FILE,
    KEY_FILE,
    PERM_FILE,
    TOP_K,
    ENABLE_PERMUTATION,
    ENABLE_RANDOMIZED_TOPK,
    RANDOMIZED_POOL,
    RANDOMIZED_SEED,
)
from models.cnn_feature import extract_feature
from retrieval.search import search
from evaluation.metrics import precision_at_k, average_precision
from security.enhanced_security import (
    secure_transform_enhanced,
    randomized_topk,
)


def evaluate(num_queries=200, topk=10):
    features = np.load(FEATURE_FILE)
    names = np.load(NAME_FILE)
    M = np.load(KEY_FILE)
    M_inv_T = np.linalg.inv(M).T

    perm = None
    if ENABLE_PERMUTATION and os.path.exists(PERM_FILE):
        perm = np.load(PERM_FILE)

    ap_scores = []
    precision_scores = []

    for _ in range(num_queries):
        query_path = random.choice(names)
        query_label = os.path.basename(query_path).split("_")[0]

        query_feat = extract_feature(query_path)
        query_feat_enc = secure_transform_enhanced(
            feature=query_feat,
            M_inv_T=M_inv_T,
            perm=perm,
            noise_sigma=0.0,
        )

        # 为随机返回预留更多候选
        if ENABLE_RANDOMIZED_TOPK:
            search_k = max(topk + 1, RANDOMIZED_POOL + 1)
        else:
            search_k = topk + 1

        idx = list(search(query_feat_enc, features, search_k))

        # 去掉原图
        filtered_idx = []
        for i in idx:
            if names[i] != query_path:
                filtered_idx.append(i)

        if ENABLE_RANDOMIZED_TOPK:
            filtered_idx = randomized_topk(
                filtered_idx,
                topk=topk,
                candidate_pool=min(RANDOMIZED_POOL, len(filtered_idx)),
                seed=RANDOMIZED_SEED,
            )
        else:
            filtered_idx = filtered_idx[:topk]

        results = [names[i] for i in filtered_idx]

        p = precision_at_k(query_label, results)
        ap = average_precision(query_label, results)

        precision_scores.append(p)
        ap_scores.append(ap)

    print(f"Average Precision@{topk}: {sum(precision_scores) / len(precision_scores):.6f}")
    print(f"mAP@{topk}: {sum(ap_scores) / len(ap_scores):.6f}")


if __name__ == "__main__":
    evaluate(num_queries=200, topk=TOP_K)