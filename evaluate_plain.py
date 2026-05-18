import numpy as np
import random
import os

from config import NAME_FILE
from models.cnn_feature import extract_feature
from evaluation.metrics import precision_at_k, average_precision


def evaluate_plain(num_queries=200, topk=10):
    names = np.load(NAME_FILE, allow_pickle=True)

    # 重新提取整库明文特征
    print("Loading plain features...")
    features = []
    for path in names:
        feat = extract_feature(path)
        features.append(feat)
    features = np.array(features)

    precision_scores = []
    ap_scores = []

    for _ in range(num_queries):
        query_path = random.choice(names)
        query_name = os.path.basename(query_path)
        query_label = query_name.split("_")[0]

        query_feat = extract_feature(query_path)

        # 明文内积检索（因特征已L2归一化，等价于余弦相似度排序）
        scores = np.dot(features, query_feat)
        idx = np.argsort(scores)[::-1]

        results = []
        for i in idx:
            if names[i] != query_path:   # 去掉原图自身
                results.append(names[i])
            if len(results) == topk:
                break

        p = precision_at_k(query_label, results)
        ap = average_precision(query_label, results, total_relevant=99)

        precision_scores.append(p)
        ap_scores.append(ap)

    print(f"Precision@{topk}: {sum(precision_scores) / len(precision_scores):.6f}")
    print(f"mAP@{topk}: {sum(ap_scores) / len(ap_scores):.6f}")


if __name__ == "__main__":
    evaluate_plain(num_queries=200, topk=10)