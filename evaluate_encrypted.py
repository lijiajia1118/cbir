import numpy as np
import random
import os

from config import FEATURE_FILE, NAME_FILE
from models.cnn_feature import extract_feature
from retrieval.search import search
from evaluation.metrics import precision_at_k, average_precision
from security.secure_transform import secure_transform


def evaluate_encrypted(num_queries=200, topk=10):
    features = np.load(FEATURE_FILE)
    names = np.load(NAME_FILE, allow_pickle=True)

    # 读取密钥矩阵，并预先求逆转置
    M = np.load("features/key.npy")
    M_inv_T = np.linalg.inv(M).T

    precision_scores = []
    ap_scores = []

    for _ in range(num_queries):
        query_path = random.choice(names)
        query_name = os.path.basename(query_path)
        query_label = query_name.split("_")[0]

        # 查询图像提特征
        query_feat = extract_feature(query_path)

        # 查询端密文变换
        query_feat_enc = secure_transform(query_feat, M=None, M_inv_T=M_inv_T)

        # 密文检索
        idx = search(query_feat_enc, features, topk + 1)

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
    evaluate_encrypted(num_queries=200, topk=10)