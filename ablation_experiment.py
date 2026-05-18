import os
import random
import numpy as np

from models.cnn_feature import extract_feature
from evaluation.metrics import precision_at_k, average_precision
from retrieval.search import search
from security.secure_transform import secure_transform


NAME_FILE = "features/names.npy"
ENC_FEATURE_FILE = "features/features.npy"
KEY_FILE = "features/key.npy"


def extend_db_feature(feature):
    """
    数据库端扩维：
    f_d' = [f, -0.5||f||^2, 1]
    """
    norm_sq = np.sum(feature ** 2)
    return np.concatenate([feature, [-0.5 * norm_sq, 1.0]])


def extend_query_feature(feature):
    """
    查询端扩维：
    f_q' = [q, 1, -0.5||q||^2]
    """
    norm_sq = np.sum(feature ** 2)
    return np.concatenate([feature, [1.0, -0.5 * norm_sq]])


def get_label(path):
    return os.path.basename(path).split("_")[0]


def evaluate_plain(names, num_queries=200, topk=10):
    """
    A组：明文检索
    ResNet50 + L2归一化，直接内积检索
    """
    print("正在构建明文特征库...")
    plain_features = []

    for path in names:
        feat = extract_feature(path)
        plain_features.append(feat)

    plain_features = np.array(plain_features)

    precision_scores = []
    ap_scores = []

    for _ in range(num_queries):
        query_path = random.choice(list(names))
        query_label = get_label(query_path)

        query_feat = extract_feature(query_path)

        idx = search(query_feat, plain_features, topk + 1)

        results = []
        for i in idx:
            if names[i] != query_path:
                results.append(names[i])
            if len(results) == topk:
                break

        precision_scores.append(precision_at_k(query_label, results))
        ap_scores.append(average_precision(query_label, results))

    return np.mean(precision_scores), np.mean(ap_scores)


def evaluate_extend_only(names, num_queries=200, topk=10):
    """
    B组：仅扩维检索
    ResNet50 + L2归一化 + 特征扩维，不做随机矩阵变换
    """
    print("正在构建扩维特征库...")
    ext_features = []

    for path in names:
        feat = extract_feature(path)
        ext_feat = extend_db_feature(feat)
        ext_features.append(ext_feat)

    ext_features = np.array(ext_features)

    precision_scores = []
    ap_scores = []

    for _ in range(num_queries):
        query_path = random.choice(list(names))
        query_label = get_label(query_path)

        query_feat = extract_feature(query_path)
        query_ext = extend_query_feature(query_feat)

        idx = search(query_ext, ext_features, topk + 1)

        results = []
        for i in idx:
            if names[i] != query_path:
                results.append(names[i])
            if len(results) == topk:
                break

        precision_scores.append(precision_at_k(query_label, results))
        ap_scores.append(average_precision(query_label, results))

    return np.mean(precision_scores), np.mean(ap_scores)


from security.encrypt_feature import encrypt_feature

def evaluate_encrypted(names, num_queries=200, topk=10):
    """
    C组：完整密文检索
    现场构建密文特征库，避免 features.npy 与 key.npy 不匹配
    """
    print("正在现场构建密文特征库...")

    enc_features = []
    M = None

    for path in names:
        feat = extract_feature(path)
        enc_feat, M = encrypt_feature(feat, M)
        enc_features.append(enc_feat)

    enc_features = np.array(enc_features)

    precision_scores = []
    ap_scores = []

    for _ in range(num_queries):
        query_path = random.choice(list(names))
        query_label = get_label(query_path)

        query_feat = extract_feature(query_path)
        query_enc = secure_transform(query_feat, M)

        idx = search(query_enc, enc_features, topk + 1)

        results = []
        for i in idx:
            if names[i] != query_path:
                results.append(names[i])
            if len(results) == topk:
                break

        precision_scores.append(precision_at_k(query_label, results))
        ap_scores.append(average_precision(query_label, results))

    return np.mean(precision_scores), np.mean(ap_scores)


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    names = np.load(NAME_FILE, allow_pickle=True)

    num_queries = 200
    topk = 10

    p_plain, map_plain = evaluate_plain(names, num_queries, topk)
    p_ext, map_ext = evaluate_extend_only(names, num_queries, topk)
    p_enc, map_enc = evaluate_encrypted(names, num_queries, topk)

    print("\n========== 消融实验结果 ==========")
    print(f"A 明文检索:       Precision@{topk}: {p_plain:.6f}, mAP@{topk}: {map_plain:.6f}")
    print(f"B 仅扩维检索:     Precision@{topk}: {p_ext:.6f}, mAP@{topk}: {map_ext:.6f}")
    print(f"C 完整密文检索:   Precision@{topk}: {p_enc:.6f}, mAP@{topk}: {map_enc:.6f}")