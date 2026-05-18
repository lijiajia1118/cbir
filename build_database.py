import os
import numpy as np
from tqdm import tqdm

from config import (
    DATASET_PATH,
    FEATURE_DIR,
    FEATURE_FILE,
    NAME_FILE,
    KEY_FILE,
    PERM_FILE,
    ENABLE_PERMUTATION,
    PERMUTATION_SEED,
    ENABLE_NOISE,
    NOISE_SIGMA,
)
from utils.image_loader import get_image_paths
from models.cnn_feature import extract_feature
from security.enhanced_security import (
    generate_permutation,
    encrypt_feature_enhanced,
)


def build_database():
    paths = get_image_paths(DATASET_PATH)
    if len(paths) == 0:
        raise ValueError(f"数据集为空，请检查路径：{DATASET_PATH}")

    os.makedirs(FEATURE_DIR, exist_ok=True)

    features = []
    names = []
    M = None
    perm = None

    # 先提取一张图，确定特征维度
    sample_feat = extract_feature(paths[0])
    feat_dim = len(sample_feat)

    if ENABLE_PERMUTATION:
        perm = generate_permutation(feat_dim, seed=PERMUTATION_SEED)
        np.save(PERM_FILE, perm)
        print(f"已保存置换向量：{PERM_FILE}")

    for idx, path in enumerate(tqdm(paths, desc="Building encrypted database")):
        feat = extract_feature(path)

        enc_feat, M = encrypt_feature_enhanced(
            feature=feat,
            M=M,
            key=123,
            perm=perm,
            noise_sigma=NOISE_SIGMA if ENABLE_NOISE else 0.0,
            noise_seed=idx + 1000,
        )

        features.append(enc_feat)
        names.append(path)

    features = np.array(features, dtype=np.float64)
    names = np.array(names)

    np.save(FEATURE_FILE, features)
    np.save(NAME_FILE, names)
    np.save(KEY_FILE, M)

    print("数据库构建完成")
    print(f"特征保存到: {FEATURE_FILE}")
    print(f"文件名保存到: {NAME_FILE}")
    print(f"密钥矩阵保存到: {KEY_FILE}")
    print(f"共保存 {len(names)} 条样本")


if __name__ == "__main__":
    build_database()