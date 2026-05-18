import numpy as np


def generate_permutation(dim: int, seed: int = 1234) -> np.ndarray:
    """
    生成固定随机置换
    """
    rng = np.random.default_rng(seed)
    perm = np.arange(dim)
    rng.shuffle(perm)
    return perm


def apply_permutation(feature: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """
    对特征做维度置换
    """
    return feature[perm]


def add_noise(vector: np.ndarray, sigma: float = 0.01, seed: int = None) -> np.ndarray:
    """
    对向量加入小幅高斯噪声
    """
    if sigma <= 0:
        return vector

    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=sigma, size=vector.shape)
    return vector + noise


def encrypt_feature_enhanced(
    feature: np.ndarray,
    M: np.ndarray = None,
    key: int = 123,
    perm: np.ndarray = None,
    noise_sigma: float = 0.01,
    noise_seed: int = None
):
    """
    数据库端增强版加密：
    1. 置换
    2. 扩维
    3. 矩阵映射
    4. 加噪声
    """
    feature = feature.astype(np.float64)

    if perm is not None:
        feature = apply_permutation(feature, perm)

    norm_sq = np.sum(feature ** 2)
    ext_feat = np.concatenate([feature, [-0.5 * norm_sq, 1.0]])

    if M is None:
        np.random.seed(key)
        dim = len(ext_feat)
        base_M = np.random.randn(dim, dim)
        M = base_M + np.eye(dim) * 100.0

    encrypted = np.dot(M, ext_feat)
    encrypted = add_noise(encrypted, sigma=noise_sigma, seed=noise_seed)
    return encrypted, M


def secure_transform_enhanced(
    feature: np.ndarray,
    M: np.ndarray = None,
    M_inv_T: np.ndarray = None,
    perm: np.ndarray = None,
    noise_sigma: float = 0.0,
    noise_seed: int = None
) -> np.ndarray:
    """
    查询端增强版变换：
    1. 同样置换
    2. 扩维
    3. 乘 M^{-T}
    4. 查询端默认不加噪声
    """
    feature = feature.astype(np.float64)

    if perm is not None:
        feature = apply_permutation(feature, perm)

    norm_sq = np.sum(feature ** 2)
    ext_feat = np.concatenate([feature, [1.0, -0.5 * norm_sq]])

    if M_inv_T is None:
        if M is None:
            raise ValueError("必须提供 M 或 M_inv_T")
        M_inv_T = np.linalg.inv(M).T

    encrypted_query = np.dot(M_inv_T, ext_feat)

    if noise_sigma > 0:
        encrypted_query = add_noise(encrypted_query, sigma=noise_sigma, seed=noise_seed)

    return encrypted_query


def randomized_topk(indices, topk: int, candidate_pool: int = None, seed: int = None):
    """
    在前 candidate_pool 个候选中随机选 topk 个
    用于降低结果稳定性泄露
    """
    indices = list(indices)

    if candidate_pool is None or candidate_pool <= topk:
        return indices[:topk]

    pool = indices[:candidate_pool]
    rng = np.random.default_rng(seed)
    chosen = rng.choice(pool, size=topk, replace=False)
    return list(chosen)