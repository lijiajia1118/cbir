import numpy as np


def secure_transform(feature, M=None, M_inv_T=None):
    """改进的加密算法：查询端非对称映射"""

    norm_sq = np.sum(feature ** 2)
    ext_feat = np.concatenate([feature, [1.0, -0.5 * norm_sq]])

    # 如果没有直接传逆矩阵进来（比如 query.py 或 evaluate.py），就现场求逆
    if M_inv_T is None:
        if M is None:
            raise ValueError("必须提供 M 或 M_inv_T")
        M_inv_T = np.linalg.inv(M).T

    # 映射加密
    encrypted_query = np.dot(M_inv_T, ext_feat)

    return encrypted_query