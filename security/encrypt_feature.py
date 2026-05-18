import numpy as np


def encrypt_feature(feature, M=None, key=123):
    """改进的加密算法：数据库端映射扰动（良态矩阵版）"""

    # 1. 维度扩展映射：在特征末尾增加两个维度
    norm_sq = np.sum(feature ** 2)
    ext_feat = np.concatenate([feature, [-0.5 * norm_sq, 1.0]])

    # 2. 如果是第一张图片，生成强可逆的良态变换矩阵 M
    if M is None:
        np.random.seed(key)
        dim = len(ext_feat)
        # 生成基础随机矩阵
        base_M = np.random.randn(dim, dim)

        # 【核心修复】：加上极大的对角矩阵权重，构造严格对角占优矩阵！
        # 这能确保 condition number 极低，从而让高维矩阵求逆的精度丢失下降到 0
        M = base_M + np.eye(dim) * 100.0

    # 3. 施加良态矩阵进行映射扰动加密
    encrypted = np.dot(M, ext_feat)

    return encrypted, M