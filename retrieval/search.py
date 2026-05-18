import numpy as np


def search(query_feature, features, topk):
    """
    改进的现代 k-NN 检索：基于最大内积搜索 (MIPS)
    利用矩阵乘法一次性计算所有分数，拒绝使用 for 循环线性扫描，更贴近实际云服务器性能。
    """

    # 批量计算内积得分
    # 在非对称映射下：得分 = -0.5 * 欧氏距离的平方 (该值始终为负数或0)
    scores = np.dot(features, query_feature)

    # 因为得分越大（越接近0）代表距离越近，所以按分数从大到小降序排列
    idx = np.argsort(scores)[::-1]

    return idx[:topk]