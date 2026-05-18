import os

# 数据集路径
DATASET_PATH = "dataset/images"

# 特征目录
FEATURE_DIR = "features"

# 特征文件
FEATURE_FILE = os.path.join(FEATURE_DIR, "features.npy")
NAME_FILE = os.path.join(FEATURE_DIR, "names.npy")

# 新增：密钥矩阵文件
KEY_FILE = os.path.join(FEATURE_DIR, "key.npy")

# 新增：特征置换文件
PERM_FILE = os.path.join(FEATURE_DIR, "permutation.npy")

# 检索参数
TOP_K = 10

# =========================
# 安全增强参数
# =========================

# 是否启用特征随机置换
ENABLE_PERMUTATION = True
PERMUTATION_SEED = 2026

# 是否启用数据库密文加噪声
ENABLE_NOISE = True
NOISE_SIGMA = 0.001

# 是否启用随机化 Top-K 返回
ENABLE_RANDOMIZED_TOPK = False
RANDOMIZED_POOL = 15
RANDOMIZED_SEED = 2026