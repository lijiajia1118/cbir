import os
import sys
import numpy as np

from config import FEATURE_FILE, NAME_FILE, TOP_K
from models.cnn_feature import extract_feature
from retrieval.search import search
from security.secure_transform import secure_transform


KEY_FILE = "features/key.npy"


def resolve_query_path(user_input: str, names: np.ndarray) -> str:
    """
    根据用户输入解析查询图片路径。
    支持三种输入方式：
    1. 完整路径：dataset/images/xxx.jpg
    2. 文件名：beaches_0.jpg
    3. 不带扩展名文件名：beaches_0
    """
    user_input = user_input.strip()

    # 1) 如果本身就是一个存在的路径，直接返回
    if os.path.exists(user_input):
        return user_input

    # 2) 从数据库 names 中按 basename 精确匹配
    basename_map = {os.path.basename(p): p for p in names}
    if user_input in basename_map:
        return basename_map[user_input]

    # 3) 不带扩展名匹配
    no_ext_map = {os.path.splitext(os.path.basename(p))[0]: p for p in names}
    if user_input in no_ext_map:
        return no_ext_map[user_input]

    # 4) 模糊包含匹配
    candidates = []
    for p in names:
        base = os.path.basename(p)
        stem = os.path.splitext(base)[0]
        if user_input in base or user_input in stem:
            candidates.append(p)

    if len(candidates) == 1:
        return candidates[0]
    elif len(candidates) > 1:
        print("找到多个匹配项，请输入更精确的名称：")
        for i, p in enumerate(candidates[:20], start=1):
            print(f"{i}. {p}")
        raise ValueError("匹配结果不唯一，请重新输入。")

    raise FileNotFoundError(f"未在数据库索引中找到查询图片：{user_input}")


def query_image(query_input: str, topk: int = TOP_K):
    # 载入数据库
    features = np.load(FEATURE_FILE)
    names = np.load(NAME_FILE, allow_pickle=True)
    M = np.load(KEY_FILE)

    # 解析查询图片路径
    query_path = resolve_query_path(query_input, names)
    print(f"查询图片：{query_path}")

    # 提取查询图像特征
    query_feat = extract_feature(query_path)

    # 查询特征做密文变换
    query_feat_enc = secure_transform(query_feat, M)

    # 多取一个，方便去掉自身
    idx = search(query_feat_enc, features, topk + 1)

    results = []
    for i in idx:
        if names[i] != query_path:
            results.append(names[i])
        if len(results) == topk:
            break

    print("\nTop-K 检索结果：")
    for rank, path in enumerate(results, start=1):
        print(f"{rank}. {path}")

    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法示例：")
        print("python query.py beaches_0")
        print("python query.py beaches_0.jpg")
        print("python query.py dataset/images/beaches/beaches_0.jpg")
        sys.exit(0)

    user_query = sys.argv[1]
    query_image(user_query)