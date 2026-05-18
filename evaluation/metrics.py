import os


def get_label(path):
    """从文件路径中解析出类别标签，例如从 class1_1.jpg 提取出 class1"""
    # 使用 os.path.basename 自动处理 Windows(\) 和 Linux(/) 的斜杠
    name = os.path.basename(path)
    label = name.split("_")[0]
    return label


def precision_at_k(query_label, result_paths):
    """计算 Precision@K：前 K 个结果中，正确类别的占比"""
    correct = 0
    for path in result_paths:
        label = get_label(path)
        if label == query_label:
            correct += 1

    # 防止分母为 0 的异常
    if len(result_paths) == 0:
        return 0.0

    return correct / len(result_paths)


def average_precision(query_label, result_paths, total_relevant=100):
    """
    计算单次查询的 Average Precision (AP)

    参数:
    - query_label: 待查询图片的真实类别
    - result_paths: 检索出的 Top-K 个图片路径列表
    - total_relevant: 数据集中该类别的图片总数（Wang / Corel 1K 数据集默认每类 100 张）
    """
    correct = 0
    score = 0.0

    for i, path in enumerate(result_paths):
        label = get_label(path)
        if label == query_label:
            correct += 1
            # 当且仅当找到正确图片时，将当前的 Precision 累加进 score
            score += correct / (i + 1)

    if correct == 0:
        return 0.0

    # 【核心修复】：对于 AP@K 评估，标准的做法是除以 min(该类别的总相关图片数, K)
    # 而不是除以 correct（除以 correct 会导致只要蒙对一张就得满分的虚高现象）
    K = len(result_paths)
    return score / min(total_relevant, K)