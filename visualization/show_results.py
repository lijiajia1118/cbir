import matplotlib.pyplot as plt
import cv2


def show_results(query_path, result_paths):

    plt.figure(figsize=(12,3))

    # 显示查询图像
    img = cv2.imread(query_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.subplot(1, len(result_paths)+1, 1)
    plt.imshow(img)
    plt.title("Query")
    plt.axis("off")

    # 显示检索结果
    for i, path in enumerate(result_paths):

        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        plt.subplot(1, len(result_paths)+1, i+2)
        plt.imshow(img)
        plt.title(f"Top{i+1}")
        plt.axis("off")

    plt.show()