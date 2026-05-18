import os

DATASET_PATH = "dataset/images"

def rename_dataset():
    class_names = sorted(
        [d for d in os.listdir(DATASET_PATH)
         if os.path.isdir(os.path.join(DATASET_PATH, d))]
    )

    total = 0

    for class_name in class_names:
        class_dir = os.path.join(DATASET_PATH, class_name)

        files = sorted(
            [f for f in os.listdir(class_dir) if f.lower().endswith(".jpg")]
        )

        # 先临时改名，避免重名冲突
        temp_paths = []
        for i, file in enumerate(files):
            old_path = os.path.join(class_dir, file)
            temp_name = f"__temp__{i}.jpg"
            temp_path = os.path.join(class_dir, temp_name)
            os.rename(old_path, temp_path)
            temp_paths.append(temp_path)

        # 再正式改成 类别名_编号.jpg
        for i, temp_path in enumerate(temp_paths):
            new_name = f"{class_name}_{i}.jpg"
            new_path = os.path.join(class_dir, new_name)
            os.rename(temp_path, new_path)
            total += 1

        print(f"{class_name} 重命名完成，共 {len(files)} 张")

    print(f"全部完成，共处理 {total} 张图片")

if __name__ == "__main__":
    rename_dataset()