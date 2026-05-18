import os

def get_image_paths(dataset_path):
    image_paths = []

    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if file.endswith(".jpg"):
                image_paths.append(os.path.join(root, file))

    return image_paths