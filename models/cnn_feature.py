import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image


model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
# 剥离最后的分类层
model = torch.nn.Sequential(*list(model.children())[:-1])
model.eval()

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

def extract_feature(img_path):
    img = Image.open(img_path).convert("RGB")
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        feature = model(img)

    feature = feature.view(-1).numpy()

    # L2 归一化
    norm = (feature @ feature) ** 0.5
    if norm > 0:
        feature = feature / norm

    return feature