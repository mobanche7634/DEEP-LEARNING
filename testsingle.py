import os
import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms
import model

# 1) 加载模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = model.resnet18()
in_channel = net.fc.in_features
net.fc = nn.Linear(in_channel, 2)

weight_path = "./personal.pth"
if not os.path.exists(weight_path):
    print(f"权重文件 {weight_path} 不存在，请先训练模型并保存权重。")
    weight_path = "./resnet18-5c106cde.pth"

checkpoint = torch.load(weight_path, map_location=device, weights_only=False)
print("加载权重成功！")
if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    checkpoint = checkpoint["state_dict"]

if (
    isinstance(checkpoint, dict)
    and "fc.weight" in checkpoint
    and checkpoint["fc.weight"].shape[0] != 2
):
    checkpoint.pop("fc.weight", None)
    checkpoint.pop("fc.bias", None)

net.load_state_dict(checkpoint, strict=False)
net.to(device)
net.eval()

# 2) 图像预处理（要和训练一致）
transform = transforms.Compose(
    [
        transforms.Resize(225),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ]
)

# 3) 输入一张图片并预测
img = Image.open("Dataset\\test\\cat\\cat.10000.jpg").convert("RGB")
x = transform(img).unsqueeze(0).to(device)  # [1, 3, 224, 224]

with torch.no_grad():
    logits = net(x)
    pred = torch.argmax(logits, dim=1).item()

# 4) 输出结果（按你的类别映射改）
idx_to_class = {0: "cat", 1: "dog"}
print("预测结果:", idx_to_class[pred])
