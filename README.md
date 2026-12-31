# 实验八 基于自编码器的手写数字异常检测

**实验环境**　Anaconda、Python 3.x、PyTorch、torchvision、Matplotlib

## 一、实验目的

1. 理解自编码器的编码与解码过程，使用 PyTorch 实现 MNIST 手写数字图像重建。
2. 掌握使用均方误差（MSE）计算单张图像重建误差的方法。
3. 学会使用正常验证样本确定异常阈值，并通过检出率和误报率评价检测结果。

## 二、实验内容与步骤

### 2.1 加载数据与划分样本

加载 MNIST 训练集和测试集，将图像转换为像素值介于 0 和 1 之间的张量。本实验将数字 0 定义为正常样本，将数字 1～9 定义为异常样本。从训练集中筛选数字 0，随机划分为约 80% 的训练样本和 20% 的验证样本。测试阶段使用完整的 MNIST 测试集。

### 2.2 构建并训练自编码器

将 28 × 28 的灰度图展平为 784 维向量。编码器将其压缩为 64 维特征，解码器再将特征还原为 784 维输出。模型以原图作为重建目标，采用均方误差作为损失函数，使用 Adam 优化器训练 20 轮，学习率为 0.001，批大小为 64。

### 2.3 确定阈值并判断异常

对每张验证图像，计算原图与重建图之间的像素平方误差，再对 784 个像素取平均。取正常验证样本重建误差的第 95 百分位数作为阈值。测试图像的重建误差大于阈值时判为异常，否则判为正常。

### 2.4 统计结果并显示重建图像

比较预测结果与测试集真实标签，计算异常检出率和正常样本误报率。从测试集中各取 4 张正常图像和异常图像，展示原图、重建图、预测类别及重建误差。

### 完整实验代码

```python
import matplotlib.pyplot as plt
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms


NORMAL_DIGIT = 0
NUM_EPOCHS = 20
BATCH_SIZE = 64
THRESHOLD_QUANTILE = 0.95


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, 28 * 28), nn.Sigmoid(),
        )

    def forward(self, inputs):
        return self.decoder(self.encoder(inputs))


@torch.no_grad()
def collect_errors(model, loader, device):
    model.eval()
    errors = []
    for images, _ in loader:
        inputs = images.flatten(1).to(device)
        outputs = model(inputs)
        errors.append((outputs - inputs).square().mean(dim=1).cpu())
    return torch.cat(errors)


@torch.no_grad()
def visualize_results(model, dataset, errors, threshold, device):
    normal = dataset.targets == NORMAL_DIGIT
    normal_indices = torch.where(normal)[0][:4]
    anomaly_indices = torch.where(~normal)[0][:4]
    indices = torch.cat([normal_indices, anomaly_indices]).tolist()

    samples = [dataset[index] for index in indices]
    images = torch.stack([image for image, _ in samples])
    outputs = model(images.flatten(1).to(device)).cpu().reshape_as(images)

    figure, axes = plt.subplots(2, len(indices), figsize=(16, 4))
    for column, (index, (image, label)) in enumerate(zip(indices, samples)):
        error = errors[index].item()
        actual = "Normal" if label == NORMAL_DIGIT else "Anomaly"
        predicted = "Anomaly" if error > threshold else "Normal"

        axes[0, column].imshow(image.squeeze(0), cmap="gray", vmin=0, vmax=1)
        axes[0, column].set_title(f"Digit {label} | {actual}")
        axes[1, column].imshow(outputs[column, 0], cmap="gray", vmin=0, vmax=1)
        axes[1, column].set_title(f"{predicted}\nMSE = {error:.4f}")
        axes[0, column].axis("off")
        axes[1, column].axis("off")

    figure.suptitle(f"Originals and reconstructions | Threshold = {threshold:.4f}")
    figure.tight_layout()
    plt.show()


def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.ToTensor()

    train_dataset = datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root="./data", train=False, download=True, transform=transform
    )

    normal_indices = torch.where(train_dataset.targets == NORMAL_DIGIT)[0].tolist()
    normal_dataset = Subset(train_dataset, normal_indices)
    calibration_size = len(normal_dataset) // 5
    train_subset, calibration_subset = random_split(
        normal_dataset, [len(normal_dataset) - calibration_size, calibration_size]
    )

    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
    calibration_loader = DataLoader(calibration_subset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = Autoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0.0
        for images, _ in train_loader:
            inputs = images.flatten(1).to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, inputs)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * inputs.size(0)

        average_loss = total_loss / len(train_subset)
        print(f"Epoch {epoch + 1:02d}/{NUM_EPOCHS} | Loss = {average_loss:.6f}")

    calibration_errors = collect_errors(model, calibration_loader, device)
    threshold = torch.quantile(calibration_errors, THRESHOLD_QUANTILE).item()

    test_errors = collect_errors(model, test_loader, device)
    actual_anomaly = test_dataset.targets != NORMAL_DIGIT
    predicted_anomaly = test_errors > threshold

    tp = (actual_anomaly & predicted_anomaly).sum().item()
    fp = (~actual_anomaly & predicted_anomaly).sum().item()
    tn = (~actual_anomaly & ~predicted_anomaly).sum().item()
    fn = (actual_anomaly & ~predicted_anomaly).sum().item()

    print(f"\n正常数字 = {NORMAL_DIGIT}，异常阈值 = {threshold:.6f}")
    print(f"TP = {tp}，FP = {fp}，TN = {tn}，FN = {fn}")
    print(f"异常检出率 = {tp / (tp + fn):.2%}")
    print(f"正常样本误报率 = {fp / (fp + tn):.2%}")

    visualize_results(model, test_dataset, test_errors, threshold, device)


if __name__ == "__main__":
    main()
```

## 三、实验结果与分析

![实验八运行结果](4bdcc301dd21c60bee3ef34ab439f247.png)

### 1. 训练损失与重建效果

训练损失从第 1 轮的 **0.092847** 降至第 20 轮的 **0.011881**，说明模型逐步学会了重建训练集中的数字 0。验证集得到的异常阈值为 **0.024200**。

运行结果中，展示的 4 张数字 0 的重建误差介于 0.0062 和 0.0200 之间，均被判为正常。展示的数字 7、2、1、4 的重建误差介于 0.0318 和 0.0493 之间，均被判为异常。其中数字 7 重建后呈现出接近数字 0 的轮廓，与原图的差异较明显。

### 2. 异常检测结果

| 真实类别 | 预测为正常 | 预测为异常 | 合计 |
| --- | ---: | ---: | ---: |
| 正常样本（数字 0） | 939 | 41 | 980 |
| 异常样本（数字 1～9） | 97 | 8923 | 9020 |

- **异常检出率** = 8923 ÷ 9020 ≈ **98.92%**。
- **正常样本误报率** = 41 ÷ 980 ≈ **4.18%**。

本次测试检出了 8923 张异常图像，同时有 97 张异常图像漏检、41 张正常图像误报。这些错误说明两类样本的重建误差存在重叠，单一阈值难以将它们完全分开。

## 四、实验小结与心得

### 1. 技术收获

本实验在参考自编码器的基础上加入了逐图误差计算、阈值设定和异常判定。训练阶段对整个批次的重建误差取平均，用于更新模型参数。检测阶段保留每张图像的重建误差，以便逐一判断是否异常。

### 2. 实践体会

用独立的正常验证样本确定阈值，可以避免根据测试结果选取阈值。在模型固定的情况下，降低阈值会使更多样本被判为异常，可能减少漏检，也可能增加误报。本次实验同时统计检出率和误报率，可以观察所选阈值在这两方面的实际表现。
