# 实验八 基于自编码器的图像异常检测

**实验环境**　Anaconda、Python 3.x、PyTorch、torchvision、Matplotlib

## 一、实验目的

1. 理解自编码器的编码与解码过程，掌握使用 PyTorch 重建 MNIST 手写数字图像的方法。
2. 学会使用均方误差（MSE）衡量原图与重建图之间的差异。
3. 在参考代码的基础上加入异常检测，使用正常样本确定阈值，并统计模拟异常检出率和正常样本误报率。

## 二、实验内容与步骤

### 2.1 加载 MNIST 数据集

使用 `torchvision.datasets.MNIST` 加载数据，通过 `ToTensor()` 将 28 × 28 的灰度图转换为像素值在 0 到 1 之间的张量。训练阶段使用完整的 60,000 张 MNIST 训练图像，涵盖数字 0～9。

### 2.2 构建并训练自编码器

将图像展平为 784 维向量。编码器依次将其压缩为 128 维和 64 维，解码器再依次恢复到 128 维和 784 维。输出层使用 Sigmoid 函数，将重建图像的像素值限制在 0 到 1 之间。

参考代码使用 MSE 作为损失函数，采用 Adam 优化器，学习率为 0.001，批大小为 64，共训练 20 轮。训练结束后，从一个训练批次中取 5 张图像，展示原图和对应的重建图。

### 2.3 计算重建误差并确定阈值

将 10,000 张 MNIST 测试图像随机划分为 2,000 张阈值校准图像和 8,000 张检测图像。对每张校准图像，计算原图与重建图对应像素的平方差，然后对 784 个像素取平均，得到该图像的重建误差。取 2,000 个重建误差的第 95 百分位数作为异常阈值。

### 2.4 构造模拟异常并统计检测结果

将 8,000 张原始检测图像作为正常样本。复制这些图像，并在每张副本的左上角添加一个 8 × 8 的白块，得到 8,000 张模拟异常样本。分别计算两组图像的重建误差。误差大于阈值时判为异常，否则判为正常。

### 完整实验代码

```python
#%%
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

#%% 定义自编码器模型
class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        # 编码层
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        # 解码层
        self.decoder = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid()  # 使用Sigmoid函数以确保输出在0到1之间，适合像素值
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x


#%% 实例化模型、定义损失函数和优化器
model = Autoencoder()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

#%% 载入MNIST数据集
transform = transforms.Compose([transforms.ToTensor()])
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

#%% 训练模型
num_epochs = 20
for epoch in range(num_epochs):
    for data in train_loader:
        inputs, _ = data
        inputs = inputs.view(inputs.size(0), -1)  # 展平图片

        # 前向传播
        outputs = model(inputs)
        loss = criterion(outputs, inputs)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f'Epoch [{epoch+1}/{num_epochs}], Loss:{loss.item():.4f}')

#%% 可视化重建的图像
def visualize_reconstruction(model, images, rows=10):
    model.eval()  # 将模型设置为评估模式
    images = images.view(images.size(0), -1)  # 展平图片
    with torch.no_grad():
        reconstructions = model(images)

    # 将重建的图像转换回图片格式
    reconstructions = reconstructions.view(reconstructions.size(0), 1, 28, 28)
    plt.figure(figsize=(15, 5))
    for i in range(rows):
        plt.subplot(2, rows, i+1)
        plt.imshow(images[i].reshape(28, 28), cmap='gray')
        plt.axis('off')
        plt.subplot(2, rows, rows+i+1)
        plt.imshow(reconstructions[i].reshape(28, 28), cmap='gray')
        plt.axis('off')
    plt.show()

#%% 从数据集中获取一些图像并可视化重建结果
images, _ = next(iter(train_loader))
visualize_reconstruction(model, images, rows=5)

#%% 异常检测
@torch.no_grad()
def reconstruction_errors(loader, add_white_patch=False):
    errors = []
    for images, _ in loader:
        if add_white_patch:
            images = images.clone()
            images[:, :, :8, :8] = 1.0
        inputs = images.flatten(1)
        outputs = model(inputs)
        errors.append((outputs - inputs).square().mean(dim=1))
    return torch.cat(errors)


test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
calibration_set, detection_set = torch.utils.data.random_split(
    test_dataset, [2000, len(test_dataset) - 2000],
    generator=torch.Generator().manual_seed(42)
)
calibration_loader = DataLoader(calibration_set, batch_size=64)
detection_loader = DataLoader(detection_set, batch_size=64)

model.eval()
threshold = torch.quantile(reconstruction_errors(calibration_loader), 0.95).item()
normal_errors = reconstruction_errors(detection_loader)
anomaly_errors = reconstruction_errors(detection_loader, add_white_patch=True)

false_alarms = (normal_errors > threshold).sum().item()
detected = (anomaly_errors > threshold).sum().item()

print(f'\n异常阈值 = {threshold:.6f}')
print(f'正常样本误报率 = {false_alarms / len(normal_errors):.2%}（{false_alarms}/{len(normal_errors)}）')
print(f'模拟异常检出率 = {detected / len(anomaly_errors):.2%}（{detected}/{len(anomaly_errors)}）')
```

## 三、实验结果与分析

![实验八运行结果](f785336848fd870eab4fc42df4ae2900.png)

### 1. 训练损失与重建效果

运行日志中，第 1 轮的损失为 **0.0209**，第 20 轮为 **0.0056**，整体呈下降趋势。参考代码每轮打印的是最后一个批次的损失，各轮末尾的样本不同，因此日志数值会有波动。

运行截图上排为数字 3、6、8、1、4 的原图，下排为对应的重建图。重建结果保留了数字的主要笔画和轮廓，部分笔画边缘比原图略模糊。

### 2. 异常检测结果

本次运行得到的异常阈值为 **0.010337**。

| 样本类型 | 预测为正常 | 预测为异常 | 合计 |
| --- | ---: | ---: | ---: |
| 正常图像 | 7,587 | 413 | 8,000 |
| 带白块的模拟异常图像 | 0 | 8,000 | 8,000 |

- **正常样本误报率** = 413 ÷ 8,000 ≈ **5.16%**。
- **模拟异常检出率** = 8,000 ÷ 8,000 = **100.00%**。

8,000 张带白块的图像，其重建误差均超过了阈值。正常检测图像中也有 413 张超过阈值，说明正常手写数字的重建误差也会因样本而异。100.00% 的检出率对应本实验设定的左上角 8 × 8 白块，其他尺寸、位置或类型的异常需要单独测试。

## 四、实验小结与心得

### 1. 技术收获

本实验在参考代码末尾加入了逐图误差计算、阈值校准和异常判定。训练时，MSE 用于优化自编码器的重建能力。检测时，每张图像保留一个独立的 MSE 数值，用来判断其重建误差是否超过阈值。

### 2. 实践体会

用一组正常图像确定阈值，再用另一组图像统计检测结果，可以独立评价该阈值的表现。本次运行检出了全部带白块的图像，同时误报了 5.16% 的正常图像。提高阈值可以减少部分误报，也可能漏掉重建误差较小的异常，因此评价检测效果时需要同时观察检出率和误报率。
