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
