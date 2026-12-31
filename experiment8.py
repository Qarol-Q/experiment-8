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
