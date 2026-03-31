import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import os
import random
import numpy as np
from sklearn.metrics import confusion_matrix
from torchvision.models import resnet18, ResNet18_Weights

from app.model import CustomCNN


# =========================
# 🔒 REPRODUCIBILITY
# =========================
torch.manual_seed(42)
random.seed(42)
np.random.seed(42)


# =========================
# 🎯 BALANCED DATA
# =========================
def get_balanced_subset(dataset, samples_per_class):
    class_indices = {0: [], 1: []}

    for idx, (_, label) in enumerate(dataset):
        class_indices[label].append(idx)

    selected = []
    for label in class_indices:
        selected.extend(random.sample(class_indices[label], samples_per_class))

    return Subset(dataset, selected)


# =========================
# 📊 EVALUATION
# =========================
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = 100 * correct / total
    cm = confusion_matrix(all_labels, all_preds)

    return acc, cm


# =========================
# 🚀 MAIN
# =========================
def main():
    os.makedirs("models", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # =========================
    # 🔄 TRANSFORMS
    # =========================

    train_transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    test_transform = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # =========================
    # 📂 LOAD DATA
    # =========================
    print("👉 Loading dataset...")

    train_full = datasets.ImageFolder("data/melanoma_cancer_dataset/train", transform=train_transform)
    test_full = datasets.ImageFolder("data/melanoma_cancer_dataset/test", transform=test_transform)

    train_data = get_balanced_subset(train_full, 1500)
    test_data = get_balanced_subset(test_full, 300)

    print(f"Train: {len(train_data)} | Test: {len(test_data)}")

    # =========================
    # 📦 DATALOADER
    # =========================
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_data, batch_size=32, num_workers=2, pin_memory=True)

    total_batches = len(train_loader)
    print(f"👉 Total batches: {total_batches}")

    # =========================
    # 🔥 CUSTOM CNN
    # =========================
    print("\n🧠 Custom CNN:\n")

    cnn_model = CustomCNN().to(device)
    print(cnn_model)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        cnn_model.parameters(),
        lr=0.0005,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    print("\n👉 Training CNN...")

    for epoch in range(10):   # 🔥 slightly increased
        cnn_model.train()
        total_loss = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = cnn_model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if batch_idx % 10 == 0:
                print(f"🚀 CNN Epoch {epoch+1} | Batch {batch_idx}/{total_batches}")

        scheduler.step()

        print(f"✅ CNN Epoch {epoch+1} Loss: {total_loss/total_batches:.4f}")

    cnn_acc, cnn_cm = evaluate(cnn_model, test_loader, device)

    torch.save(cnn_model.state_dict(), "models/custom_cnn.pth")

    # =========================
    # 🔥 RESNET
    # =========================
    print("\n🧠 ResNet:\n")

    resnet_model = resnet18(weights=ResNet18_Weights.DEFAULT)

    # partial fine-tuning
    for name, param in resnet_model.named_parameters():
        if "layer4" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    resnet_model.fc = nn.Linear(resnet_model.fc.in_features, 2)
    resnet_model = resnet_model.to(device)

    print(resnet_model)

    optimizer = optim.Adam(
        resnet_model.parameters(),
        lr=0.0005,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    print("\n👉 Training ResNet...")

    for epoch in range(10):
        resnet_model.train()
        total_loss = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = resnet_model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if batch_idx % 10 == 0:
                print(f"🚀 ResNet Epoch {epoch+1} | Batch {batch_idx}/{total_batches}")

        scheduler.step()

        print(f"✅ ResNet Epoch {epoch+1} Loss: {total_loss/total_batches:.4f}")

    resnet_acc, resnet_cm = evaluate(resnet_model, test_loader, device)

    torch.save(resnet_model.state_dict(), "models/resnet_model.pth")

    # =========================
    # 📊 RESULTS
    # =========================
    print("\n🔥 FINAL RESULTS")

    print(f"\nCustom CNN Accuracy : {cnn_acc:.2f}%")
    print("Confusion Matrix:\n", cnn_cm)

    print(f"\nResNet Accuracy     : {resnet_acc:.2f}%")
    print("Confusion Matrix:\n", resnet_cm)


if __name__ == "__main__":
    main()