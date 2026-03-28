import torch
from torchvision import datasets, transforms
from torchvision.models import resnet18
from torch.utils.data import DataLoader
import torch.nn as nn
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import os

from app.model import CustomCNN

os.makedirs("outputs", exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

test_data = datasets.ImageFolder("data/melanoma_cancer_dataset/test", transform=transform)
test_loader = DataLoader(test_data, batch_size=32)

def evaluate_model(model, name):
    model = model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    cm = confusion_matrix(all_labels, all_preds)

    print(f"\n=== {name} ===")
    print("Confusion Matrix:\n", cm)
    print("\nClassification Report:\n")
    print(classification_report(all_labels, all_preds, target_names=["Benign", "Malignant"]))

    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d",
                xticklabels=["Benign", "Malignant"],
                yticklabels=["Benign", "Malignant"])

    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"outputs/{name}_cm.png")
    plt.close()


# 🔥 CNN
cnn_model = CustomCNN()
cnn_model.load_state_dict(torch.load("models/melanoma_cnn.pth", map_location=device))
evaluate_model(cnn_model, "CNN")

# 🔥 RESNET
resnet_model = resnet18(weights=None)
resnet_model.fc = nn.Linear(resnet_model.fc.in_features, 2)
resnet_model.load_state_dict(torch.load("models/melanoma_resnet.pth", map_location=device))
evaluate_model(resnet_model, "ResNet")