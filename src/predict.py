import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet18
from PIL import Image

from app.model import CustomCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

classes = ["benign", "malignant"]

transform = transforms.Compose([
    transforms.Resize((224, 224)),   # ✅ FIXED
    transforms.ToTensor(),
])


def load_model(model_type="resnet"):
    if model_type == "cnn":
        model = CustomCNN()
        model.load_state_dict(torch.load("models/melanoma_cnn.pth", map_location=device))
    else:
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(torch.load("models/melanoma_resnet.pth", map_location=device))

    model = model.to(device)
    model.eval()
    return model


def predict_image(image_path, model_type="resnet"):
    model = load_model(model_type)

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)

    confidence, predicted = torch.max(probs, 1)

    return classes[predicted.item()], confidence.item()