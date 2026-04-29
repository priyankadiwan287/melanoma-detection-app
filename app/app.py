import streamlit as st
from PIL import Image
import torch
from torchvision import transforms
from torchvision.models import resnet18
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.cm as cm

from model import CustomCNN
from util import generate_gradcam


# =========================
# 🧠 LOAD MODELS
# =========================
@st.cache_resource
def load_models():
    device = torch.device("cpu")

    # Custom CNN
    cnn = CustomCNN()
    cnn.load_state_dict(torch.load("models/custom_cnn.pth", map_location=device))
    cnn.to(device)
    cnn.eval()

    # ResNet
    resnet = resnet18(weights=None)
    resnet.fc = nn.Linear(resnet.fc.in_features, 2)
    resnet.load_state_dict(torch.load("models/resnet_model.pth", map_location=device))
    resnet.to(device)
    resnet.eval()

    return cnn, resnet


# =========================
# 📊 LOAD METRICS
# =========================
def load_metrics():
    try:
        with open("models/metrics.txt") as f:
            lines = f.readlines()
            cnn_acc = float(lines[0].split(":")[1])
            resnet_acc = float(lines[1].split(":")[1])
            return cnn_acc, resnet_acc
    except:
        return None, None


cnn_model, resnet_model = load_models()
cnn_acc, resnet_acc = load_metrics()

classes = ['Benign', 'Malignant']


# =========================
# 🖼️ TRANSFORM
# =========================
transform = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =========================
# 🧠 AI REPORT
# =========================
def generate_ai_report(label, confidence, probs, model_name):

    benign_prob = probs[0] * 100
    malignant_prob = probs[1] * 100

    if label == "Malignant":
        risk = "HIGH RISK ⚠️"
        summary = "The model detected melanoma-like patterns with strong confidence."
        advice = "Consult a dermatologist immediately."
    else:
        risk = "LOW RISK ✅"
        summary = "The lesion appears benign with low-risk characteristics."
        advice = "Monitor periodically."

    return f"""
## 🧠 AI Diagnostic Report

**Model Used:** {model_name}

### 🔍 Prediction
- Class: **{label}**
- Confidence: **{confidence:.2f}%**
- Risk Level: **{risk}**

---

### 📊 Probabilities
- Benign: **{benign_prob:.2f}%**
- Malignant: **{malignant_prob:.2f}%**

---

### 🧠 Interpretation
{summary}

---

### ⚕️ Recommendation
{advice}

---

⚠️ Not a medical diagnosis.
"""


# =========================
# 🎯 UI
# =========================
st.set_page_config(page_title="Melanoma AI", layout="centered")

st.title("🩺 Melanoma Detection System")
st.markdown("Compare Custom CNN vs ResNet")

model_choice = st.selectbox(
    "🧠 Select Model",
    ["Custom CNN", "ResNet"]
)

uploaded_file = st.file_uploader("📤 Upload Image", type=["jpg", "png", "jpeg"])


# =========================
# 🖼️ STORE IMAGE
# =========================
if uploaded_file:
    st.session_state.image = uploaded_file


# =========================
# 🔍 MAIN PIPELINE
# =========================
if "image" in st.session_state:
    device = torch.device("cpu")

    image = Image.open(st.session_state.image).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    img_tensor = transform(image).unsqueeze(0).to(device)

    # =========================
    # MODEL SELECT
    # =========================
    if model_choice == "Custom CNN":
        model = cnn_model
        target_layer = model.features[-1]
        if cnn_acc:
            st.info(f"📊 Test Accuracy (CNN): {cnn_acc:.2f}%")
    else:
        model = resnet_model
        target_layer = model.layer4[-1]
        if resnet_acc:
            st.info(f"📊 Test Accuracy (ResNet): {resnet_acc:.2f}%")

    # =========================
    # 🔍 PREDICTION
    # =========================
    with torch.no_grad():
        output = model(img_tensor)
        probs = F.softmax(output, dim=1).cpu().numpy()[0]

    confidence = np.max(probs) * 100
    pred = np.argmax(probs)
    label = classes[pred]

    # =========================
    # 🎨 RESULT
    # =========================
    st.markdown("## 🔍 Prediction Result")

    if label == "Malignant":
        st.error(f"⚠️ {label} ({confidence:.2f}%)")
    else:
        st.success(f"✅ {label} ({confidence:.2f}%)")

    st.progress(int(confidence))
    st.write(f"📊 Confidence Score: **{confidence:.2f}%**")

    # =========================
    # 📊 PROBABILITY
    # =========================
    st.subheader("📊 Probability Distribution")
    st.write(f"Benign: {probs[0]*100:.2f}%")
    st.write(f"Malignant: {probs[1]*100:.2f}%")

    # =========================
    # 🧠 AI REPORT
    # =========================
    st.markdown(generate_ai_report(label, confidence, probs, model_choice))

    # =========================
    # 🔥 GRAD-CAM (RESEARCH STYLE)
    # =========================
    st.subheader("🔥 Model Attention (Grad-CAM)")

    cam = generate_gradcam(model, img_tensor, target_layer)

    # Normalize CAM
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    # Apply JET colormap
    colormap = cm.get_cmap('jet')
    heatmap = colormap(cam)[:, :, :3]
    heatmap = (heatmap * 255).astype(np.uint8)

    # Resize heatmap
    heatmap_img = Image.fromarray(heatmap).resize((96, 96))

    # Original image
    original = np.array(image.resize((96, 96)))

    # Overlay
    overlay = (0.6 * original + 0.4 * np.array(heatmap_img)).astype(np.uint8)

    st.image(overlay, caption="Grad-CAM Heatmap (Model Focus)", use_container_width=True)


# =========================
# FOOTER
# =========================
st.markdown("---")
st.caption("⚠️ Educational use only. Not a medical diagnosis.")