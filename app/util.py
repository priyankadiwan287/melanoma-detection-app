import torch
import torch.nn.functional as F
import numpy as np
import cv2


def generate_gradcam(model, input_tensor, target_layer):
    model.eval()

    gradients = []
    activations = []

    # =========================
    # 🎯 HOOKS
    # =========================
    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    # Register hooks
    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)

    # =========================
    # 🚀 FORWARD
    # =========================
    output = model(input_tensor)

    # Get predicted class
    pred_class = output.argmax(dim=1)

    # =========================
    # 🔥 BACKWARD
    # =========================
    model.zero_grad()
    class_score = output[0, pred_class]
    class_score.backward()

    # =========================
    # 📊 PROCESS CAM
    # =========================
    grads = gradients[0].cpu().detach().numpy()[0]
    acts = activations[0].cpu().detach().numpy()[0]

    # Global average pooling on gradients
    weights = np.mean(grads, axis=(1, 2))

    cam = np.zeros(acts.shape[1:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * acts[i]

    # =========================
    # 🎨 NORMALIZE
    # =========================
    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (input_tensor.shape[2], input_tensor.shape[3]))

    cam = cam - np.min(cam)
    cam = cam / (np.max(cam) + 1e-8)

    # Cleanup hooks
    forward_handle.remove()
    backward_handle.remove()

    return cam