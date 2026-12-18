import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from xai.swin_classifier import load_swin_s_model

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_preprocess_transform(image_size: int = 224):
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _make_transparent_overlay(cam_map: np.ndarray, cmap_name: str = "jet", floor: float = 0.15, max_alpha: float = 0.65):
    """Map a normalized [0, 1] heatmap to RGBA with low values faded to transparent."""
    rgba = plt.get_cmap(cmap_name)(cam_map)
    alpha = np.clip((cam_map - floor) / (1.0 - floor), 0.0, 1.0) * max_alpha
    rgba[..., 3] = alpha
    return rgba


def visualize_swin_attention(
    image_path: str,
    save_path: str | None = None,
    model: torch.nn.Module | None = None,
    model_path: str | None = None,
    image_size: int = 224,
    class_names: dict | None = None,
    gamma: float = 1.0,
    show_plot: bool = False,
):
    """Generate a high-resolution LayerCAM explanation heatmap for torchvision Swin-S.

    Uses Stage 3 (14x14 spatial resolution, before final Stage 4 global window mixing)
    with element-wise positive gradients (LayerCAM) to avoid the coarse 7x7 cross-band
    bleeding seen with standard Grad-CAM on Swin's final norm layer.
    """
    if model is None:
        if model_path is None:
            raise ValueError("Either 'model' or 'model_path' must be provided.")
        model, _, image_size = load_swin_s_model(model_path, device="cpu")

    device = next(model.parameters()).device
    model.eval()

    image = Image.open(image_path).convert("RGB")
    input_tensor = get_preprocess_transform(image_size)(image).unsqueeze(0).to(device)
    input_tensor.requires_grad_(True)

    activations = []
    gradients = []

    def forward_hook(module, inp, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    # Stage 3 block output is [B, 14, 14, 384] for 224x224 inputs (4x finer than Stage 4's 7x7).
    target_layer = model.features[5][-4]
    fwd_handle = target_layer.register_forward_hook(forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=-1)
        pred_idx = int(torch.argmax(probs, dim=-1).item())
        confidence = float(probs[0, pred_idx].item())

        score = logits[0, pred_idx]
        score.backward()
    finally:
        fwd_handle.remove()
        bwd_handle.remove()

    if not activations or not gradients:
        raise RuntimeError("Failed to capture LayerCAM activations or gradients.")

    act = activations[0].detach()[0]   # [H, W, C]
    grad = gradients[0].detach()[0]    # [H, W, C]

    # LayerCAM: weight activations element-wise by positive gradients (no global pooling).
    cam = F.relu((F.relu(grad) * act).sum(dim=-1)).cpu().numpy()

    cam_min, cam_max = cam.min(), cam.max()
    if cam_max - cam_min > 1e-8:
        cam = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam = np.zeros_like(cam)

    if gamma != 1.0:
        cam = np.power(cam, gamma)

    display_size = (384, 384)
    cam_resized = cv2.resize(cam, display_size, interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)
    resized_img = np.array(image.resize(display_size))

    label = f"Class {pred_idx + 1}"
    if class_names and pred_idx in class_names:
        label = class_names[pred_idx]

    overlay_rgba = _make_transparent_overlay(cam_resized)

    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.imshow(cam_resized, cmap="jet", vmin=0.0, vmax=1.0)
    plt.title("LayerCAM Heatmap (14x14)")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(resized_img)
    plt.imshow(overlay_rgba)
    plt.title(f"Overlay: {label} ({confidence:.1%})")
    plt.axis("off")

    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(os.path.dirname(image_path), "swin_layercam_heatmap.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show_plot:
        plt.show()
    else:
        plt.close()

    return cam_resized
