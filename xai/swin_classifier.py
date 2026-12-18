import torch
import torch.nn as nn
from torchvision.models import swin_s


def build_swin_s(num_classes: int) -> nn.Module:
    model = swin_s(weights=None)
    model.head = nn.Linear(model.head.in_features, num_classes)
    return model


def load_swin_s_model(model_path: str, device: str = "cpu"):
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        num_classes = int(checkpoint.get("num_classes", 200))
        image_size = int(checkpoint.get("image_size", 224))
    else:
        state_dict = checkpoint
        num_classes = int(state_dict["head.weight"].shape[0])
        image_size = 224

    model = build_swin_s(num_classes)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model, num_classes, image_size
