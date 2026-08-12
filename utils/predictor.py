from pathlib import Path
import os
import torch
import torch.nn.functional as F
import timm

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# =====================================================
# CENTRAL MODEL CONFIGURATION
# =====================================================

MODEL_DIR = Path("model")

MODEL_CONFIG = {
    "efficientnet_b4": {
        "display_name": "EfficientNet-B4",
        "models": {
            "base": {
                "display_name": "Base Model",
                "training_description": "FaceForensics++",
                "checkpoint": MODEL_DIR / "best_efficientnetb4.pth",
            },
            "model1": {
                "display_name": "Model 1",
                "training_description": (
                    "FaceForensics++ → Uncompressed Images "
                    "→ Compression Images → HAV Fine-tuning"
                ),
                "checkpoint": MODEL_DIR / "best_efficientnetb4_balanced.pth",
            },
            "model2": {
                "display_name": "Model 2",
                "training_description": (
                    "FaceForensics++ → Custom Uncompressed "
                    "→ HAV → Compression Images"
                ),
                "checkpoint": MODEL_DIR / "FINAL_MODEL1_efficientnet_b4_BEST.pth",
            },
            "model3": {
                "display_name": "Model 3",
                "training_description": (
                    "FaceForensics++ → Custom Uncompressed "
                    "→ Custom Video Frames → HAV → Compression Images"
                ),
                "checkpoint": MODEL_DIR / "FINAL_MODEL2_efficientnet_b4_BEST.pth",
            },
            "model4": {
                "display_name": "Model 4",
                "training_description": (
                    "FaceForensics++ → Custom Video Frames → HAV"
                ),
                "checkpoint": MODEL_DIR / "FINAL_MODEL3_efficientnet_b4_BEST.pth",
            },
        },
    },
    "xception": {
        "display_name": "Xception",
        "models": {
            "base": {
                "display_name": "Base Model",
                "training_description": "FaceForensics++",
                "checkpoint": MODEL_DIR / "best_xception.pth",
            },
            "model1": {
                "display_name": "Model 1",
                "training_description": (
                    "FaceForensics++ → Uncompressed Images "
                    "→ Compression Images → HAV Fine-tuning"
                ),
                "checkpoint": MODEL_DIR / "best_xception_balanced.pth",
            },
            "model2": {
                "display_name": "Model 2",
                "training_description": (
                    "FaceForensics++ → Custom Uncompressed "
                    "→ HAV → Compression Images"
                ),
                "checkpoint": MODEL_DIR / "FINAL_MODEL1_xception_BEST.pth",
            },
            "model3": {
                "display_name": "Model 3",
                "training_description": (
                    "FaceForensics++ → Custom Uncompressed "
                    "→ Custom Video Frames → HAV → Compression Images"
                ),
                "checkpoint": MODEL_DIR / "FINAL_MODEL2_xception_BEST.pth",
            },
            "model4": {
                "display_name": "Model 4",
                "training_description": (
                    "FaceForensics++ → Custom Video Frames → HAV"
                ),
                "checkpoint": MODEL_DIR / "FINAL_MODEL3_xception_BEST.pth",
            },
        },
    },
}

# Model instance cache dictionary
loaded_models = {}

def get_model_info(architecture: str, selected_model: str) -> dict:
    """
    Retrieve model metadata for a given architecture and model key.
    """
    if architecture not in MODEL_CONFIG:
        raise ValueError(f"Invalid architecture: '{architecture}'")
    if selected_model not in MODEL_CONFIG[architecture]["models"]:
        raise ValueError(f"Invalid model selection: '{selected_model}' for architecture '{architecture}'")

    arch_config = MODEL_CONFIG[architecture]
    model_config = arch_config["models"][selected_model]
    checkpoint_path = Path(model_config["checkpoint"])

    return {
        "architecture_key": architecture,
        "architecture_display_name": arch_config["display_name"],
        "selected_model_key": selected_model,
        "selected_model_display_name": model_config["display_name"],
        "training_sequence": model_config["training_description"],
        "checkpoint_path": checkpoint_path,
        "checkpoint_filename": checkpoint_path.name,
    }


def get_model(architecture: str = "efficientnet_b4", selected_model: str = "model1"):
    """
    Load lazily and cache trained PyTorch model instances.
    """
    info = get_model_info(architecture, selected_model)
    cache_key = (architecture, selected_model)

    if cache_key in loaded_models:
        return loaded_models[cache_key]

    checkpoint_path = info["checkpoint_path"]
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"The selected model weight file could not be found. "
            f"Please verify that the checkpoint exists in the model folder: {checkpoint_path}"
        )

    print(
        f"[Model Loader] Loading model: architecture={architecture}, "
        f"selected_model={selected_model}, checkpoint={info['checkpoint_filename']}, device={device}"
    )

    from torchvision.models import efficientnet_b4

    if architecture == "efficientnet_b4":
        model = efficientnet_b4(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = torch.nn.Linear(in_features, 2)
    elif architecture == "xception":
        model = timm.create_model(
            "xception",
            pretrained=False,
            num_classes=2
        )
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    loaded_models[cache_key] = model
    return model


# =====================================================
# COMMON PREDICT FUNCTION
# =====================================================

def predict(model, image_tensor):
    image_tensor = image_tensor.to(device)
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = F.softmax(outputs, dim=1)
    return probs.cpu().numpy()[0]


def predict_with_model(architecture: str, selected_model: str, image_tensor: torch.Tensor):
    model = get_model(architecture, selected_model)
    return predict(model, image_tensor)


# =====================================================
# BACKWARD COMPATIBILITY HELPERS
# =====================================================

def predict_base_xception(image):
    return predict_with_model("xception", "base", image)

def predict_finetuned_xception(image):
    return predict_with_model("xception", "model1", image)

def predict_base_efficientnet(image):
    return predict_with_model("efficientnet_b4", "base", image)

def predict_finetuned_efficientnet(image):
    return predict_with_model("efficientnet_b4", "model1", image)

def get_base_xception():
    return get_model("xception", "base")

def get_finetuned_xception():
    return get_model("xception", "model1")

def get_base_efficientnet():
    return get_model("efficientnet_b4", "base")

def get_finetuned_efficientnet():
    return get_model("efficientnet_b4", "model1")