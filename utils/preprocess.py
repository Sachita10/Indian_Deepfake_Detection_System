from PIL import Image

from torchvision import transforms


# ==========================================
# XCEPTION PREPROCESSING
# ==========================================

xception_transform = transforms.Compose([
    transforms.Resize((299, 299)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# ==========================================
# EFFICIENTNET PREPROCESSING
# ==========================================

efficientnet_transform = transforms.Compose([
    transforms.Resize((380, 380)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# XCEPTION IMAGE
# ==========================================

def preprocess_xception(image_path):

    image = Image.open(image_path).convert("RGB")

    image = xception_transform(image)

    image = image.unsqueeze(0)

    return image


# ==========================================
# EFFICIENTNET IMAGE
# ==========================================

def preprocess_efficientnet(image_path):

    image = Image.open(image_path).convert("RGB")

    image = efficientnet_transform(image)

    image = image.unsqueeze(0)

    return image


# ==========================================
# BACKWARD COMPATIBILITY
# ==========================================

def preprocess_image(image_path):

    return preprocess_xception(image_path)