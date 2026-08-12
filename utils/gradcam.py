from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn


# ============================================================
# FIND LAST CONVOLUTION LAYER
# ============================================================

def find_last_conv_layer(
    model: nn.Module
) -> nn.Module:
    """
    Find the last Conv2d layer in the model.

    Grad-CAM is usually generated from the last convolutional
    layer because it contains high-level spatial features used
    for the final classification.
    """

    last_conv_layer = None

    for module in model.modules():

        if isinstance(
            module,
            nn.Conv2d
        ):

            last_conv_layer = module

    if last_conv_layer is None:

        raise RuntimeError(
            "No Conv2d layer was found in the model."
        )

    return last_conv_layer


# ============================================================
# GRAD-CAM GENERATION
# ============================================================

def generate_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_image_path: str,
    output_path: str = None,
) -> Tuple[str, np.ndarray]:
    """
    Generate a Grad-CAM heatmap for the model prediction.

    Parameters
    ----------
    model:
        Fine-tuned image classification model.

    input_tensor:
        Preprocessed image tensor with shape:

        [1, channels, height, width]

    original_image_path:
        Path to the original uploaded image.

    output_path:
        Path where the coloured Grad-CAM overlay will be saved.

    Returns
    -------
    output_path:
        Saved Grad-CAM image path.

    heatmap:
        Raw normalized Grad-CAM activation map with values
        between 0 and 1.
    """

    if not output_path or output_path == "static/gradcam/gradcam.jpg":
        import uuid
        output_path = f"static/gradcam/gradcam_{uuid.uuid4().hex}.jpg"

    # --------------------------------------------------------
    # Check the original image
    # --------------------------------------------------------

    original_image = cv2.imread(
        original_image_path
    )

    if original_image is None:

        raise FileNotFoundError(
            f"Could not load original image:\n"
            f"{original_image_path}"
        )

    # --------------------------------------------------------
    # Prepare output directory
    # --------------------------------------------------------

    output_file = Path(
        output_path
    )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Detect model device
    # --------------------------------------------------------

    try:

        device = next(
            model.parameters()
        ).device

    except StopIteration:

        device = torch.device(
            "cpu"
        )

    # --------------------------------------------------------
    # Prepare model and input
    # --------------------------------------------------------

    model.eval()

    input_tensor = input_tensor.to(
        device
    )

    # --------------------------------------------------------
    # Select target convolution layer
    # --------------------------------------------------------

    target_layer = find_last_conv_layer(
        model
    )

    activations = []
    gradients = []

    # --------------------------------------------------------
    # Hook functions
    # --------------------------------------------------------

    def forward_hook(
        module,
        module_input,
        module_output
    ):
        """
        Save feature maps produced by the target convolution layer.
        """

        activations.append(
            module_output.detach()
        )

    def backward_hook(
        module,
        grad_input,
        grad_output
    ):
        """
        Save gradients flowing back through the target layer.
        """

        gradients.append(
            grad_output[0].detach()
        )

    forward_handle = target_layer.register_forward_hook(
        forward_hook
    )

    backward_handle = (
        target_layer.register_full_backward_hook(
            backward_hook
        )
    )

    try:

        # ----------------------------------------------------
        # Forward pass
        # ----------------------------------------------------

        model.zero_grad(
            set_to_none=True
        )

        output = model(
            input_tensor
        )

        # Some models may return tuples or objects.

        if isinstance(
            output,
            tuple
        ):

            output = output[0]

        if not isinstance(
            output,
            torch.Tensor
        ):

            raise TypeError(
                "Model output must be a torch.Tensor."
            )

        if output.ndim != 2:

            raise ValueError(
                "Expected model output with shape "
                "[batch_size, number_of_classes]."
            )

        # ----------------------------------------------------
        # Get predicted class
        # ----------------------------------------------------

        predicted_class = (
            output
            .argmax(
                dim=1
            )
            .item()
        )

        # ----------------------------------------------------
        # Backward pass for predicted class
        # ----------------------------------------------------

        class_score = output[
            0,
            predicted_class
        ]

        class_score.backward()

        # ----------------------------------------------------
        # Validate captured tensors
        # ----------------------------------------------------

        if not activations:

            raise RuntimeError(
                "No activations were captured from "
                "the target convolution layer."
            )

        if not gradients:

            raise RuntimeError(
                "No gradients were captured from "
                "the target convolution layer."
            )

        feature_maps = activations[-1]

        gradient_values = gradients[-1]

        # ----------------------------------------------------
        # Validate tensor shapes
        # ----------------------------------------------------

        if feature_maps.ndim != 4:

            raise ValueError(
                "Expected activation tensor with shape "
                "[batch, channels, height, width]."
            )

        if gradient_values.ndim != 4:

            raise ValueError(
                "Expected gradient tensor with shape "
                "[batch, channels, height, width]."
            )

        # ----------------------------------------------------
        # Calculate channel weights
        # ----------------------------------------------------

        pooled_gradients = torch.mean(
            gradient_values,
            dim=(
                0,
                2,
                3
            )
        )

        # ----------------------------------------------------
        # Weight the activation channels
        # ----------------------------------------------------

        weighted_activations = (
            feature_maps
            * pooled_gradients.view(
                1,
                -1,
                1,
                1
            )
        )

        # ----------------------------------------------------
        # Combine weighted feature maps
        # ----------------------------------------------------

        heatmap_tensor = torch.mean(
            weighted_activations,
            dim=1
        ).squeeze(
            dim=0
        )

        # Keep only positive influences.

        heatmap_tensor = torch.relu(
            heatmap_tensor
        )

        heatmap = (
            heatmap_tensor
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float32
            )
        )

        # ----------------------------------------------------
        # Normalize heatmap to 0-1
        # ----------------------------------------------------

        minimum = float(
            np.min(
                heatmap
            )
        )

        maximum = float(
            np.max(
                heatmap
            )
        )

        if maximum > minimum:

            heatmap = (
                heatmap - minimum
            ) / (
                maximum - minimum
            )

        else:

            heatmap = np.zeros_like(
                heatmap,
                dtype=np.float32
            )

        heatmap = np.nan_to_num(
            heatmap,
            nan=0.0,
            posinf=1.0,
            neginf=0.0
        )

        heatmap = np.clip(
            heatmap,
            0.0,
            1.0
        ).astype(
            np.float32
        )

        # ----------------------------------------------------
        # Resize heatmap to original-image size
        # ----------------------------------------------------

        image_height, image_width = (
            original_image.shape[:2]
        )

        resized_heatmap = cv2.resize(
            heatmap,
            (
                image_width,
                image_height
            ),
            interpolation=cv2.INTER_LINEAR
        )

        resized_heatmap = np.clip(
            resized_heatmap,
            0.0,
            1.0
        ).astype(
            np.float32
        )

        # ----------------------------------------------------
        # Create coloured heatmap
        # ----------------------------------------------------

        coloured_heatmap = cv2.applyColorMap(
            np.uint8(
                resized_heatmap * 255
            ),
            cv2.COLORMAP_JET
        )

        # ----------------------------------------------------
        # Blend Grad-CAM with original image
        # ----------------------------------------------------

        overlay = cv2.addWeighted(
            original_image,
            0.55,
            coloured_heatmap,
            0.45,
            0
        )

        # ----------------------------------------------------
        # Save Grad-CAM image
        # ----------------------------------------------------

        save_successful = cv2.imwrite(
            str(
                output_file
            ),
            overlay
        )

        if not save_successful:

            raise RuntimeError(
                f"Could not save Grad-CAM image to:\n"
                f"{output_file}"
            )

        print(
            "\n"
            "========== GRAD-CAM GENERATED =========="
        )

        print(
            f"Predicted class index: "
            f"{predicted_class}"
        )

        print(
            f"Target layer: "
            f"{target_layer.__class__.__name__}"
        )

        print(
            f"Raw heatmap size: "
            f"{heatmap.shape}"
        )

        print(
            f"Resized heatmap size: "
            f"{resized_heatmap.shape}"
        )

        print(
            f"Grad-CAM saved to: "
            f"{output_file}"
        )

        print(
            "========================================"
            "\n"
        )

        # Return the resized numerical heatmap because the
        # region analyzer works with original-image coordinates.

        return (
            str(
                output_file
            ),
            resized_heatmap
        )

    finally:

        # Always remove hooks after generating Grad-CAM.

        forward_handle.remove()

        backward_handle.remove()