from typing import Dict

import cv2
import numpy as np

from utils.face_regions import (
    get_face_landmarks,
    get_region_masks,
)


# ============================================================
# ATTENTION LEVEL CLASSIFICATION
# ============================================================

def classify_attention(
    score: float,
    highest_score: float,
) -> str:
    """
    Convert a numerical regional score into a readable
    attention level.

    Relative thresholds are used because Grad-CAM activation
    values can vary between images.
    """

    if highest_score <= 0:
        return "Low"

    relative_score = score / highest_score

    if relative_score >= 0.80:
        return "Very High"

    if relative_score >= 0.60:
        return "High"

    if relative_score >= 0.35:
        return "Moderate"

    return "Low"


# ============================================================
# REGION METRICS
# ============================================================

def calculate_region_metrics(
    heatmap: np.ndarray,
    region_mask: np.ndarray,
) -> Dict[str, float]:
    """
    Calculate Grad-CAM activation statistics inside one
    facial-region mask.

    The returned values are:

    mean:
        Average activation inside the region.

    max:
        Highest activation inside the region.

    high_ratio:
        Proportion of regional pixels having activation
        greater than or equal to 0.65.

    score:
        Combined regional attention score.
    """

    region_pixels = heatmap[
        region_mask > 0
    ]

    if region_pixels.size == 0:

        return {
            "mean": 0.0,
            "max": 0.0,
            "high_ratio": 0.0,
            "score": 0.0,
        }

    mean_activation = float(
        np.mean(region_pixels)
    )

    maximum_activation = float(
        np.max(region_pixels)
    )

    high_ratio = float(
        np.mean(
            region_pixels >= 0.65
        )
    )

    # Combined score:
    #
    # 70% average regional activation
    # 20% strongest regional activation
    # 10% proportion of highly activated pixels

    score = (
        0.70 * mean_activation
        + 0.20 * maximum_activation
        + 0.10 * high_ratio
    )

    return {
        "mean": mean_activation,
        "max": maximum_activation,
        "high_ratio": high_ratio,
        "score": float(score),
    }


# ============================================================
# MAIN REGION ANALYSIS
# ============================================================

def analyze_regions(
    image_path: str,
    heatmap: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """
    Analyse the raw Grad-CAM heatmap across facial regions.

    Parameters
    ----------
    image_path:
        Path to the original uploaded image.

    heatmap:
        Raw normalized Grad-CAM heatmap returned by
        generate_gradcam().

    Returns
    -------
    A dictionary such as:

    {
        "eyes": {
            "mean": 0.42,
            "max": 0.91,
            "high_ratio": 0.23,
            "score": 0.49,
            "percentage": 24.50,
            "attention_level": "High"
        }
    }
    """

    # --------------------------------------------------------
    # Validate image
    # --------------------------------------------------------

    original_image = cv2.imread(
        image_path
    )

    if original_image is None:

        raise FileNotFoundError(
            f"Could not read image:\n{image_path}"
        )

    # --------------------------------------------------------
    # Validate heatmap
    # --------------------------------------------------------

    if heatmap is None:

        return {}

    heatmap = np.asarray(
        heatmap,
        dtype=np.float32,
    )

    if heatmap.ndim != 2:

        raise ValueError(
            "Grad-CAM heatmap must be a 2D array."
        )

    # --------------------------------------------------------
    # Detect facial landmarks
    # --------------------------------------------------------

    landmarks = get_face_landmarks(
        image_path
    )

    if landmarks is None:

        print(
            "Region analysis skipped: "
            "no face landmarks were detected."
        )

        return {}

    image_height, image_width = (
        original_image.shape[:2]
    )

    # --------------------------------------------------------
    # Resize heatmap to match original image
    # --------------------------------------------------------

    if heatmap.shape != (
        image_height,
        image_width,
    ):

        heatmap = cv2.resize(
            heatmap,
            (
                image_width,
                image_height,
            ),
            interpolation=cv2.INTER_LINEAR,
        )

    # Keep activation values between 0 and 1.

    heatmap = np.nan_to_num(
        heatmap,
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )

    heatmap = np.clip(
        heatmap,
        0.0,
        1.0,
    )

    # --------------------------------------------------------
    # Create facial-region masks
    # --------------------------------------------------------

    region_masks = get_region_masks(
        image_shape=(
            image_height,
            image_width,
        ),
        landmarks=landmarks,
    )

    region_results: Dict[
        str,
        Dict[str, float],
    ] = {}

    # --------------------------------------------------------
    # Calculate each region score
    # --------------------------------------------------------

    for (
        region_name,
        region_mask,
    ) in region_masks.items():

        region_results[region_name] = (
            calculate_region_metrics(
                heatmap=heatmap,
                region_mask=region_mask,
            )
        )

    if not region_results:

        return {}

    # --------------------------------------------------------
    # Find highest and total scores
    # --------------------------------------------------------

    highest_score = max(
        result["score"]
        for result
        in region_results.values()
    )

    total_score = sum(
        result["score"]
        for result
        in region_results.values()
    )

    # --------------------------------------------------------
    # Add percentage and attention level
    # --------------------------------------------------------

    for (
        region_name,
        result,
    ) in region_results.items():

        result["attention_level"] = (
            classify_attention(
                score=result["score"],
                highest_score=highest_score,
            )
        )

        if total_score > 0:

            percentage = (
                result["score"]
                / total_score
            ) * 100

        else:

            percentage = 0.0

        result["percentage"] = round(
            float(percentage),
            2,
        )

    # --------------------------------------------------------
    # Print region results for debugging
    # --------------------------------------------------------

    sorted_results = sorted(
        region_results.items(),
        key=lambda item: item[1]["score"],
        reverse=True,
    )

    print(
        "\n"
        "========== GRAD-CAM REGION SCORES =========="
    )

    for (
        region_name,
        result,
    ) in sorted_results:

        display_name = (
            region_name
            .replace("_", " ")
            .title()
        )

        print(
            f"{display_name:15s} | "
            f"Score: {result['score']:.3f} | "
            f"Contribution: "
            f"{result['percentage']:.2f}% | "
            f"Level: "
            f"{result['attention_level']}"
        )

    print(
        "============================================"
        "\n"
    )
    print("\n========== REGION ANALYSIS ==========")

    for region, data in region_results.items():
        print(region)
        print(data)
   

    return region_results