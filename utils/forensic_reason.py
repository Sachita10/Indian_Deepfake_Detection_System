from typing import Dict


# ============================================================
# REGION-SPECIFIC FORENSIC IMPORTANCE
# ============================================================

REGION_IMPORTANCE = {

    "eyes": (
        "The eye region is important because deepfake generation "
        "can produce irregular eyelid boundaries, inconsistent "
        "reflections, unnatural shadows, asymmetric details, or "
        "poor blending around the eye sockets."
    ),

    "nose": (
        "The nose is an important anatomical region because it "
        "contains complex contours, highlights, shadows and fine "
        "texture. Manipulated faces may show inconsistent geometry, "
        "lighting or blending around the nose bridge, nostrils and "
        "nose tip."
    ),

    "mouth": (
        "The mouth is important because generated or face-swapped "
        "images may contain blurred lip boundaries, unnatural teeth, "
        "inconsistent lip texture, expression mismatch or poor "
        "blending around the mouth."
    ),

    "skin_texture": (
        "Skin texture is important for evaluating pore consistency, "
        "fine detail, smoothness, compression patterns, colour "
        "transitions and illumination continuity. Artificially "
        "generated faces may appear over-smoothed or locally "
        "inconsistent."
    ),

    "jawline": (
        "The jawline is important because many face-swapping methods "
        "introduce boundary artifacts, shape inconsistencies or "
        "blending errors where the generated face meets the original "
        "head and neck."
    ),

    "hairline": (
        "The hairline is important because synthesis and face "
        "replacement may produce irregular transitions between facial "
        "skin, forehead and hair. However, MediaPipe FaceMesh only "
        "approximates this area and does not directly detect hair."
    ),
}


# ============================================================
# DISPLAY NAME HELPER
# ============================================================

def display_region_name(
    region_name: str
) -> str:
    """
    Convert an internal region name into readable text.

    Example:
        skin_texture -> Skin Texture
    """

    return (
        region_name
        .replace("_", " ")
        .title()
    )


# ============================================================
# REGION INTERPRETATION
# ============================================================

def build_region_interpretation(
    region_name: str,
    attention_level: str,
    rank: int,
    total_regions: int,
) -> str:
    """
    Build a deterministic interpretation for one facial region.
    """

    readable_name = display_region_name(
        region_name
    )

    if attention_level == "Very High":

        observation = (
            f"The {readable_name.lower()} received very high "
            "model attention. This region was one of the strongest "
            "contributors to the final classification."
        )

    elif attention_level == "High":

        observation = (
            f"The {readable_name.lower()} received high attention "
            "and made a substantial contribution to the model's "
            "prediction."
        )

    elif attention_level == "Moderate":

        observation = (
            f"The {readable_name.lower()} received moderate attention. "
            "It provided supporting visual evidence but was not the "
            "model's primary focus."
        )

    else:

        observation = (
            f"The {readable_name.lower()} received relatively low "
            "attention. This indicates that it contributed less strongly "
            "to the final prediction."
        )

    ranking_text = (
        f"It ranked {rank} out of {total_regions} analysed "
        "facial regions."
    )

    importance_text = REGION_IMPORTANCE.get(
        region_name,
        (
            "This facial region may provide useful information about "
            "geometry, texture, lighting and blending consistency."
        )
    )

    return (
        f"{observation} "
        f"{ranking_text} "
        f"{importance_text}"
    )


# ============================================================
# FALLBACK REPORT
# ============================================================

def generate_fallback_report(
    prediction: str,
    confidence: float,
) -> str:
    """
    Generate a report when facial-region analysis is unavailable.
    """

    return (
        "<h1>Image Forensic Analysis Report</h1>"

        "<h2>Classification Result</h2>"

        f"<p>"
        f"The model classified the uploaded image as "
        f"<strong>{prediction.upper()}</strong> with "
        f"<strong>{confidence:.2f}% confidence</strong>."
        f"</p>"

        "<h2>Facial Region Analysis</h2>"

        "<p>"
        "Detailed facial-region analysis could not be generated. "
        "This may occur when no clear frontal face is detected, "
        "the face is too small, the image is heavily blurred, or "
        "the Grad-CAM heatmap is unavailable."
        "</p>"

        "<h2>Important Limitation</h2>"

        "<p>"
        "Grad-CAM identifies image regions that influenced the "
        "neural network's decision. It does not independently prove "
        "that an image is authentic or manipulated."
        "</p>"
    )


# ============================================================
# MAIN FORENSIC REPORT GENERATOR
# ============================================================

def generate_forensic_reason(
    prediction: str,
    confidence: float,
    region_results: Dict[
        str,
        Dict[str, float]
    ],
) -> str:
    """
    Generate a complete rule-based HTML forensic explanation.

    Parameters
    ----------
    prediction:
        Final model prediction, normally REAL or FAKE.

    confidence:
        Final prediction confidence as a percentage.

    region_results:
        Dictionary returned by analyze_regions().

    Returns
    -------
    HTML string ready to display in Flask and pass to the PDF
    report generator.
    """

    prediction = str(
        prediction
    ).upper()

    confidence = float(
        confidence
    )

    if not region_results:

        return generate_fallback_report(
            prediction=prediction,
            confidence=confidence,
        )

    # --------------------------------------------------------
    # Sort regions from highest to lowest score
    # --------------------------------------------------------

    sorted_regions = sorted(
        region_results.items(),
        key=lambda item: item[1].get(
            "score",
            0.0
        ),
        reverse=True,
    )

    total_regions = len(
        sorted_regions
    )

    # Safety check in case an empty dictionary reaches here.

    if total_regions == 0:

        return generate_fallback_report(
            prediction=prediction,
            confidence=confidence,
        )

    # --------------------------------------------------------
    # Highest and lowest attention regions
    # --------------------------------------------------------

    top_regions = sorted_regions[:2]

    if total_regions >= 2:

        lower_regions = sorted_regions[-2:]

    else:

        lower_regions = sorted_regions

    top_region_names = [
        display_region_name(
            region_name
        )
        for region_name, _ in top_regions
    ]

    lower_region_names = [
        display_region_name(
            region_name
        )
        for region_name, _ in lower_regions
    ]

    first_top_region = (
        top_region_names[0]
    )

    if len(top_region_names) > 1:

        second_top_region = (
            top_region_names[1]
        )

    else:

        second_top_region = (
            first_top_region
        )

    # --------------------------------------------------------
    # Start HTML report
    # --------------------------------------------------------

    report_parts = []

    report_parts.append(
        "<h1>Image Forensic Analysis Report</h1>"
    )

    # --------------------------------------------------------
    # Classification result
    # --------------------------------------------------------

    report_parts.append(
        "<h2>Classification Result</h2>"
    )

    report_parts.append(
        "<p>"
        f"The proposed EfficientNet-B4 model classified the uploaded "
        f"image as <strong>{prediction}</strong> with "
        f"<strong>{confidence:.2f}% confidence</strong>."
        "</p>"
    )

    # --------------------------------------------------------
    # Grad-CAM attention summary
    # --------------------------------------------------------

    report_parts.append(
        "<h2>Grad-CAM Attention Summary</h2>"
    )

    report_parts.append(
        "<p>"
        "The Grad-CAM analysis shows which facial regions had the "
        "strongest influence on the model's decision. The highest "
        f"measured attention was observed in the "
        f"<strong>{first_top_region}</strong> and "
        f"<strong>{second_top_region}</strong> regions."
        "</p>"
    )

    report_parts.append(
        "<p>"
        "Higher Grad-CAM activation indicates that a region had a "
        "stronger effect on the neural network's output. It does not "
        "automatically mean that the highlighted area contains a "
        "deepfake artifact."
        "</p>"
    )

    # --------------------------------------------------------
    # Highest-attention region list
    # --------------------------------------------------------

    report_parts.append(
        "<h2>Regions of Highest Attention</h2>"
    )

    report_parts.append(
        "<ul>"
    )

    for region_name, result in top_regions:

        readable_name = display_region_name(
            region_name
        )

        percentage = float(
            result.get(
                "percentage",
                0.0
            )
        )

        attention_level = str(
            result.get(
                "attention_level",
                "Low"
            )
        )

        score = float(
            result.get(
                "score",
                0.0
            )
        )

        report_parts.append(
            "<li>"
            f"<strong>{readable_name}</strong>: "
            f"{percentage:.2f}% relative contribution, "
            f"{attention_level} attention, "
            f"regional score {score:.3f}."
            "</li>"
        )

    report_parts.append(
        "</ul>"
    )

    # --------------------------------------------------------
    # Detailed regional analysis
    # --------------------------------------------------------

    report_parts.append(
        "<h2>Detailed Facial Region Analysis</h2>"
    )

    for rank, (
        region_name,
        result,
    ) in enumerate(
        sorted_regions,
        start=1,
    ):

        readable_name = display_region_name(
            region_name
        )

        attention_level = str(
            result.get(
                "attention_level",
                "Low"
            )
        )

        percentage = float(
            result.get(
                "percentage",
                0.0
            )
        )

        score = float(
            result.get(
                "score",
                0.0
            )
        )

        mean_activation = float(
            result.get(
                "mean",
                0.0
            )
        )

        maximum_activation = float(
            result.get(
                "max",
                0.0
            )
        )

        high_ratio = float(
            result.get(
                "high_ratio",
                0.0
            )
        ) * 100

        interpretation = (
            build_region_interpretation(
                region_name=region_name,
                attention_level=attention_level,
                rank=rank,
                total_regions=total_regions,
            )
        )

        report_parts.append(
            f"<h3>{rank}. {readable_name}</h3>"
        )

        report_parts.append(
            "<ul>"
            f"<li><strong>Attention level:</strong> "
            f"{attention_level}</li>"
            f"<li><strong>Relative contribution:</strong> "
            f"{percentage:.2f}%</li>"
            f"<li><strong>Combined regional score:</strong> "
            f"{score:.3f}</li>"
            f"<li><strong>Average activation:</strong> "
            f"{mean_activation:.3f}</li>"
            f"<li><strong>Maximum activation:</strong> "
            f"{maximum_activation:.3f}</li>"
            f"<li><strong>Highly activated pixels:</strong> "
            f"{high_ratio:.2f}%</li>"
            "</ul>"
        )

        report_parts.append(
            f"<p>{interpretation}</p>"
        )

    # --------------------------------------------------------
    # Prediction-specific interpretation
    # --------------------------------------------------------

    report_parts.append(
        "<h2>Model Interpretation</h2>"
    )

    if prediction == "REAL":

        report_parts.append(
            "<p>"
            f"The REAL classification was primarily influenced by "
            f"the {first_top_region.lower()} and "
            f"{second_top_region.lower()} regions. The model appears "
            "to have used facial geometry, texture, boundary and "
            "illumination characteristics within these areas as "
            "evidence supporting the REAL prediction."
            "</p>"
        )

    elif prediction == "FAKE":

        report_parts.append(
            "<p>"
            f"The FAKE classification was primarily influenced by "
            f"the {first_top_region.lower()} and "
            f"{second_top_region.lower()} regions. These areas may "
            "contain visual patterns that the model learned to "
            "associate with manipulated or synthetically generated "
            "faces."
            "</p>"
        )

    else:

        report_parts.append(
            "<p>"
            f"The classification was primarily influenced by the "
            f"{first_top_region.lower()} and "
            f"{second_top_region.lower()} regions."
            "</p>"
        )

    # --------------------------------------------------------
    # Lower-attention regions
    # --------------------------------------------------------

    lower_names_text = ", ".join(
        lower_region_names
    )

    report_parts.append(
        "<p>"
        f"The comparatively lower-attention regions were "
        f"<strong>{lower_names_text}</strong>. Lower attention means "
        "that these areas influenced the decision less strongly. "
        "It does not mean that those regions are necessarily free "
        "from manipulation artifacts."
        "</p>"
    )

    # --------------------------------------------------------
    # Reliability statement
    # --------------------------------------------------------

    report_parts.append(
        "<h2>Reliability of the Explanation</h2>"
    )

    report_parts.append(
        "<p>"
        "The regional measurements were calculated from the raw "
        "Grad-CAM activation map. MediaPipe FaceMesh was used to "
        "identify facial landmarks, and filled regional masks were "
        "used to measure activation across complete facial areas. "
        "The textual explanation was generated through fixed, "
        "deterministic rules and does not depend on a large language "
        "model."
        "</p>"
    )

    # --------------------------------------------------------
    # Conclusion
    # --------------------------------------------------------

    report_parts.append(
        "<h2>Forensic Conclusion</h2>"
    )

    report_parts.append(
        "<p>"
        f"The model's final verdict is "
        f"<strong>{prediction}</strong> with "
        f"<strong>{confidence:.2f}% confidence</strong>. "
        f"The strongest measured decision evidence was located in "
        f"the {first_top_region.lower()} and "
        f"{second_top_region.lower()} regions."
        "</p>"
    )

    # --------------------------------------------------------
    # Limitation
    # --------------------------------------------------------

    report_parts.append(
        "<h2>Important Limitation</h2>"
    )

    report_parts.append(
        "<p>"
        "Grad-CAM explains which regions influenced the neural "
        "network's prediction, but it does not independently prove "
        "that an image is authentic or manipulated. A complete "
        "forensic decision should also consider metadata, compression "
        "analysis, frequency analysis, source verification and "
        "results from additional detection models."
        "</p>"
    )

    return "".join(
        report_parts
    )