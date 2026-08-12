import os
import shutil
import uuid
from pathlib import Path

import cv2
import numpy as np

from utils.preprocess import preprocess_xception, preprocess_efficientnet

from utils.predictor import (
    predict_with_model,
    get_model_info,
)


# ============================================================
# CONFIGURATION
# ============================================================

FRAME_FOLDER = Path("static/frames")

# Analyse one frame after every 30 original video frames.
# For a 30 FPS video, this is approximately one frame per second.
FRAME_INTERVAL = 30

# Number of analysed frames displayed on the webpage.
MAX_DISPLAY_FRAMES = 12

# Prevent extremely long videos from processing unlimited frames.
MAX_ANALYSED_FRAMES = 100

CLASS_NAMES = {
    0: "FAKE",
    1: "REAL",
}


# ============================================================
# FOLDER HELPERS
# ============================================================

def prepare_frame_folder() -> Path:
    """
    Create a new unique folder for the current video analysis.

    A separate folder is used for every uploaded video so that frames
    from different requests do not overwrite each other.
    """

    FRAME_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    analysis_id = uuid.uuid4().hex

    current_frame_folder = (
        FRAME_FOLDER / analysis_id
    )

    current_frame_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    return current_frame_folder


def remove_old_frame_folders(
    maximum_folders: int = 10,
) -> None:
    """
    Keep only a limited number of recent frame folders.

    This prevents the static/frames directory from continuously growing.
    """

    if not FRAME_FOLDER.exists():
        return

    folders = [
        folder
        for folder in FRAME_FOLDER.iterdir()
        if folder.is_dir()
    ]

    folders.sort(
        key=lambda folder: folder.stat().st_mtime,
        reverse=True,
    )

    for old_folder in folders[maximum_folders:]:
        try:
            shutil.rmtree(old_folder)
        except OSError as error:
            print(
                f"Could not remove old frame folder "
                f"{old_folder}: {error}"
            )


# ============================================================
# RESULT HELPERS
# ============================================================

def probabilities_to_result(
    probabilities,
) -> dict:
    """
    Convert model probabilities into a structured frame result.

    Expected class order:
        index 0 = FAKE
        index 1 = REAL
    """

    fake_probability = float(
        probabilities[0]
    ) * 100.0

    real_probability = float(
        probabilities[1]
    ) * 100.0

    if fake_probability >= real_probability:
        prediction = "FAKE"
        confidence = fake_probability
        predicted_index = 0

    else:
        prediction = "REAL"
        confidence = real_probability
        predicted_index = 1

    return {
        "prediction": prediction,
        "predicted_index": predicted_index,
        "confidence": confidence,
        "fake_prob": fake_probability,
        "real_prob": real_probability,
    }


def aggregate_model_results(
    frame_results: list,
) -> dict:
    """
    Aggregate frame-level model predictions into one video prediction.

    Final prediction is based primarily on frame voting.

    If fake and real frame counts are equal, the mean probability
    is used as the tie-breaker.
    """

    if not frame_results:
        raise ValueError(
            "No frame predictions were available for aggregation."
        )

    fake_frames = sum(
        result["prediction"] == "FAKE"
        for result in frame_results
    )

    real_frames = sum(
        result["prediction"] == "REAL"
        for result in frame_results
    )

    total_frames = len(frame_results)

    mean_fake_probability = float(
        np.mean([
            result["fake_prob"]
            for result in frame_results
        ])
    )

    mean_real_probability = float(
        np.mean([
            result["real_prob"]
            for result in frame_results
        ])
    )

    fake_frame_percentage = (
        fake_frames / total_frames
    ) * 100.0

    real_frame_percentage = (
        real_frames / total_frames
    ) * 100.0

    # --------------------------------------------------------
    # FINAL VIDEO DECISION
    # --------------------------------------------------------

    if fake_frames > real_frames:
        final_prediction = "FAKE"

    elif real_frames > fake_frames:
        final_prediction = "REAL"

    else:
        # Tie-break using average model probability.
        if mean_fake_probability >= mean_real_probability:
            final_prediction = "FAKE"
        else:
            final_prediction = "REAL"

    # Confidence represents the average model probability
    # supporting the final video class.
    if final_prediction == "FAKE":
        final_confidence = mean_fake_probability
    else:
        final_confidence = mean_real_probability

    # --------------------------------------------------------
    # CONSISTENCY
    # --------------------------------------------------------

    dominant_frames = max(
        fake_frames,
        real_frames,
    )

    frame_consistency = (
        dominant_frames / total_frames
    ) * 100.0

    if frame_consistency >= 90:
        consistency_level = "Very High"

    elif frame_consistency >= 75:
        consistency_level = "High"

    elif frame_consistency >= 60:
        consistency_level = "Moderate"

    else:
        consistency_level = "Low"

    return {
        "prediction": final_prediction,
        "confidence": final_confidence,

        "fake_prob": mean_fake_probability,
        "real_prob": mean_real_probability,

        "fake_frames": int(fake_frames),
        "real_frames": int(real_frames),
        "total_frames": int(total_frames),

        "fake_frame_percentage": fake_frame_percentage,
        "real_frame_percentage": real_frame_percentage,

        "frame_consistency": frame_consistency,
        "consistency_level": consistency_level,
    }


# ============================================================
# FRAME PREDICTION
# ============================================================

def predict_single_frame(
    frame_path: str,
    architecture: str = "efficientnet_b4",
    selected_model: str = "model1",
) -> tuple:
    """
    Run both base model and selected model on one sampled video frame.

    Returns:
        base_result
        proposed_result
    """

    if architecture == "efficientnet_b4":
        frame_tensor = preprocess_efficientnet(frame_path)
    else:
        frame_tensor = preprocess_xception(frame_path)

    base_probabilities = predict_with_model(
        architecture, "base", frame_tensor
    )

    if selected_model == "base":
        proposed_probabilities = base_probabilities
    else:
        proposed_probabilities = predict_with_model(
            architecture, selected_model, frame_tensor
        )

    base_result = probabilities_to_result(
        base_probabilities
    )

    proposed_result = probabilities_to_result(
        proposed_probabilities
    )

    return (
        base_result,
        proposed_result,
    )


# ============================================================
# VIDEO PROCESSING
# ============================================================

def process_video(
    video_path: str,
    architecture: str = "efficientnet_b4",
    selected_model: str = "model1",
    frame_interval: int = FRAME_INTERVAL,
    max_analysed_frames: int = MAX_ANALYSED_FRAMES,
    max_display_frames: int = MAX_DISPLAY_FRAMES,
) -> dict:
    """
    Process a video using the Base and Fine-tuned Xception models.

    Workflow:
        1. Open the video.
        2. Sample frames at the configured interval.
        3. Save each sampled frame.
        4. Preprocess the frame for Xception.
        5. Run Base Xception.
        6. Run Fine-tuned Xception.
        7. Aggregate both model results separately.
        8. Return comparison and frame-analysis statistics.

    The proposed fine-tuned Xception result is used as the final
    application prediction.
    """

    if frame_interval <= 0:
        raise ValueError(
            "frame_interval must be greater than zero."
        )

    if max_analysed_frames <= 0:
        raise ValueError(
            "max_analysed_frames must be greater than zero."
        )

    video_path_object = Path(
        video_path
    )

    if not video_path_object.exists():
        raise FileNotFoundError(
            f"Video file was not found:\n{video_path}"
        )

    remove_old_frame_folders()

    current_frame_folder = (
        prepare_frame_folder()
    )

    capture = cv2.VideoCapture(
        str(video_path_object)
    )

    if not capture.isOpened():
        raise ValueError(
            "OpenCV could not open the uploaded video."
        )

    source_total_frames = int(
        capture.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    source_fps = float(
        capture.get(
            cv2.CAP_PROP_FPS
        )
    )

    video_width = int(
        capture.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    video_height = int(
        capture.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    if source_fps > 0:
        duration_seconds = (
            source_total_frames
            / source_fps
        )
    else:
        duration_seconds = 0.0

    base_frame_results = []
    proposed_frame_results = []

    frame_details = []
    saved_frames = []

    original_frame_number = 0
    analysed_frame_number = 0

    try:

        while True:

            success, frame = capture.read()

            if not success:
                break

            should_analyse = (
                original_frame_number
                % frame_interval
                == 0
            )

            if should_analyse:

                if (
                    analysed_frame_number
                    >= max_analysed_frames
                ):
                    break

                frame_filename = (
                    f"frame_"
                    f"{analysed_frame_number:04d}"
                    f"_source_"
                    f"{original_frame_number:06d}"
                    f".jpg"
                )

                frame_path = (
                    current_frame_folder
                    / frame_filename
                )

                saved_successfully = cv2.imwrite(
                    str(frame_path),
                    frame,
                )

                if not saved_successfully:
                    print(
                        "Warning: Could not save frame:",
                        frame_path,
                    )

                    original_frame_number += 1
                    continue

                try:

                    (
                        base_result,
                        proposed_result,
                    ) = predict_single_frame(
                        str(frame_path),
                        architecture=architecture,
                        selected_model=selected_model,
                    )

                except Exception as error:

                    print(
                        "Frame prediction failed "
                        f"for frame {original_frame_number}:",
                        error,
                    )

                    try:
                        frame_path.unlink()
                    except OSError:
                        pass

                    original_frame_number += 1
                    continue

                base_frame_results.append(
                    base_result
                )

                proposed_frame_results.append(
                    proposed_result
                )

                # Timestamp of the sampled source frame.
                if source_fps > 0:
                    timestamp_seconds = (
                        original_frame_number
                        / source_fps
                    )
                else:
                    timestamp_seconds = 0.0

                static_frame_path = (
                    "/static/frames/"
                    f"{current_frame_folder.name}/"
                    f"{frame_filename}"
                )

                frame_detail = {
                    "analysed_frame_number": (
                        analysed_frame_number + 1
                    ),

                    "source_frame_number": (
                        original_frame_number
                    ),

                    "timestamp_seconds": (
                        timestamp_seconds
                    ),

                    "frame_path": static_frame_path,

                    "base_prediction": (
                        base_result["prediction"]
                    ),

                    "base_confidence": (
                        base_result["confidence"]
                    ),

                    "base_fake_prob": (
                        base_result["fake_prob"]
                    ),

                    "base_real_prob": (
                        base_result["real_prob"]
                    ),

                    "prediction": (
                        proposed_result["prediction"]
                    ),

                    "confidence": (
                        proposed_result["confidence"]
                    ),

                    "fake_prob": (
                        proposed_result["fake_prob"]
                    ),

                    "real_prob": (
                        proposed_result["real_prob"]
                    ),
                }

                frame_details.append(
                    frame_detail
                )

                if (
                    len(saved_frames)
                    < max_display_frames
                ):
                    saved_frames.append(
                        static_frame_path
                    )

                analysed_frame_number += 1

            original_frame_number += 1

    finally:

        capture.release()

    # ========================================================
    # VALIDATE RESULTS
    # ========================================================

    if not proposed_frame_results:
        try:
            shutil.rmtree(
                current_frame_folder
            )
        except OSError:
            pass

        raise ValueError(
            "No video frames could be analysed. "
            "The video may be corrupted, unsupported, empty, "
            "or may not contain readable frames."
        )

    # ========================================================
    # AGGREGATE BASE XCEPTION RESULTS
    # ========================================================

    base_summary = aggregate_model_results(
        base_frame_results
    )

    # ========================================================
    # AGGREGATE PROPOSED XCEPTION RESULTS
    # ========================================================

    proposed_summary = aggregate_model_results(
        proposed_frame_results
    )

    # ========================================================
    # MODEL AGREEMENT
    # ========================================================

    agreeing_frames = sum(
        base_result["prediction"]
        == proposed_result["prediction"]

        for base_result, proposed_result
        in zip(
            base_frame_results,
            proposed_frame_results,
        )
    )

    analysed_total = len(
        proposed_frame_results
    )

    model_agreement_percentage = (
        agreeing_frames
        / analysed_total
    ) * 100.0

    final_models_agree = (
        base_summary["prediction"]
        ==
        proposed_summary["prediction"]
    )

    # ========================================================
    # FINAL RETURN DICTIONARY
    # ========================================================

    return {
        # ----------------------------------------------------
        # FINAL / PROPOSED XCEPTION RESULT
        # ----------------------------------------------------

        "prediction": (
            proposed_summary["prediction"]
        ),

        "confidence": (
            proposed_summary["confidence"]
        ),

        "fake_prob": (
            proposed_summary["fake_prob"]
        ),

        "real_prob": (
            proposed_summary["real_prob"]
        ),

        "fake_frames": (
            proposed_summary["fake_frames"]
        ),

        "real_frames": (
            proposed_summary["real_frames"]
        ),

        "total_frames": (
            proposed_summary["total_frames"]
        ),

        "fake_frame_percentage": (
            proposed_summary[
                "fake_frame_percentage"
            ]
        ),

        "real_frame_percentage": (
            proposed_summary[
                "real_frame_percentage"
            ]
        ),

        "frame_consistency": (
            proposed_summary[
                "frame_consistency"
            ]
        ),

        "consistency_level": (
            proposed_summary[
                "consistency_level"
            ]
        ),

        # ----------------------------------------------------
        # BASE XCEPTION RESULT
        # ----------------------------------------------------

        "base_prediction": (
            base_summary["prediction"]
        ),

        "base_confidence": (
            base_summary["confidence"]
        ),

        "base_fake_prob": (
            base_summary["fake_prob"]
        ),

        "base_real_prob": (
            base_summary["real_prob"]
        ),

        "base_fake_frames": (
            base_summary["fake_frames"]
        ),

        "base_real_frames": (
            base_summary["real_frames"]
        ),

        "base_total_frames": (
            base_summary["total_frames"]
        ),

        "base_fake_frame_percentage": (
            base_summary[
                "fake_frame_percentage"
            ]
        ),

        "base_real_frame_percentage": (
            base_summary[
                "real_frame_percentage"
            ]
        ),

        "base_frame_consistency": (
            base_summary[
                "frame_consistency"
            ]
        ),

        "base_consistency_level": (
            base_summary[
                "consistency_level"
            ]
        ),

        # ----------------------------------------------------
        # COMPARISON
        # ----------------------------------------------------

        "models_agree": final_models_agree,

        "agreeing_frames": int(
            agreeing_frames
        ),

        "disagreeing_frames": int(
            analysed_total - agreeing_frames
        ),

        "model_agreement_percentage": (
            model_agreement_percentage
        ),

        # ----------------------------------------------------
        # VIDEO INFORMATION
        # ----------------------------------------------------

        "source_total_frames": (
            source_total_frames
        ),

        "source_fps": source_fps,

        "duration_seconds": (
            duration_seconds
        ),

        "video_width": video_width,

        "video_height": video_height,

        "frame_interval": frame_interval,

        "analysed_frames": analysed_total,

        # ----------------------------------------------------
        # DISPLAY AND DETAILED ANALYSIS
        # ----------------------------------------------------

        "saved_frames": saved_frames,

        "frame_details": frame_details,

        "frame_folder": str(
            current_frame_folder
        ),
    }