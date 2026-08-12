import numpy as np

from utils.preprocess import (
    preprocess_xception,
    preprocess_efficientnet
)

from utils.predictor import (

    predict_base_xception,
    predict_finetuned_xception,

    predict_base_efficientnet,
    predict_finetuned_efficientnet
)


CLASS_NAMES = [
    "FAKE",
    "REAL"
]

def probability_to_result(prob):

    fake = float(prob[0]) * 100

    real = float(prob[1]) * 100

    if fake > real:

        return {

            "prediction": "FAKE",

            "confidence": fake,

            "fake_prob": fake,

            "real_prob": real

        }

    else:

        return {

            "prediction": "REAL",

            "confidence": real,

            "fake_prob": fake,

            "real_prob": real

        }
    

def predict_image_ensemble(image_path):

    xception_image = preprocess_xception(image_path)

    efficientnet_image = preprocess_efficientnet(image_path)

    # =====================================================
    # XCEPTION PREDICTIONS
    # =====================================================

    base_xception_prob = predict_base_xception(
        xception_image
    )

    finetuned_xception_prob = predict_finetuned_xception(
        xception_image
    )

    # =====================================================
    # EFFICIENTNET PREDICTIONS
    # =====================================================

    base_efficientnet_prob = predict_base_efficientnet(
        efficientnet_image
    )

    finetuned_efficientnet_prob = predict_finetuned_efficientnet(
        efficientnet_image
    )

    # =====================================================
    # CONVERT TO RESULTS
    # =====================================================

    base_xception = probability_to_result(
        base_xception_prob
    )

    finetuned_xception = probability_to_result(
        finetuned_xception_prob
    )

    base_efficientnet = probability_to_result(
        base_efficientnet_prob
    )

    finetuned_efficientnet = probability_to_result(
        finetuned_efficientnet_prob
    )

    # =====================================================
    # MAJORITY VOTING
    # =====================================================

    predictions = [

        base_xception["prediction"],

        finetuned_xception["prediction"],

        base_efficientnet["prediction"],

        finetuned_efficientnet["prediction"]

    ]

    fake_votes = predictions.count("FAKE")

    real_votes = predictions.count("REAL")

        # =====================================================
    # FINAL DECISION
    # =====================================================

    if fake_votes > real_votes:

        final_prediction = "FAKE"

    elif real_votes > fake_votes:

        final_prediction = "REAL"

    else:

        # Tie
        if (

            finetuned_xception["confidence"]

            >

            finetuned_efficientnet["confidence"]

        ):

            final_prediction = finetuned_xception[
                "prediction"
            ]

        else:

            final_prediction = finetuned_efficientnet[
                "prediction"
            ]

    # =====================================================
    # FINAL CONFIDENCE
    # =====================================================

    confidences = [

        base_xception["confidence"],

        finetuned_xception["confidence"],

        base_efficientnet["confidence"],

        finetuned_efficientnet["confidence"]

    ]

    final_confidence = max(confidences)

    return {

        "prediction": final_prediction,

        "confidence": final_confidence,

        "base_xception": base_xception,

        "finetuned_xception": finetuned_xception,

        "base_efficientnet": base_efficientnet,

        "finetuned_efficientnet": finetuned_efficientnet

    }


import cv2

def predict_video(video_path):

    cap = cv2.VideoCapture(video_path)

    fake_votes = 0
    real_votes = 0

    frame_count = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # Process every 30th frame
        if frame_count % 30 == 0:

            temp_path = "temp_frame.jpg"
            cv2.imwrite(temp_path, frame)

            result = predict_image_ensemble(temp_path)

            if result["prediction"] == "FAKE":
                fake_votes += 1
            else:
                real_votes += 1

        frame_count += 1

    cap.release()

    if fake_votes >= real_votes:
        prediction = "FAKE"
    else:
        prediction = "REAL"

    confidence = (
        max(fake_votes, real_votes)
        / max(fake_votes + real_votes, 1)
    ) * 100

    return {
        "prediction": prediction,
        "confidence": confidence,
        "fake_frames": fake_votes,
        "real_frames": real_votes
    }

    # =====================================================
    # RETURN EVERYTHING
    # =====================================================

