from typing import Dict, List, Tuple

import cv2
import mediapipe as mp
import numpy as np

# ============================================================
# FACIAL REGION LANDMARKS
# ============================================================

FACE_REGIONS: Dict[str, List[int]] = {

    "eyes": [

        # Left eye
        33, 7, 163, 144, 145, 153, 154, 155,
        133, 173, 157, 158, 159, 160, 161, 246,

        # Right eye
        362, 382, 381, 380, 374, 373, 390, 249,
        263, 466, 388, 387, 386, 385, 384, 398,
    ],

    "nose": [
        1, 2, 4, 5, 6, 19, 45, 48, 64,
        94, 97, 98, 115, 168, 195,
        197, 220, 275, 278, 294,
        326, 327, 344,
    ],

    "mouth": [
        0, 13, 14, 17,
        37, 39, 40,
        61, 78, 80, 81, 82, 84,
        87, 88, 91, 95,
        146, 178, 181, 185, 191,
        267, 269, 270,
        291, 308, 310, 311,
        312, 314, 317, 318,
        321, 324,
        375, 402, 405, 409, 415,
    ],

    "skin_texture": [

        # Forehead + cheeks

        9, 10, 21,
        54, 67,
        103, 109,
        127, 151,
        162,

        205, 206, 207,
        234,

        251,
        284, 297,
        332, 338,
        356,

        425, 426, 427,
        454,
    ],

    "jawline": [

        10, 21,
        54, 58,
        93,

        127,
        132,
        136,

        148,
        149,
        150,
        152,

        172,
        176,

        234,

        251,

        288,
        323,

        356,
        361,
        365,

        377,
        378,
        379,

        397,
        400,

        454,
    ],

    "hairline": [

        # Approximate upper forehead.
        # FaceMesh does not detect actual hair.

        10,
        21,
        54,
        67,
        103,
        109,
        127,
        151,
        162,

        234,

        251,
        284,
        297,
        332,
        338,
        356,
        389,
        454,
    ],
}


# ============================================================
# LANDMARK DETECTION
# ============================================================

def get_face_landmarks(
    image_path: str
) -> List[Tuple[int, int]] | None:
    """
    Detect MediaPipe FaceMesh landmarks.
    """

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(
            f"Unable to load image:\n{image_path}"
        )

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    with mp.solutions.face_mesh.FaceMesh(

        static_image_mode=True,

        max_num_faces=1,

        refine_landmarks=True,

        min_detection_confidence=0.5

    ) as face_mesh:

        results = face_mesh.process(rgb)

    if not results.multi_face_landmarks:
        return None

    height, width = image.shape[:2]

    face = results.multi_face_landmarks[0]

    landmarks = []

    for landmark in face.landmark:

        x = int(
            landmark.x * width
        )

        y = int(
            landmark.y * height
        )

        x = int(
            np.clip(
                x,
                0,
                width - 1
            )
        )

        y = int(
            np.clip(
                y,
                0,
                height - 1
            )
        )

        landmarks.append(
            (x, y)
        )

    return landmarks


# ============================================================
# CREATE REGION MASK
# ============================================================

def create_region_mask(
    image_shape: Tuple[int, int],
    landmarks: List[Tuple[int, int]],
    landmark_indices: List[int],
    padding: int = 8,
) -> np.ndarray:
    """
    Create one convex-hull mask for a facial region.
    """

    height, width = image_shape

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    points = []

    for index in landmark_indices:

        if index < len(landmarks):
            points.append(
                landmarks[index]
            )

    if len(points) < 3:
        return mask

    points = np.array(
        points,
        dtype=np.int32
    )

    hull = cv2.convexHull(
        points
    )

    cv2.fillConvexPoly(
        mask,
        hull,
        255
    )

    if padding > 0:

        kernel = np.ones(
            (
                padding * 2 + 1,
                padding * 2 + 1
            ),
            dtype=np.uint8
        )

        mask = cv2.dilate(
            mask,
            kernel,
            iterations=1
        )

    return mask


# ============================================================
# CREATE ALL REGION MASKS
# ============================================================

def get_region_masks(
    image_shape: Tuple[int, int],
    landmarks: List[Tuple[int, int]]
) -> Dict[str, np.ndarray]:
    """
    Generate masks for all configured facial regions.
    """

    masks = {}

    for region_name, landmark_indices in FACE_REGIONS.items():

        padding = 8

        if region_name == "skin_texture":
            padding = 18

        elif region_name == "hairline":
            padding = 15

        masks[region_name] = create_region_mask(

            image_shape=image_shape,

            landmarks=landmarks,

            landmark_indices=landmark_indices,

            padding=padding

        )

    return masks